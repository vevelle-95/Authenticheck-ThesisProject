"""The exact six-feature implementation shared by offline and online inference."""

import hashlib
import ipaddress
import re
import json
import socket
from io import BytesIO
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests

from model_contract import CLASS_NAMES, INPUT_VERSION, QUALITY_TEXT_POLICY, ROBERTA_TARGET_COLUMN, normalize_rating, parse_image_urls, quality_input_pairs, quality_input_parts
from model_device import get_device
from stage1.frozen_media import FrozenMedia, ImageEmbeddingCache, IMAGE_PREPROCESSING

MAX_IMAGE_BYTES = 5 * 1024 * 1024


def image_url_is_safe(url):
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        return all(ipaddress.ip_address(address[4][0]).is_global for address in
                   socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)))
    except (OSError, ValueError):
        return False


def download_image_bytes(url):
    if not image_url_is_safe(url):
        return None
    try:
        with requests.get(url, timeout=(3, 7), stream=True, allow_redirects=False) as response:
            if response.status_code != 200 or not response.headers.get("Content-Type", "").lower().startswith("image/"):
                return None
            if int(response.headers.get("Content-Length", "0") or 0) > MAX_IMAGE_BYTES:
                return None
            buffer = BytesIO()
            for chunk in response.iter_content(64 * 1024):
                buffer.write(chunk)
                if buffer.tell() > MAX_IMAGE_BYTES:
                    return None
            return buffer.getvalue()
    except (requests.RequestException, OSError, ValueError):
        return None


def decode_image(raw):
    from PIL import Image
    with Image.open(BytesIO(raw)) as source:
        image = source.convert("RGB")
    image.info["source_sha256"] = hashlib.sha256(raw).hexdigest()
    return image


def load_image(url):
    raw = download_image_bytes(url)
    if raw is None:
        return None
    try:
        return decode_image(raw)
    except (OSError, ValueError):
        return None


def add_research_media_arguments(parser):
    parser.add_argument("--media-manifest", help="Use a frozen URL-to-image-content manifest")
    parser.add_argument("--image-cache", help="Dedicated directory for disposable research image embeddings")
    parser.add_argument("--clip-image-revision", help="Immutable 40-character image encoder commit")
    parser.add_argument("--clip-text-revision", help="Immutable 40-character text encoder commit")


class FeatureExtractor:
    def __init__(self, model_dir, image_loader=load_image):
        self.model_dir = Path(model_dir)
        self.image_loader = image_loader
        self.tokenizer = self.model = self.clip_text = self.clip_image = None
        self.image_cache = self.clip_image_revision = self.clip_text_revision = None

    def configure_research_media(self, args):
        revisions = (args.clip_image_revision, args.clip_text_revision)
        if any(rev is not None and re.fullmatch(r"[0-9a-f]{40}", rev) is None for rev in revisions):
            raise ValueError("CLIP revisions must be immutable 40-character commits")
        if args.media_manifest:
            if not all(revisions):
                raise ValueError("Frozen research media requires both CLIP revisions")
            self.image_loader = FrozenMedia(args.media_manifest)
        if args.image_cache:
            if not args.media_manifest:
                raise ValueError("A disk embedding cache requires a frozen media manifest")
            self.image_cache = ImageEmbeddingCache(args.image_cache,
                f"{args.clip_image_revision}:{self.media_provenance()['libraries']}",
            )
        self.clip_image_revision, self.clip_text_revision = revisions

    def media_provenance(self):
        frozen = isinstance(self.image_loader, FrozenMedia)
        libraries = {}
        for name in ("pillow", "torch", "sentence-transformers", "transformers"):
            try:
                libraries[name] = version(name)
            except PackageNotFoundError:
                libraries[name] = None
        return {"mode": "frozen" if frozen else "live_urls",
                "libraries": libraries,
                "manifest_sha256": self.image_loader.digest if frozen else None,
                "preprocessing": IMAGE_PREPROCESSING,
                "image_revision": self.clip_image_revision, "text_revision": self.clip_text_revision}

    def load_text(self):
        if self.model is None:
            from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
            config = AutoConfig.from_pretrained(self.model_dir)
            if (getattr(config, "input_contract_version", None) != INPUT_VERSION
                    or getattr(config, "quality_text_policy", None) != QUALITY_TEXT_POLICY
                    or getattr(config, "quality_target_column", None) != ROBERTA_TARGET_COLUMN):
                raise ValueError("Stage 1 input contract mismatch; regenerate OOF/features and retrain RoBERTa on text_label and XGBoost on ground_truth")
            if [config.id2label[i] for i in range(4)] != list(CLASS_NAMES):
                raise ValueError("Stage 1 class order mismatch")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self.model.to(get_device()).eval()
        return self.tokenizer, self.model

    def load_clip(self):
        if self.clip_text is None:
            from sentence_transformers import SentenceTransformer
            device = str(get_device())
            self.clip_text = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1", device=device, revision=self.clip_text_revision)
            self.clip_image = SentenceTransformer("sentence-transformers/clip-ViT-B-32", device=device, revision=self.clip_image_revision)
        return self.clip_text, self.clip_image

    def text_probabilities(self, text):
        return self.text_probabilities_batch([text])[0]

    def text_probabilities_batch(self, texts):
        blank = [not quality_input_parts(text)[0].strip() for text in texts]
        if any(blank):
            active = iter(self.text_probabilities_batch([text for text, empty in zip(texts, blank) if not empty])) if not all(blank) else iter(())
            return [[0.0, 0.0, 1.0, 0.0] if empty else next(active) for empty in blank]
        import torch
        from stage1.train_roberta import tokenize_reviews
        tokenizer, model = self.load_text()
        enc = tokenize_reviews(tokenizer, texts, model.config.review_max_length, return_tensors="pt")
        enc = enc.to(next(model.parameters()).device)
        with torch.inference_mode():
            return torch.softmax(model(**enc).logits, dim=-1).cpu().tolist()

    def visual_features(self, text, urls):
        import torch
        images = [(url, self.image_loader(url)) for url in parse_image_urls(urls)]
        images = [(url, image) for url, image in images if image is not None]
        if not images:
            return 0.0, None, []
        text_encoder, image_encoder = self.load_clip()
        # M-CLIP has a separate tokenizer/limit; apply the same review-first rule.
        pairs = quality_input_pairs(text_encoder.tokenizer, [text], int(text_encoder.max_seq_length))
        with torch.inference_mode():
            text_embedding = text_encoder.encode(pairs, convert_to_tensor=True)[0]
            scores = []
            for url, image in images:
                digest = image.info["source_sha256"] if self.image_cache else None
                image_embedding = self.image_cache.get(digest) if self.image_cache else None
                if image_embedding is None:
                    image_embedding = image_encoder.encode(image, convert_to_tensor=True)
                    if self.image_cache:
                        self.image_cache.put(digest, image_embedding)
                image_embedding = image_embedding.to(text_embedding.device) if self.image_cache else image_embedding
                score = torch.nn.functional.cosine_similarity(
                    image_embedding.reshape(1, -1), text_embedding.reshape(1, -1),
                ).item()
                scores.append((float(score), url))
        if not all(np.isfinite(score) and -1.00001 <= score <= 1.00001 for score, _ in scores):
            raise ValueError("Invalid CLIP cosine similarity")
        score, best = max(scores, key=lambda item: item[0])
        return score, best, scores

    def extract_batch(self, inputs):
        """Encode review text and photographs in bounded batches and preserve input order."""
        import torch

        if not inputs:
            return []
        blank = [not quality_input_parts(text)[0].strip() for text, _, _ in inputs]
        if any(blank):
            active = iter(self.extract_batch([item for item, empty in zip(inputs, blank) if not empty])) if not all(blank) else iter(())
            return [self.assemble_features([0.0, 0.0, 1.0, 0.0], normalize_rating(item[2]), [])
                    if empty else next(active) for item, empty in zip(inputs, blank)]
        ratings = [normalize_rating(rating) for _, _, rating in inputs]
        probabilities = self.text_probabilities_batch([text for text, _, _ in inputs])
        visual = [[] for _ in inputs]
        photos = []
        active = []
        for index, (text, urls, _) in enumerate(inputs):
            start = len(photos)
            for url in parse_image_urls(urls):
                image = self.image_loader(url)
                if image is not None:
                    photos.append((len(active), url, image))
            if len(photos) > start:
                active.append((index, text))
        if photos:
            text_encoder, image_encoder = self.load_clip()
            pairs = quality_input_pairs(text_encoder.tokenizer, [text for _, text in active],
                                        int(text_encoder.max_seq_length))
            with torch.inference_mode():
                text_embeddings = text_encoder.encode(pairs, convert_to_tensor=True, batch_size=len(inputs))
                for start in range(0, len(photos), len(inputs)):
                    chunk = photos[start:start + len(inputs)]
                    if not self.image_cache:
                        image_embeddings = image_encoder.encode(
                            [image for _, _, image in chunk], convert_to_tensor=True, batch_size=len(inputs),
                        )
                    else:
                        digests = [image.info["source_sha256"] for _, _, image in chunk]
                        vectors = {digest: self.image_cache.get(digest) for digest in dict.fromkeys(digests)}
                        missing = {digest: image for digest, (_, _, image) in zip(digests, chunk, strict=True)
                                   if vectors[digest] is None}
                        if missing:
                            encoded = image_encoder.encode(
                                list(missing.values()), convert_to_tensor=True, batch_size=len(inputs),
                            )
                            for digest, vector in zip(missing, encoded, strict=True):
                                self.image_cache.put(digest, vector)
                                vectors[digest] = vector
                        image_embeddings = torch.stack([vectors[digest].to(text_embeddings.device)
                                                        for digest in digests])
                    owners = [owner for owner, _, _ in chunk]
                    scores = torch.nn.functional.cosine_similarity(image_embeddings, text_embeddings[owners], dim=-1)
                    for (owner, url, _), score in zip(chunk, scores.cpu().tolist(), strict=True):
                        visual[active[owner][0]].append((score, url))
        return [self.assemble_features(values, rating, scores)
                for values, rating, scores in zip(probabilities, ratings, visual, strict=True)]

    @staticmethod
    def assemble_features(probabilities, rating, scores):
        values = np.asarray(probabilities, dtype=float)
        if values.shape != (4,) or not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1, atol=1e-5):
            raise ValueError("Expected four finite class probabilities summing to one")
        if not all(np.isfinite(score) and -1.00001 <= score <= 1.00001 for score, _ in scores):
            raise ValueError("Invalid CLIP cosine similarity")
        similarity, best = max(scores, key=lambda item: item[0]) if scores else (0.0, None)
        return values.tolist() + [similarity, rating], best, scores

    def extract(self, text, image_urls, star_rating, probabilities=None):
        if not quality_input_parts(text)[0].strip():
            return self.assemble_features([0.0, 0.0, 1.0, 0.0], normalize_rating(star_rating), [])
        rating = normalize_rating(star_rating)
        values = np.asarray(self.text_probabilities(text) if probabilities is None else probabilities, dtype=float)
        if values.shape != (4,) or not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1, atol=1e-5):
            raise ValueError("Expected four finite class probabilities summing to one")
        similarity, best, scores = self.visual_features(text, image_urls)
        return values.tolist() + [similarity, rating], best, scores

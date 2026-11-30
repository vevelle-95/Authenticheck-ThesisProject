"""Fixed ten-category detection and category-conditioned single-label sentiment."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from model_contract import (
    ASPECTS, BASE_MODEL, DATA_DIR, DEFAULT_BUNDLE, DEFAULT_DATA_PATH, DEFAULT_ROBERTA_DIR,
    MAX_LENGTH, POLARITIES,
    SENSORY_POLICY, SENTIMENT_TARGET_POLICY, TAXONOMY_VERSION, aspect_prompt, map_polarity, sentiment_index,
)

MODELS_DIR = DEFAULT_BUNDLE
STAGE1_MODEL_DIR = DEFAULT_ROBERTA_DIR
DEFAULT_ABSA_MODEL_DIR = DEFAULT_BUNDLE / "absa_model"
DEFAULT_RESULTS_PATH = DATA_DIR / "absa_sentiment_results.json"
ABSA_MAX_LENGTH = MAX_LENGTH
MODEL_VERSION = "fixed-category-single-polarity-v4"
POLARITY_LABELS = list(POLARITIES)
SENTIMENT_IGNORE = -100
polarity_index = map_polarity
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+|\n+")
CLAUSE_CONNECTOR = re.compile(
    r"\s+(?:pero|kaso|ngunit|subalit|but|however|yet|although|though|while|kasi|dahil|because|since)\b",
    re.IGNORECASE,
)
CLAUSE_DELIMITER = re.compile(r"\s*[;|]\s*")
CLAUSE_COMMA = re.compile(r"\s*,\s*")
SHORT_CLAUSE_WORDS = 20


def _cut(sentence, pattern, at_end):
    cuts = sorted({match.end() if at_end else match.start() for match in pattern.finditer(sentence)})
    pieces = []
    start = 0
    for cut in cuts:
        if not 0 < cut < len(sentence):
            continue
        piece = sentence[start:cut].strip()
        if piece:
            pieces.append(piece)
        start = cut
    tail = sentence[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


def split_evidence_segments(text):
    """Review text cut into sentence segments, then clause pieces for run-on text."""
    segments = []
    for sentence in SENTENCE_BOUNDARY.split(str(text)):
        sentence = sentence.strip()
        if not sentence:
            continue
        clauses = _cut(sentence, CLAUSE_CONNECTOR, at_end=False)
        for clause in clauses:
            for delimited in _cut(clause, CLAUSE_DELIMITER, at_end=True):
                if len(delimited.split()) > SHORT_CLAUSE_WORDS:
                    segments.extend(_cut(delimited, CLAUSE_COMMA, at_end=True))
                else:
                    segments.append(delimited)
    return segments or [str(text).strip()]


def resolve_encoder():
    return BASE_MODEL


def tokenize_detection(tokenizer, texts, max_length):
    return tokenizer(list(texts), padding="max_length", truncation=True,
                     max_length=max_length, return_tensors="pt")


def tokenize_sentiment(tokenizer, texts, categories, max_length):
    if len(texts) != len(categories):
        raise ValueError("Each sentiment instance requires a target category")
    return tokenizer(
        [aspect_prompt(category) for category in categories], list(texts),
        padding="max_length", truncation="only_second", max_length=max_length, return_tensors="pt",
    )


class ABSAHeadModel(nn.Module):
    def __init__(self, encoder_name_or_dir=BASE_MODEL, dropout=0.1, *, encoder=None,
                 threshold=0.5, max_length=ABSA_MAX_LENGTH,
                 aspect_thresholds=None):
        super().__init__()
        if not 0 < threshold < 1:
            raise ValueError("Aspect threshold must lie strictly between 0 and 1")
        self.encoder_name = str(encoder_name_or_dir)
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(encoder_name_or_dir)
        self.hidden_size = self.encoder.config.hidden_size
        self.dropout_rate = dropout
        self.dropout = nn.Dropout(dropout)
        self.aspect_head = nn.Linear(self.hidden_size, len(ASPECTS))
        self.sentiment_head = nn.Linear(self.hidden_size, len(POLARITIES))
        self.threshold = threshold
        self.aspect_thresholds = self._validate_aspect_thresholds(aspect_thresholds or {})
        self.max_length = max_length
        self.tokenizer_dir = None

    @staticmethod
    def _validate_aspect_thresholds(thresholds):
        if not isinstance(thresholds, dict) or set(thresholds) - set(ASPECTS):
            raise ValueError("Aspect thresholds must be a mapping of known categories")
        if any(not isinstance(value, (int, float)) or not 0 < value < 1
               for value in thresholds.values()):
            raise ValueError("Each aspect threshold must lie strictly between 0 and 1")
        return {category: float(thresholds[category]) for category in ASPECTS if category in thresholds}

    def _pooled(self, input_ids, attention_mask):
        return self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0])

    def forward(self, input_ids, attention_mask, aspect_input_ids=None, aspect_attention_mask=None):
        detection = self.aspect_head(self._pooled(input_ids, attention_mask))
        sentiment = None
        if aspect_input_ids is not None and len(aspect_input_ids):
            sentiment = self.sentiment_head(self._pooled(aspect_input_ids, aspect_attention_mask))
        return detection, sentiment

    def compute_loss(self, aspect_logits, sentiment_logits, aspect_targets, sentiment_targets, eligible):
        loss = F.binary_cross_entropy_with_logits(aspect_logits, aspect_targets, reduction="none")
        loss = (loss * eligible).sum() / eligible.sum().clamp_min(1)
        if sentiment_logits is not None and sentiment_targets.numel():
            loss = loss + F.cross_entropy(sentiment_logits, sentiment_targets)
        return loss

    @torch.inference_mode()
    def predict_sentiment(self, texts, categories, tokenizer, batch_size=16):
        self.eval()
        outputs = []
        device = next(self.parameters()).device
        for start in range(0, len(texts), batch_size):
            enc = tokenize_sentiment(tokenizer, texts[start:start + batch_size],
                                     categories[start:start + batch_size], self.max_length).to(device)
            outputs.extend(torch.softmax(self.sentiment_head(self._pooled(
                enc["input_ids"], enc["attention_mask"],
            )).float(), dim=-1).cpu().tolist())
        return outputs

    @torch.inference_mode()
    def aspect_scores(self, texts, tokenizer, batch_size=16):
        self.eval()
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return torch.zeros((0, len(ASPECTS)))
        device = next(self.parameters()).device
        batches = []
        for start in range(0, len(texts), batch_size):
            enc = tokenize_detection(tokenizer, texts[start:start + batch_size], self.max_length).to(device)
            batches.append(torch.sigmoid(self.aspect_head(self._pooled(
                enc["input_ids"], enc["attention_mask"],
            ))).cpu())
        return torch.cat(batches, dim=0)

    @torch.inference_mode()
    def predict(self, texts, tokenizer, product_categories=None, threshold=None, batch_size=16, *, include_evidence=True):
        # Legacy metadata is accepted but never used to suppress a category.
        self.eval()
        if isinstance(texts, str):
            texts = [texts]
        from model_contract import review_text_is_blank
        blank = [review_text_is_blank(text) for text in texts]
        if any(blank):
            active = iter(self.predict([text for text, empty in zip(texts, blank) if not empty], tokenizer,
                                       threshold=threshold, batch_size=batch_size, include_evidence=include_evidence)) if not all(blank) else iter(())
            return [[] if empty else next(active) for empty in blank]
        override = threshold is not None
        threshold = self.threshold if threshold is None else threshold
        if not 0 < threshold < 1:
            raise ValueError("Aspect threshold must lie strictly between 0 and 1")
        thresholds = ({category: threshold for category in ASPECTS} if override
                      else {category: self.aspect_thresholds.get(category, threshold) for category in ASPECTS})
        results = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            detection = self.aspect_scores(batch, tokenizer, batch_size)
            candidates = []
            rows = [[] for _ in batch]
            for row, scores in enumerate(detection):
                for index, category in enumerate(ASPECTS):
                    if float(scores[index]) >= thresholds[category]:
                        candidates.append((row, category, float(scores[index])))
            probabilities = self.predict_sentiment(
                [batch[row] for row, _, _ in candidates],
                [category for _, category, _ in candidates], tokenizer, batch_size,
            )
            predictions = []
            for (row, category, confidence), values in zip(candidates, probabilities, strict=True):
                polarity = sentiment_index(values)
                prediction = {
                    "category": category, "aspect": category, "sentiment": POLARITIES[polarity],
                    "aspect_confidence": round(confidence, 4),
                    "sentiment_confidence": round(values[polarity], 4),
                    "sentiment_probabilities": dict(zip(POLARITIES, (round(value, 4) for value in values))),
                }
                rows[row].append(prediction)
                predictions.append(prediction)
            results.extend(rows)
            if not include_evidence or not candidates:
                continue
            segments, offsets = {}, {}
            cursor = 0
            for row in sorted({item[0] for item in candidates}):
                segments[row] = split_evidence_segments(batch[row])
                offsets[row] = cursor
                cursor += len(segments[row])
            segment_texts = [segment for row in sorted(segments) for segment in segments[row]]
            segment_scores = self.aspect_scores(segment_texts, tokenizer, batch_size) if segment_texts else None
            aspect_indices = [ASPECTS.index(category) for _, category, _ in candidates]
            accepted_rows, evidence_texts, evidence_categories = [], [], []
            for (row, category, _), aspect_index in zip(candidates, aspect_indices):
                scores = segment_scores[offsets[row]:offsets[row] + len(segments[row]), aspect_index]
                ranked = sorted(range(len(segments[row])), key=lambda index: float(scores[index]), reverse=True)
                accepted = [index for index in ranked if float(scores[index]) >= thresholds[category]] or ranked[:1]
                accepted_rows.append(accepted)
                evidence_texts.extend(segments[row][index] for index in accepted)
                evidence_categories.extend([category] * len(accepted))
            evidence_probabilities = self.predict_sentiment(
                evidence_texts, evidence_categories, tokenizer, batch_size,
            ) if evidence_texts else []
            evidence_cursor = 0
            for position, ((row, category, confidence), values) in enumerate(zip(candidates, probabilities)):
                accepted = accepted_rows[position]
                review_segments = segments[row]
                local_values = evidence_probabilities[evidence_cursor:evidence_cursor + len(accepted)]
                evidence_cursor += len(accepted)
                polarity = sentiment_index(values)
                evidence = [
                    {"text": review_segments[index], "sentiment": POLARITIES[sentiment_index(local)]}
                    for index, local in zip(accepted, local_values)
                ]
                agreeing = [index for index, item in enumerate(evidence)
                            if item["sentiment"] == POLARITIES[polarity]]
                opposing = {item["sentiment"] for item in evidence} >= {"Negative", "Positive"}
                chosen = (evidence[max(agreeing, key=lambda index: local_values[index][polarity])]["text"]
                          if agreeing and not (polarity == 1 and opposing) else None)
                predictions[position].update(text=chosen, evidence=evidence)
        return results

    def save_pretrained(self, save_dir, tokenizer):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(save_dir / "encoder")
        tokenizer.save_pretrained(save_dir / "tokenizer")
        torch.save(self.state_dict(), save_dir / "model.pt")
        config = {
            "model_version": MODEL_VERSION, "taxonomy_version": TAXONOMY_VERSION,
            "sensory_domain_policy": SENSORY_POLICY,
            "sentiment_target_policy": SENTIMENT_TARGET_POLICY,
            "aspects": list(ASPECTS), "polarities": list(POLARITIES), "encoder": self.encoder_name,
            "hidden_size": self.hidden_size, "dropout": self.dropout_rate,
            "threshold": self.threshold, "aspect_thresholds": self.aspect_thresholds,
            "max_length": self.max_length,
        }
        (save_dir / "absa_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    @classmethod
    def from_pretrained(cls, model_dir):
        model_dir = Path(model_dir)
        saved = json.loads((model_dir / "absa_config.json").read_text(encoding="utf-8"))
        if saved.get("model_version") != MODEL_VERSION:
            raise ValueError(f"ABSA checkpoint is {saved.get('model_version')!r}; retrain for {MODEL_VERSION}. Old span weights remain intact.")
        if saved.get("taxonomy_version") != TAXONOMY_VERSION or saved.get("aspects") != list(ASPECTS) or saved.get("polarities") != list(POLARITIES):
            raise ValueError("ABSA taxonomy/polarity order mismatch")
        if saved.get("sensory_domain_policy") != SENSORY_POLICY:
            raise ValueError("ABSA sensory policy mismatch; retrain without product-category gating")
        if saved.get("sentiment_target_policy") != SENTIMENT_TARGET_POLICY:
            raise ValueError("ABSA sentiment target policy mismatch; retrain with one polarity per aspect")
        config = AutoConfig.from_pretrained(model_dir / "encoder", local_files_only=True)
        model = cls(saved["encoder"], saved["dropout"], encoder=AutoModel.from_config(config),
                    threshold=saved["threshold"],
                    max_length=saved["max_length"], aspect_thresholds=saved.get("aspect_thresholds", {}))
        model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
        model.tokenizer_dir = model_dir / "tokenizer"
        return model

"""Content-addressed research images and bounded on-disk image embeddings."""

import hashlib
import json
import tempfile
from pathlib import Path
from threading import Lock

MEDIA_VERSION = "frozen-review-media-v1"
IMAGE_PREPROCESSING = "pillow-rgb-clip-v1"


class FrozenMedia:
    def __init__(self, manifest):
        self.manifest = Path(manifest)
        raw = self.manifest.read_bytes()
        payload = json.loads(raw)
        if payload["version"] != MEDIA_VERSION:
            raise ValueError("Unsupported frozen review media manifest")
        self.digest = hashlib.sha256(raw).hexdigest()
        self.images = payload["images"]
        for digest in set(self.images.values()) - {None}:
            self.read(digest)

    def blob(self, digest):
        if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
            raise ValueError("Invalid frozen image digest")
        return self.manifest.parent / "images" / digest

    def read(self, digest):
        raw = self.blob(digest).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Frozen image content does not match {digest}")
        return raw

    def __call__(self, url):
        from stage1.features import decode_image
        if url not in self.images:
            raise ValueError(f"Review image URL is missing from the frozen manifest: {url}")
        digest = self.images[url]
        return decode_image(self.read(digest)) if digest else None


class ImageEmbeddingCache:
    def __init__(self, directory, revision, max_bytes=256 * 1024 * 1024):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.revision = revision
        self.max_bytes = max_bytes
        self.hits = self.misses = 0
        self.lock = Lock()

    def path(self, digest):
        key = hashlib.sha256(f"{IMAGE_PREPROCESSING}:{self.revision}:{digest}".encode()).hexdigest()
        return self.directory / f"{key}.npy"

    def get(self, digest):
        import numpy as np
        import torch
        with self.lock:
            path = self.path(digest)
            try:
                embedding = np.load(path, allow_pickle=False)
                path.touch(exist_ok=True)
            except FileNotFoundError:
                self.misses += 1
                return None
            self.hits += 1
            return torch.from_numpy(embedding)

    def put(self, digest, embedding):
        import numpy as np
        if embedding.numel() * embedding.element_size() + 256 > self.max_bytes:
            return
        with self.lock:
            path = self.path(digest)
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                with temporary.open("wb") as stream:
                    np.save(stream, embedding.detach().cpu().numpy(), allow_pickle=False)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            entries = []
            for entry in self.directory.glob("*.npy"):
                try:
                    entries.append((entry.stat(), entry))
                except FileNotFoundError:
                    continue
            size = sum(stat.st_size for stat, _ in entries)
            for stat, entry in sorted(entries, key=lambda item: item[0].st_mtime_ns):
                if size <= self.max_bytes:
                    break
                entry.unlink(missing_ok=True)
                size -= stat.st_size

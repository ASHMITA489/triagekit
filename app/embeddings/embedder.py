"""Local, free text embeddings via fastembed (ONNX, no torch), with an on-disk cache."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.paths import CACHE_DIR

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, cache_dir: Path | None = None):
        self.model_name = model_name
        self.cache_path = (cache_dir or CACHE_DIR / "embeddings") / (
            model_name.replace("/", "__") + ".npz"
        )
        self._model = None
        self._cache: dict[str, np.ndarray] | None = None

    def _load_model(self):
        if self._model is None:
            from fastembed import TextEmbedding  # imported lazily: downloads model on first use

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def _load_cache(self) -> dict[str, np.ndarray]:
        if self._cache is None:
            self._cache = {}
            if self.cache_path.exists():
                with np.load(self.cache_path) as z:
                    self._cache = {k: z[k] for k in z.files}
        return self._cache

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.cache_path, **self._load_cache())

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        cache = self._load_cache()
        keys = [_key(t) for t in texts]
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in cache}
        if missing:
            vectors = list(self._load_model().embed(list(missing.values())))
            for k, v in zip(missing.keys(), vectors, strict=True):
                cache[k] = np.asarray(v, dtype=np.float32)
            self._save_cache()
        return np.vstack([cache[k] for k in keys])

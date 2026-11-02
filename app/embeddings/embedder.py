"""Local, free text embeddings via fastembed (ONNX, no torch), with an on-disk cache."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from app.paths import CACHE_DIR

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class Embedder:
    """Texts are embedded in groups of ``save_every`` and the cache is saved after each group,
    so an interrupted run resumes where it stopped.

    EMBED_THREADS caps CPU threads (default 2, keeping the machine usable during a large
    reindex). EMBED_BATCH is the model batch size, default 1: a batch is padded to its longest
    text, so on CPU larger batches were slower and much heavier (help-center chunks, 2 threads:
    batch 1 = 21 chunks/s at 241 MB peak, batch 64 = 4 chunks/s at 1.25 GB)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: Path | None = None,
        threads: int | None = None,
        batch_size: int | None = None,
        save_every: int = 64,
        on_progress: Callable[[int, int], None] | None = None,
    ):
        self.model_name = model_name
        self.cache_path = (cache_dir or CACHE_DIR / "embeddings") / (
            model_name.replace("/", "__") + ".npz"
        )
        self.threads = threads or int(os.getenv("EMBED_THREADS", "2"))
        self.batch_size = batch_size or int(os.getenv("EMBED_BATCH", "1"))
        self.save_every = save_every
        self.on_progress = on_progress
        self._model = None
        self._cache: dict[str, np.ndarray] | None = None

    def _load_model(self):
        if self._model is None:
            from fastembed import TextEmbedding  # imported lazily: downloads model on first use

            self._model = TextEmbedding(model_name=self.model_name, threads=self.threads)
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
        missing = list({k: t for k, t in zip(keys, texts, strict=True) if k not in cache}.items())
        for start in range(0, len(missing), self.save_every):
            group = missing[start : start + self.save_every]
            vectors = self._load_model().embed([t for _, t in group], batch_size=self.batch_size)
            for (k, _), v in zip(group, vectors, strict=True):
                cache[k] = np.asarray(v, dtype=np.float32)
            self._save_cache()
            if self.on_progress:
                self.on_progress(start + len(group), len(missing))
        return np.vstack([cache[k] for k in keys])

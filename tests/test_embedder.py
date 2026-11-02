import numpy as np
import pytest

from app.embeddings.embedder import Embedder


class FakeModel:
    """Stands in for fastembed: records batches, can fail on a given call."""

    def __init__(self, fail_on_call: int | None = None):
        self.batches: list[list[str]] = []
        self.fail_on_call = fail_on_call

    def embed(self, texts, batch_size):
        assert batch_size == 1  # model batch size is independent of the save interval
        self.batches.append(list(texts))
        if len(self.batches) == self.fail_on_call:
            raise KeyboardInterrupt  # simulated interruption mid-run
        return [np.full(3, len(t), dtype=np.float32) for t in texts]


def make(tmp_path, model, progress=None):
    e = Embedder(cache_dir=tmp_path, threads=1, batch_size=1, save_every=2,
                 on_progress=progress)
    e._model = model
    return e


def test_embeds_in_batches_with_progress(tmp_path):
    seen = []
    model = FakeModel()
    e = make(tmp_path, model, lambda done, total: seen.append((done, total)))
    out = e.embed(["a", "bb", "ccc", "a", "dddd", "eeeee"])
    assert out.shape == (6, 3) and out[3][0] == 1  # duplicate text reuses the vector
    assert model.batches == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert seen == [(2, 5), (4, 5), (5, 5)]


def test_interrupted_run_resumes_from_cache(tmp_path):
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    with pytest.raises(KeyboardInterrupt):
        make(tmp_path, FakeModel(fail_on_call=2)).embed(texts)

    model = FakeModel()
    out = make(tmp_path, model).embed(texts)  # fresh embedder: reads the saved cache
    assert model.batches == [["ccc", "dddd"], ["eeeee"]]  # first batch was kept
    assert [v[0] for v in out] == [1, 2, 3, 4, 5]


def test_threads_and_batch_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_THREADS", "3")
    monkeypatch.setenv("EMBED_BATCH", "16")
    e = Embedder(cache_dir=tmp_path)
    assert (e.threads, e.batch_size) == (3, 16)
    monkeypatch.delenv("EMBED_THREADS")
    monkeypatch.delenv("EMBED_BATCH")
    assert (Embedder(cache_dir=tmp_path).threads, Embedder(cache_dir=tmp_path).batch_size) == (2, 1)

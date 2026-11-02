import json

from sqlalchemy import func, select

from app.db.models import KBChunkRow, PredictionRow, TicketRow
from app.db.session import get_engine, session_factory
from scripts import seed_demo
from tests.fakes import HashEmbedder

SEED = seed_demo.seed_path("demo_generic")


def test_committed_seed_file_is_masked_and_complete():
    data = json.loads(SEED.read_text(encoding="utf-8"))
    assert data["workspace"] == "demo_generic" and len(data["tickets"]) >= 40
    for r in data["tickets"]:
        assert set(r["ticket"]) == set(seed_demo.TICKET_FIELDS)
        assert set(r["prediction"]) == set(seed_demo.PREDICTION_FIELDS)
        assert r["ticket"]["status"] == "triaged"
    assert "@example." not in json.dumps(data)  # emails in synthetic tickets were masked


def test_load_seeds_empty_db_once_and_indexes_kb():
    sessions = session_factory(get_engine("sqlite://"))
    emb = HashEmbedder()
    seed_demo.load(sessions, emb)
    with sessions() as s:
        n = s.scalar(select(func.count()).select_from(TicketRow))
        assert n == len(json.loads(SEED.read_text(encoding="utf-8"))["tickets"])
        assert s.scalar(select(func.count()).select_from(PredictionRow)) == n
        assert s.scalar(select(func.count()).select_from(KBChunkRow)) > 40
        assert all(t.embedding for t in s.scalars(select(TicketRow)))
    seed_demo.load(sessions, emb)  # second start: nothing duplicated
    with sessions() as s:
        assert s.scalar(select(func.count()).select_from(TicketRow)) == n


def test_export_roundtrip(tmp_path, monkeypatch):
    sessions = session_factory(get_engine("sqlite://"))
    seed_demo.load(sessions, HashEmbedder())
    monkeypatch.setattr(seed_demo, "seed_path", lambda ws: tmp_path / ws / "predictions.json")
    seed_demo.export("demo_generic", sessions)
    exported = json.loads((tmp_path / "demo_generic" / "predictions.json").read_text("utf-8"))
    original = json.loads(SEED.read_text(encoding="utf-8"))
    assert exported["tickets"] == original["tickets"]

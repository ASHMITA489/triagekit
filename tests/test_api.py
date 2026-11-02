import io
import json
import time

import pytest
from fastapi.testclient import TestClient

from app.api.deps import SlidingWindowLimiter
from app.core.processing import TicketIn, TriageService, Worker
from app.db.models import TicketRow
from app.db.session import get_engine, session_factory
from app.ingestion.zendesk_source import ZendeskConfig
from app.llm.client import LLMClient
from app.main import create_app
from tests.fakes import FakeProvider, HashEmbedder, provider

WS = "demo_generic"


def responder(kwargs):
    """Classify: billing words -> Billing, 'refund' -> refund_dispute flag. Draft: cite the
    first retrieved source unless the ticket mentions HIPAA (no grounded answer)."""
    system = kwargs["messages"][0]["content"]
    ticket = kwargs["messages"][-1]["content"].lower()
    if "triage assistant" in system:
        billing = any(w in ticket for w in ("invoice", "charge", "refund", "billing"))
        return json.dumps({
            "category": "Billing" if billing else "Technical issue",
            "priority": "high" if "refund" in ticket else "medium",
            "sentiment": "negative" if "refund" in ticket else "neutral",
            "confidence": 0.9,
            "risk_flags": ["refund_dispute"] if "refund" in ticket else [],
        })
    if "hipaa" in ticket:
        return json.dumps({"draft_reply": None, "no_grounded_answer": True, "sources_used": []})
    first = ticket.split('<source id="', 1)[1].split('"', 1)[0]
    return json.dumps({
        "draft_reply": "Hi! Here is how to do it.\n\nBest regards,\nAcme Scheduler Support",
        "no_grounded_answer": False,
        "sources_used": [first],
    })


@pytest.fixture
def env():
    fake = FakeProvider(responder)
    service = TriageService(
        session_factory(get_engine("sqlite://")),
        HashEmbedder(),
        client_factory=lambda ws: LLMClient([provider("fake")], client_factory=lambda p: fake),
    )
    app = create_app(service, sync_processing=True, frontend_dist=None, zendesk=ZendeskConfig())
    with TestClient(app) as client:
        yield client, service, fake


def paste(client, body, subject=""):
    r = client.post("/api/tickets/ingest/text", json={"workspace": WS, "subject": subject,
                                                       "body": body})
    assert r.status_code == 200, r.text
    return r.json()["ticket_ids"][0]


def test_health(env):
    client, _, _ = env
    assert client.get("/api/health").json() == {"status": "ok"}


def test_paste_ticket_is_triaged_with_grounded_draft(env):
    client, _, _ = env
    tid = paste(client, "Where can I download my invoices?", "Invoices")
    t = client.get(f"/api/tickets/{tid}").json()
    assert t["status"] == "triaged" and t["source"] == "paste"
    p = t["prediction"]
    assert p["category"] == "Billing" and p["needs_escalation"] is False
    assert p["draft_reply"].startswith("Hi!")
    assert p["citation_ok"] is True
    used = [s for s in p["sources"] if s["used"]]
    assert len(used) == 1 and used[0]["text"]  # snippet snapshot stored with the prediction
    assert p["classify_prompt_version"] == "classify.v1"
    assert p["tokens_in"] > 0 and p["provider"] == "fake"
    assert t["prediction_count"] == 1 and t["feedback"] is None


def test_only_masked_text_is_stored_or_sent(env):
    client, service, fake = env
    tid = paste(client, "Refund my card 4111 1111 1111 1111, mail jane@example.com")
    t = client.get(f"/api/tickets/{tid}").json()
    assert "[CARD]" in t["body"] and "[EMAIL]" in t["body"]
    assert t["pii_counts"] == {"card": 1, "email": 1}
    with service.sessions() as s:
        stored = s.get(TicketRow, tid)
        assert "4111" not in stored.body_masked and "jane@" not in stored.body_masked
    assert "jane@example.com" not in json.dumps([c["messages"] for c in fake.calls])


def test_escalation_and_no_grounding_reasons(env):
    client, _, _ = env
    refund = paste(client, "I want a refund for the double charge")
    hipaa = paste(client, "Are you HIPAA compliant?")
    r1 = client.get(f"/api/tickets/{refund}").json()["prediction"]
    assert {x["rule"] for x in r1["escalation_reasons"]} == {"keyword", "risk_flag"}
    r2 = client.get(f"/api/tickets/{hipaa}").json()["prediction"]
    assert r2["no_grounded_answer"] is True
    assert [x["rule"] for x in r2["escalation_reasons"]] == ["no_grounding"]


def test_csv_ingest_dedupes_on_external_id(env):
    client, _, _ = env
    csv_text = "external_id,subject,body\nZ-1,Invoice,Need my invoice\nZ-2,,App is slow\n"
    files = {"file": ("t.csv", io.BytesIO(csv_text.encode()), "text/csv")}
    r = client.post("/api/tickets/ingest/csv", data={"workspace": WS}, files=files)
    assert r.json()["created"] == 2 and r.json()["duplicates"] == 0
    files = {"file": ("t.csv", io.BytesIO(csv_text.encode()), "text/csv")}
    r = client.post("/api/tickets/ingest/csv", data={"workspace": WS}, files=files)
    assert r.json()["created"] == 0 and r.json()["duplicates"] == 2
    assert client.get("/api/tickets", params={"workspace": WS}).json()["total"] == 2


@pytest.mark.parametrize(
    "content, status",
    [("subject,text\na,b\n", 400), (b"\xff\xfe\x00bad", 400)],
)
def test_csv_ingest_rejects_bad_files(env, content, status):
    client, _, _ = env
    data = content.encode() if isinstance(content, str) else content
    files = {"file": ("t.csv", io.BytesIO(data), "text/csv")}
    assert client.post("/api/tickets/ingest/csv", data={"workspace": WS},
                       files=files).status_code == status


def test_unknown_workspace_404(env):
    client, _, _ = env
    r = client.post("/api/tickets/ingest/text", json={"workspace": "nope", "body": "hi"})
    assert r.status_code == 404


def test_list_filters(env):
    client, _, _ = env
    paste(client, "I want a refund for the double charge")
    paste(client, "The calendar page is blank")
    base = {"workspace": WS}
    assert client.get("/api/tickets", params=base).json()["total"] == 2
    items = client.get("/api/tickets", params={**base, "escalated": True}).json()["items"]
    assert [i["category"] for i in items] == ["Billing"]
    items = client.get("/api/tickets", params={**base, "category": "Technical issue"}).json()
    assert items["total"] == 1 and items["items"][0]["snippet"].startswith("The calendar")
    assert client.get("/api/tickets", params={**base, "status": "failed"}).json()["total"] == 0
    assert client.get("/api/tickets", params={"workspace": "other"}).json()["total"] == 0


def test_feedback_correction_and_edit_distance(env):
    client, _, _ = env
    tid = paste(client, "The calendar page is blank")
    r = client.post(f"/api/tickets/{tid}/feedback", json={
        "is_correct": False, "corrected_category": "Account / access",
        "corrected_priority": "high", "edited_reply": "Hi! Totally different reply.",
        "reply_used": True,
    })
    assert r.status_code == 200
    fb = r.json()
    assert fb["corrected_category"] == "Account / access" and 0 < fb["edit_distance"] <= 1
    detail = client.get(f"/api/tickets/{tid}").json()
    assert detail["feedback"]["id"] == fb["id"]
    items = client.get("/api/tickets", params={"workspace": WS}).json()["items"]
    assert items[0]["has_feedback"] is True


def test_feedback_validation(env):
    client, service, _ = env
    tid = paste(client, "The calendar page is blank")
    bad = client.post(f"/api/tickets/{tid}/feedback",
                      json={"is_correct": False, "corrected_category": "Shipping"})
    assert bad.status_code == 422
    assert client.post("/api/tickets/999/feedback", json={"is_correct": True}).status_code == 404
    queued = service.ingest(WS, [TicketIn("", "not processed yet")], "paste").new_ids[0]
    r = client.post(f"/api/tickets/{queued}/feedback", json={"is_correct": True})
    assert r.status_code == 409


def test_reprocess_keeps_history(env):
    client, _, _ = env
    tid = paste(client, "The calendar page is blank")
    first = client.get(f"/api/tickets/{tid}").json()["prediction"]["id"]
    r = client.post(f"/api/tickets/{tid}/reprocess")
    assert r.status_code == 200
    t = client.get(f"/api/tickets/{tid}").json()
    assert t["prediction_count"] == 2 and t["prediction"]["id"] != first


def test_corrections_become_few_shot_examples(env):
    client, _, fake = env
    a = paste(client, "Calendar sync with Google stopped working yesterday")
    client.post(f"/api/tickets/{a}/feedback", json={
        "is_correct": False, "corrected_category": "Integration / API"})
    b = paste(client, "Google calendar sync stopped working again")
    pred = client.get(f"/api/tickets/{b}").json()["prediction"]
    assert pred["few_shot_ticket_ids"] == [a]
    classify_msgs = next(
        c["messages"] for c in reversed(fake.calls) if "triage assistant" in c["messages"][0]
        ["content"]
    )
    assert [m["role"] for m in classify_msgs] == ["system", "user", "assistant", "user"]
    assert json.loads(classify_msgs[2]["content"])["category"] == "Integration / API"


def test_marked_wrong_without_correction_is_not_an_example(env):
    client, _, _ = env
    a = paste(client, "Calendar sync with Google stopped working yesterday")
    client.post(f"/api/tickets/{a}/feedback", json={"is_correct": False})
    b = paste(client, "Google calendar sync stopped working again")
    assert client.get(f"/api/tickets/{b}").json()["prediction"]["few_shot_ticket_ids"] == []


def test_workspaces_and_reindex(env):
    client, _, _ = env
    names = [w["name"] for w in client.get("/api/workspaces").json()]
    assert WS in names and "_template" not in names
    r = client.post(f"/api/workspaces/{WS}/reindex").json()
    assert r["chunks"] > 40 and r["unchanged"] + r["added"] + r["updated"] == r["chunks"]
    detail = client.get(f"/api/workspaces/{WS}").json()
    assert detail["kb"]["chunks"] == r["chunks"] and detail["kb"]["documents"] >= 19
    assert detail["config"]["escalation"]["min_confidence"] == 0.6
    assert client.get("/api/workspaces/nope").status_code == 404


def test_metrics_live_and_offline_are_separate(env):
    client, _, _ = env
    a = paste(client, "I want a refund for the double charge")
    b = paste(client, "The calendar page is blank")
    client.post(f"/api/tickets/{a}/feedback", json={"is_correct": True, "reply_used": True})
    client.post(f"/api/tickets/{b}/feedback",
                json={"is_correct": False, "corrected_priority": "low"})
    m = client.get("/api/metrics", params={"workspace": WS}).json()
    live = m["live"]
    assert live["tickets"] == 2 and live["triaged"] == 2
    assert live["escalation_rate"] == 0.5
    assert live["agreement_rate"] == 0.5
    assert live["category_agreement_rate"] == 1.0 and live["priority_agreement_rate"] == 0.5
    assert live["reply_acceptance_rate"] == 0.5
    assert live["providers"] == {"fake": 2}
    assert all(v.get("workspace") == WS for v in m["offline"].values())


def test_paste_rate_limit(env):
    client, _, _ = env
    client.app.state.paste_limiter = SlidingWindowLimiter(max_calls=2)
    for _ in range(2):
        paste(client, "The calendar page is blank")
    r = client.post("/api/tickets/ingest/text", json={"workspace": WS, "body": "again"})
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_generic_webhook_dedupes(env):
    client, _, _ = env
    payload = {"workspace": WS, "external_id": "ext-9", "subject": "Hi", "body": "Invoice please"}
    first = client.post("/api/webhooks/generic", json=payload).json()
    again = client.post("/api/webhooks/generic", json=payload).json()
    assert first["created"] == 1 and again["duplicates"] == 1
    assert first["ticket_ids"] == again["ticket_ids"]


def test_processing_error_marks_ticket_failed():
    service = TriageService(
        session_factory(get_engine("sqlite://")),
        HashEmbedder(),
        client_factory=lambda ws: (_ for _ in ()).throw(RuntimeError("no providers")),
    )
    tid = service.ingest(WS, [TicketIn("", "hello")], "paste").new_ids[0]
    service.process(tid)
    with service.sessions() as s:
        t = s.get(TicketRow, tid)
        assert t.status == "failed" and "no providers" in t.error


def test_background_worker_processes_queue(tmp_path):
    # A file DB like production: the in-memory one shares a single connection, and the
    # worker writing while this thread polls is concurrent use of it ("API misuse").
    engine = get_engine(f"sqlite:///{(tmp_path / 'worker.sqlite').as_posix()}")
    fake = FakeProvider(responder)
    service = TriageService(
        session_factory(engine),
        HashEmbedder(),
        client_factory=lambda ws: LLMClient([provider("fake")], client_factory=lambda p: fake),
    )
    pending = service.ingest(WS, [TicketIn("", "queued before start")], "csv").new_ids[0]
    worker = Worker(service)
    worker.start()  # picks up the ticket left in status "new"
    try:
        new = service.ingest(WS, [TicketIn("", "Where are my invoices?")], "paste").new_ids[0]
        worker.submit([new])
        deadline = time.time() + 10
        while time.time() < deadline:
            with service.sessions() as s:
                if all(s.get(TicketRow, t).status == "triaged" for t in (pending, new)):
                    break
            time.sleep(0.05)
        with service.sessions() as s:
            assert [s.get(TicketRow, t).status for t in (pending, new)] == ["triaged", "triaged"]
    finally:
        worker.stop()
        engine.dispose()


def test_frontend_openapi_schema_is_up_to_date():
    """frontend/openapi.json feeds the generated TS types; regenerate with `make gen-types`."""
    from app.paths import ROOT

    committed = json.loads((ROOT / "frontend" / "openapi.json").read_text(encoding="utf-8"))
    assert committed == create_app(frontend_dist=None).openapi(), "run `make gen-types`"

import base64
import hashlib
import hmac
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.processing import TriageService
from app.db.models import PredictionRow
from app.db.session import get_engine, session_factory
from app.ingestion.zendesk_source import (
    ZendeskClient,
    ZendeskConfig,
    format_note,
    ticket_tags,
    verify_signature,
)
from app.llm.client import LLMClient
from app.main import create_app
from tests.fakes import FakeProvider, HashEmbedder, provider
from tests.test_api import paste, responder

SECRET = "whsec-test"
CFG = ZendeskConfig(subdomain="acme", email="bot@acme.example", api_token="tok",
                    webhook_secret=SECRET, workspace="demo_generic")


def sign(body: bytes, ts: str = "2026-11-02T10:00:00Z", secret: str = SECRET) -> dict:
    sig = base64.b64encode(hmac.new(secret.encode(), ts.encode() + body, hashlib.sha256).digest())
    return {"X-Zendesk-Webhook-Signature": sig.decode(),
            "X-Zendesk-Webhook-Signature-Timestamp": ts, "Content-Type": "application/json"}


class FakeZendesk:
    """Records API calls; serves GET /tickets/<id>.json."""

    def __init__(self, fail: bool = False):
        self.calls: list[tuple[str, str, dict | None]] = []
        self.fail = fail

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, request.url.path, body))
        assert request.headers["authorization"].startswith("Basic ")
        if self.fail:
            return httpx.Response(500)
        if request.method == "GET":
            return httpx.Response(200, json={"ticket": {
                "subject": "Invoice question", "description": "Where are my invoices?"}})
        return httpx.Response(200, json={})

    @property
    def writes(self):
        return [c for c in self.calls if c[0] == "PUT"]


@pytest.fixture
def zd():
    return FakeZendesk()


@pytest.fixture
def env(zd, monkeypatch):
    service = TriageService(
        session_factory(get_engine("sqlite://")),
        HashEmbedder(),
        client_factory=lambda ws: LLMClient([provider("fake")],
                                            client_factory=lambda p: FakeProvider(responder)),
    )
    zclient = ZendeskClient(CFG, httpx.Client(transport=httpx.MockTransport(zd)),
                            sleep=lambda s: None)
    # the fallback fetch builds its own client: route it to the same fake
    monkeypatch.setattr(
        "app.api.webhooks.ZendeskClient", lambda cfg: zclient
    )
    app = create_app(service, sync_processing=True, frontend_dist=None, zendesk=CFG,
                     zendesk_client=zclient)
    with TestClient(app) as client:
        yield client, service


def post(client, payload, headers=None, raw: bytes | None = None):
    body = raw if raw is not None else json.dumps(payload).encode()
    return client.post("/api/webhooks/zendesk", content=body,
                       headers=headers if headers is not None else sign(body))


def test_verify_signature():
    body = b'{"ticket_id": "1"}'
    h = sign(body)
    ts, sig = h["X-Zendesk-Webhook-Signature-Timestamp"], h["X-Zendesk-Webhook-Signature"]
    assert verify_signature(SECRET, ts, body, sig)
    assert not verify_signature(SECRET, ts, body + b" ", sig)
    assert not verify_signature(SECRET, "2026-11-02T10:00:01Z", body, sig)
    assert not verify_signature("other", ts, body, sig)
    assert not verify_signature("", ts, body, sig)


def test_webhook_triages_and_writes_internal_note(env, zd):
    client, _ = env
    r = post(client, {"ticket_id": "123", "subject": "Invoices",
                      "body": "Where can I download my invoices? jane@corp.example"})
    assert r.status_code == 200, r.text
    tid = r.json()["ticket_ids"][0]

    t = client.get(f"/api/tickets/{tid}").json()
    assert t["source"] == "zendesk" and t["external_id"] == "zendesk-123"
    assert t["workspace"] == "demo_generic" and t["status"] == "triaged"
    assert "jane@corp.example" not in t["body"]  # PII masked before storage

    (m1, path1, note), (m2, path2, tags) = zd.writes
    assert path1 == "/api/v2/tickets/123.json"
    comment = note["ticket"]["comment"]
    assert comment["public"] is False  # internal note, never a public reply
    assert "Category: Billing" in comment["body"] and "Suggested reply" in comment["body"]
    assert "jane@corp.example" not in comment["body"]
    assert path2 == "/api/v2/tickets/123/tags.json"
    assert tags == {"tags": ["triagekit_billing", "triagekit_priority_medium"]}
    assert set(note["ticket"]) == {"comment"}  # no status, assignee or public fields touched


def test_webhook_retry_is_deduped(env, zd):
    client, _ = env
    payload = {"ticket_id": "7", "body": "Where can I download my invoices?"}
    first, second = post(client, payload).json(), post(client, payload).json()
    assert first["created"] == 1 and second == {**first, "created": 0, "duplicates": 1}
    assert len(zd.writes) == 2  # one note + one tag call, not repeated


def test_webhook_rejects_bad_or_missing_signature(env, zd):
    client, _ = env
    body = json.dumps({"ticket_id": "1", "body": "hi"}).encode()
    assert post(client, None, headers=sign(body, secret="wrong"), raw=body).status_code == 401
    assert post(client, None, headers={"Content-Type": "application/json"},
                raw=body).status_code == 401
    assert zd.calls == []


def test_webhook_not_configured_returns_503():
    service = TriageService(session_factory(get_engine("sqlite://")), HashEmbedder())
    app = create_app(service, sync_processing=True, frontend_dist=None, zendesk=ZendeskConfig())
    with TestClient(app) as client:
        assert post(client, {"ticket_id": "1", "body": "x"}).status_code == 503


def test_webhook_fetches_ticket_when_body_missing_or_json_broken(env, zd):
    client, _ = env
    r = post(client, {"ticket_id": 55})
    assert r.status_code == 200, r.text
    assert zd.calls[0][:2] == ("GET", "/api/v2/tickets/55.json")
    t = client.get(f"/api/tickets/{r.json()['ticket_ids'][0]}").json()
    assert t["subject"] == "Invoice question"

    broken = b'{"ticket_id": "56", "body": "she said "hi" and left"}'
    r = post(client, None, raw=broken)
    assert r.status_code == 200, r.text
    assert ("GET", "/api/v2/tickets/56.json", None) in zd.calls

    assert post(client, None, raw=b'{"body": "no id"}').status_code == 400


def test_non_zendesk_tickets_are_not_written_back(env, zd):
    client, _ = env
    paste(client, "Where can I download my invoices?")
    assert zd.calls == []


def test_zendesk_failure_keeps_prediction(monkeypatch):
    zd = FakeZendesk(fail=True)
    service = TriageService(
        session_factory(get_engine("sqlite://")), HashEmbedder(),
        client_factory=lambda ws: LLMClient([provider("fake")],
                                            client_factory=lambda p: FakeProvider(responder)),
    )
    zclient = ZendeskClient(CFG, httpx.Client(transport=httpx.MockTransport(zd)),
                            sleep=lambda s: None)
    app = create_app(service, sync_processing=True, frontend_dist=None, zendesk=CFG,
                     zendesk_client=zclient)
    with TestClient(app) as client:
        r = post(client, {"ticket_id": "9", "body": "Where can I download my invoices?"})
        t = client.get(f"/api/tickets/{r.json()['ticket_ids'][0]}").json()
    assert t["status"] == "triaged" and t["prediction"]["category"] == "Billing"
    # 5xx is not retried: adding a comment isn't idempotent, so a retry could duplicate it
    assert [c[:2] for c in zd.calls] == [("PUT", "/api/v2/tickets/9.json")]


def test_client_backs_off_on_429():
    responses = iter([httpx.Response(429, headers={"Retry-After": "3"}), httpx.Response(200)])
    slept = []
    zc = ZendeskClient(CFG, httpx.Client(transport=httpx.MockTransport(lambda r: next(responses))),
                       sleep=slept.append)
    zc.add_internal_note("1", "x")
    assert slept == [3.0]


def pred(**kw) -> PredictionRow:
    base = dict(
        category="Tickets / business rules", priority="high", sentiment="angry", confidence=0.82,
        needs_escalation=True, escalation_reasons_json=[
            {"rule": "sentiment", "detail": "sentiment is angry"},
            {"rule": "keyword", "detail": "matched 'refund'"}],
        draft_reply="Hi Sam,\n\nGo to Admin Center > Objects and rules > Triggers.\n",
        draft_skipped=False, no_grounded_answer=False, sources_json=[
            {"chunk_id": "a#1", "title": "Why didn't my trigger fire?", "heading": "Answer",
             "text": "...", "source": "https://hc.example/a/1", "used": True},
            {"chunk_id": "b#0", "title": "Unused", "heading": "", "text": "...",
             "source": "https://hc.example/b", "used": False}],
        provider="groq", model="openai/gpt-oss-120b", tokens_in=1500, tokens_out=200, error=None,
    )
    return PredictionRow(**{**base, **kw})


def test_format_note_and_tags():
    p = pred()
    note = format_note(p)
    assert note.startswith("TriageKit triage (automated, internal")
    assert "Priority: high" in note and "Confidence: 0.82" in note
    assert "ESCALATE to a human:\n  - sentiment: sentiment is angry\n  - keyword:" in note
    assert "Go to Admin Center > Objects and rules > Triggers." in note
    assert "Why didn't my trigger fire? - Answer: https://hc.example/a/1" in note
    assert "Unused" not in note and "1700 tokens" in note
    assert ticket_tags(p) == ["triagekit_tickets_business_rules", "triagekit_priority_high",
                              "triagekit_escalate"]


def test_format_note_without_draft_or_classification():
    assert "No grounded answer" in format_note(pred(draft_reply=None, no_grounded_answer=True))
    assert "No reply drafted" in format_note(pred(draft_reply=None, draft_skipped=True))
    failed = pred(category=None, priority=None, sentiment=None, confidence=None,
                  error="AllProvidersFailed")
    assert "Classification failed: AllProvidersFailed" in format_note(failed)
    assert ticket_tags(failed) == ["triagekit_escalate"]


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("ZENDESK_SUBDOMAIN", " acme ")
    monkeypatch.setenv("ZENDESK_EMAIL", "a@b.example")
    monkeypatch.setenv("ZENDESK_API_TOKEN", "t")
    monkeypatch.setenv("ZENDESK_WEBHOOK_SECRET", "")
    monkeypatch.setenv("ZENDESK_ADD_TAGS", "0")
    monkeypatch.delenv("ZENDESK_WORKSPACE", raising=False)
    cfg = ZendeskConfig.from_env()
    assert cfg.subdomain == "acme" and cfg.can_write_back and not cfg.can_receive
    assert cfg.workspace == "vendor_zendesk" and cfg.add_tags is False

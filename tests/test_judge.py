import csv
import json

import pytest

from app.llm.client import LLMClient
from eval import run_judge_eval as rje
from tests.fakes import FakeProvider, factory, provider

DRAFT = "Hello,\n\nRefunds go back to your original payment method.\n\nBest regards,\nSupport"
PLANTED = "Refunds usually arrive within 24 hours."


def claims(*items):
    return json.dumps({"claims": [
        {"claim": c, "verdict": v, "source_id": "billing-refunds#1", "evidence": "x"}
        for c, v in items
    ]})


def responder(request):
    reply = request["messages"][-1]["content"]
    assert "[billing-refunds#1]" in reply  # cited chunk text is shown to the judge
    if "24 hours" in reply:
        return claims(("Refunds go to the original payment method", "supported"),
                      ("Refunds arrive within 24 hours", "contradicted"))
    if "dg-003 marker" in reply:
        return claims(("Annual billing is cheaper", "unsupported"))
    return claims(("Refunds go to the original payment method", "supported"))


@pytest.fixture
def judge(monkeypatch):
    fake = FakeProvider(responder)
    monkeypatch.setattr(
        rje, "judge_client",
        lambda: LLMClient([provider("groq")], client_factory=factory({"groq": fake})),
    )
    return fake


def pipeline_run(tmp_path, split="test"):
    tickets = [
        {"id": "dg-001", "draft_reply": DRAFT, "no_grounded_answer": False,
         "sources_used": ["billing-refunds#1"]},
        {"id": "dg-003", "draft_reply": DRAFT.replace("Refunds", "dg-003 marker Refunds"),
         "no_grounded_answer": False, "sources_used": ["billing-refunds#1"]},
        {"id": "dg-005", "draft_reply": None, "no_grounded_answer": True, "sources_used": []},
    ]
    path = tmp_path / "demo_generic_pipeline_x.json"
    path.write_text(json.dumps({"split": split, "tickets": tickets}), encoding="utf-8")
    return path


def test_insert_sentence_goes_before_sign_off():
    out = rje.insert_sentence(DRAFT, PLANTED)
    assert out.split("\n\n")[-2] == PLANTED and out.endswith("Best regards,\nSupport")
    assert rje.insert_sentence("One paragraph.", PLANTED) == f"One paragraph.\n\n{PLANTED}"


def test_match_claim_needs_enough_overlap():
    cs = [rje.JudgedClaim(claim="Refunds arrive within 24 hours", verdict="contradicted"),
          rje.JudgedClaim(claim="SSO is on Business", verdict="supported")]
    assert rje.match_claim(PLANTED, cs).verdict == "contradicted"
    assert rje.match_claim("Phone support on weekends for Team", cs) is None


def test_judge_run_scores_drafts_planted_errors_and_spot_check(tmp_path, judge):
    planted = tmp_path / "planted.csv"
    planted.write_text(f"id,kind,sentence\ndg-001,number,{PLANTED}\n", encoding="utf-8")
    out = tmp_path / "out"
    rec = rje.run("demo_generic", pipeline_run(tmp_path), planted, out_dir=out)

    j = rec["judge"]
    assert (j["drafts"], j["claims"], j["unsupported"], j["contradicted"]) == (2, 2, 1, 0)
    assert j["faithful_rate"] == 0.5 and j["supported_rate"] == 0.5
    assert rec["planted"] == {"n": 1, "detected": 1, "detection_rate": 1.0,
                              "missed_entirely": 0, "by_kind": {"number": "1/1"}}

    spot = out / "runs" / f"{rec['run_id']}_spotcheck.csv"
    rows = list(csv.DictReader(spot.open(encoding="utf-8")))
    assert [(r["id"], r["verdict"]) for r in rows] == [("dg-003", "unsupported")]
    rows[0]["agree"] = "1"
    with spot.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rec2 = rje.run("demo_generic", pipeline_run(tmp_path), spot_check=spot, out_dir=out)
    assert rec2["spot_check"]["agreement"] == 1.0
    assert "Draft faithfulness" in (out / "results.md").read_text(encoding="utf-8")


def test_train_run_must_not_write_to_eval_results(tmp_path, judge):
    with pytest.raises(ValueError, match="--out-dir"):
        rje.run("demo_generic", pipeline_run(tmp_path, split="train"))


def test_judge_prompt_skips_pleasantries_and_uses_only_sources():
    text = rje.PROMPT_PATH.read_text(encoding="utf-8")
    assert "ONLY the cited sources" in text and "Skip greetings" in text

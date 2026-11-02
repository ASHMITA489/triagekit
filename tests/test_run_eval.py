import json

from app.paths import EVAL_DIR
from eval.run_eval import main, run

SYNTHETIC = EVAL_DIR / "datasets" / "synthetic_labeled" / "demo_generic.csv"


def test_run_eval_tfidf_writes_outputs(tmp_path):
    rec = run(SYNTHETIC, "tfidf", "demo_generic", out_dir=tmp_path)
    assert set(rec["targets"]) == {"category", "priority", "sentiment"}
    assert rec["n_train"] + rec["n_test"] == 96
    results = json.loads((tmp_path / "results.json").read_text())
    assert "demo_generic:tfidf" in results
    assert "| demo_generic | tfidf | category |" in (tmp_path / "results.md").read_text()
    assert (tmp_path / "figures" / "demo_generic_tfidf_category.png").exists()
    assert len(list((tmp_path / "runs").glob("*.json"))) == 1


def test_cli_fails_cleanly_on_wrong_workspace_labels(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("id,text,category,split\n1,hi,Nope,train\n2,yo,Nope,test\n")
    args = ["--dataset", str(bad), "--workspace", "demo_generic", "--out-dir", str(tmp_path)]
    assert main(args) == 1

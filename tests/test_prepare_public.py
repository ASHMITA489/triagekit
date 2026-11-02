import pandas as pd

from scripts.prepare_public_dataset import build


def _raw():
    rows = []
    for cat, intent in [("ACCOUNT", "recover_password"), ("REFUND", "get_refund"),
                        ("ORDER", "track_order")]:
        for i in range(20):
            rows.append({"instruction": f"{intent} question {i}", "category": cat,
                         "intent": intent, "response": "r", "flags": "B"})
    return pd.DataFrame(rows)


def test_native_mode_keeps_categories_and_splits():
    df = build(_raw(), "native", per_class=10, test_frac=0.3, seed=1)
    assert set(df["category"]) == {"ACCOUNT", "REFUND", "ORDER"}
    assert len(df) == 30
    assert set(df["split"]) == {"train", "test"}
    assert df["id"].is_unique


def test_mapped_mode_drops_unmapped_intents():
    df = build(_raw(), "mapped", per_class=10, test_frac=0.3, seed=1)
    assert set(df["category"]) == {"Account / access", "Billing"}

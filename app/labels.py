"""Fixed label sets shared by the pipeline and the eval harness."""

PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "urgent")
SENTIMENTS: tuple[str, ...] = ("positive", "neutral", "negative", "angry")
RISK_FLAGS: tuple[str, ...] = (
    "legal",
    "refund_dispute",
    "security",
    "data_loss",
    "churn_threat",
    "injection_attempt",
)

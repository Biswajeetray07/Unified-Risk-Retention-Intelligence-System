# ============================================================================
# src/decisioning/ — Business Decision Layer
# ============================================================================
# Responsibilities:
#   - Convert ML scores into actionable business decisions
#   - Churn retention actions (discount, outreach, email, no_action)
#   - Fraud prevention actions (block, review, flag, allow)
#   - Configurable thresholds (no hardcoded rules)
#   - Full audit trail for compliance
# ============================================================================

from src.decisioning.policy_engine import (
    Decision,
    ChurnThresholds,
    FraudThresholds,
    classify_risk,
    decide_churn_action,
    decide_fraud_action,
    batch_churn_decisions,
    batch_fraud_decisions,
)

__all__ = [
    "Decision",
    "ChurnThresholds",
    "FraudThresholds",
    "classify_risk",
    "decide_churn_action",
    "decide_fraud_action",
    "batch_churn_decisions",
    "batch_fraud_decisions",
]

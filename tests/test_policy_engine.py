# ============================================================================
# URRIS v3.5 — Tests for Business Policy Engine
# ============================================================================

import pytest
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


# ═══════════════════════════════════════════════════════════════════════════
# RISK CLASSIFICATION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestClassifyRisk:
    """Tests for classify_risk()."""

    def test_critical(self):
        assert classify_risk(0.85) == "critical"

    def test_high(self):
        assert classify_risk(0.65) == "high"

    def test_medium(self):
        assert classify_risk(0.35) == "medium"

    def test_low(self):
        assert classify_risk(0.15) == "low"

    def test_boundary_critical(self):
        assert classify_risk(0.81) == "critical"

    def test_boundary_exact(self):
        # Exact threshold values: score > threshold means it's at least that level
        assert classify_risk(0.8) == "high"  # not strictly > 0.8

    def test_custom_thresholds(self):
        assert classify_risk(0.5, critical=0.9, high=0.7, medium=0.4) == "medium"


# ═══════════════════════════════════════════════════════════════════════════
# CHURN DECISION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestChurnDecisions:
    """Tests for decide_churn_action()."""

    def test_returns_decision(self):
        d = decide_churn_action(0.5)
        assert isinstance(d, Decision)

    def test_high_score_high_value_gets_discount(self):
        d = decide_churn_action(0.85, "high")
        assert d.action == "offer_discount"
        assert d.risk_level == "critical"
        assert d.priority == 1

    def test_high_score_medium_value_gets_outreach(self):
        d = decide_churn_action(0.85, "medium")
        assert d.action == "personal_outreach"

    def test_high_score_low_value_gets_outreach(self):
        d = decide_churn_action(0.85, "low")
        assert d.action == "personal_outreach"

    def test_medium_score_gets_email(self):
        d = decide_churn_action(0.65)
        assert d.action == "engagement_email"
        assert d.risk_level == "high"

    def test_low_score_gets_no_action(self):
        d = decide_churn_action(0.15)
        assert d.action == "no_action"
        assert d.risk_level == "low"

    def test_has_reason(self):
        d = decide_churn_action(0.85, "high")
        assert len(d.reason) > 0
        assert "85%" in d.reason

    def test_has_rule(self):
        d = decide_churn_action(0.85, "high")
        assert "critical" in d.rule
        assert "high" in d.rule

    def test_has_metadata(self):
        d = decide_churn_action(0.85, "high")
        assert "estimated_cost" in d.metadata
        assert d.metadata["customer_value"] == "high"

    def test_invalid_score_raises(self):
        with pytest.raises(ValueError):
            decide_churn_action(1.5)

    def test_invalid_value_raises(self):
        with pytest.raises(ValueError):
            decide_churn_action(0.5, "platinum")

    def test_custom_thresholds(self):
        t = ChurnThresholds(critical=0.95, high=0.7, medium=0.4)
        d = decide_churn_action(0.85, "high", thresholds=t)
        # 0.85 > 0.7 (high) but < 0.95 (critical) → engagement_email
        assert d.action == "engagement_email"

    def test_score_stored(self):
        d = decide_churn_action(0.42)
        assert d.score == 0.42


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD DECISION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFraudDecisions:
    """Tests for decide_fraud_action()."""

    def test_returns_decision(self):
        d = decide_fraud_action(0.5)
        assert isinstance(d, Decision)

    def test_critical_score_blocks(self):
        d = decide_fraud_action(0.95)
        assert d.action == "block_transaction"
        assert d.risk_level == "critical"
        assert d.priority == 1

    def test_high_score_reviews(self):
        d = decide_fraud_action(0.75)
        assert d.action == "manual_review"
        assert d.risk_level == "high"

    def test_medium_score_flags(self):
        d = decide_fraud_action(0.45)
        assert d.action == "flag_monitor"
        assert d.risk_level == "medium"

    def test_low_score_allows(self):
        d = decide_fraud_action(0.1)
        assert d.action == "allow"
        assert d.risk_level == "low"

    def test_has_sla(self):
        d = decide_fraud_action(0.95)
        assert d.metadata["sla_minutes"] == 0

    def test_manual_review_sla(self):
        d = decide_fraud_action(0.75)
        assert d.metadata["sla_minutes"] == 30

    def test_value_escalation(self):
        """High amount + moderate score → escalate to manual_review."""
        d = decide_fraud_action(0.55, amount=8000)
        assert d.action == "manual_review"
        assert d.metadata["escalated"] is True

    def test_no_escalation_low_amount(self):
        d = decide_fraud_action(0.55, amount=100)
        assert d.action == "flag_monitor"
        assert d.metadata["escalated"] is False

    def test_no_escalation_already_blocked(self):
        d = decide_fraud_action(0.95, amount=10000)
        assert d.action == "block_transaction"
        assert d.metadata["escalated"] is False

    def test_invalid_score_raises(self):
        with pytest.raises(ValueError):
            decide_fraud_action(-0.1)

    def test_custom_thresholds(self):
        t = FraudThresholds(critical=0.95, high=0.8, medium=0.4)
        d = decide_fraud_action(0.85, thresholds=t)
        assert d.action == "manual_review"


# ═══════════════════════════════════════════════════════════════════════════
# THRESHOLD CONFIGURATION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestThresholdConfig:
    """Tests for threshold dataclasses."""

    def test_churn_defaults(self):
        t = ChurnThresholds()
        assert t.critical == 0.8
        assert t.high == 0.6
        assert t.medium == 0.3

    def test_fraud_defaults(self):
        t = FraudThresholds()
        assert t.critical == 0.9
        assert t.high == 0.7
        assert t.medium == 0.3

    def test_invalid_order_raises(self):
        with pytest.raises(ValueError):
            ChurnThresholds(critical=0.5, high=0.8, medium=0.3)

    def test_custom_valid(self):
        t = FraudThresholds(critical=0.95, high=0.85, medium=0.5)
        assert t.critical == 0.95


# ═══════════════════════════════════════════════════════════════════════════
# BATCH DECISION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestBatchDecisions:
    """Tests for batch decisioning."""

    def test_batch_churn_returns_list(self):
        decisions = batch_churn_decisions([0.9, 0.5, 0.1])
        assert isinstance(decisions, list)
        assert len(decisions) == 3

    def test_batch_churn_sorted_by_priority(self):
        decisions = batch_churn_decisions(
            [0.1, 0.9, 0.5],
            ["low", "high", "medium"],
        )
        priorities = [d.priority for d in decisions]
        assert priorities == sorted(priorities)

    def test_batch_fraud_returns_list(self):
        decisions = batch_fraud_decisions([0.95, 0.1])
        assert isinstance(decisions, list)
        assert len(decisions) == 2

    def test_batch_fraud_with_amounts(self):
        decisions = batch_fraud_decisions(
            [0.55, 0.55],
            amounts=[100, 8000],
        )
        actions = [d.action for d in decisions]
        assert "manual_review" in actions  # escalated one

    def test_batch_churn_mismatched_length_raises(self):
        with pytest.raises(ValueError):
            batch_churn_decisions([0.5, 0.3], ["high"])

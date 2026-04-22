# ============================================================================
# URRIS v3.5 — Business Policy Engine
# ============================================================================
# Pure business-rule layer that converts ML scores into actionable decisions.
#
# Design Principles:
#   - NO ML inside this layer — only deterministic rules
#   - All thresholds are configurable (override defaults via kwargs)
#   - Every decision is fully auditable (returns rule that fired)
#   - Simple, interpretable, easy for compliance review
#
# Usage:
#   decision = decide_churn_action(score=0.85, customer_value="high")
#   decision = decide_fraud_action(score=0.92)
# ============================================================================

import sys
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

# ── Force UTF-8 on Windows ────────────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class ChurnThresholds:
    """
    Configurable thresholds for churn decisioning.

    Adjust these based on business capacity and cost tolerance.
    Higher thresholds = fewer interventions = lower cost but more churn.
    Lower thresholds = more interventions = higher cost but less churn.
    """

    critical: float = 0.8    # score > critical → strongest intervention
    high: float = 0.6        # score > high → moderate intervention
    medium: float = 0.3      # score > medium → light touch

    def __post_init__(self):
        if not (0 < self.medium < self.high < self.critical < 1):
            raise ValueError(
                f"Thresholds must satisfy 0 < medium ({self.medium}) "
                f"< high ({self.high}) < critical ({self.critical}) < 1"
            )


@dataclass
class FraudThresholds:
    """
    Configurable thresholds for fraud decisioning.

    These map to operational actions:
        critical → block (automated)
        high     → hold for manual review
        medium   → allow with flag
    """

    critical: float = 0.9    # score > critical → block
    high: float = 0.7        # score > high → manual review
    medium: float = 0.3      # score > medium → flag for monitoring

    def __post_init__(self):
        if not (0 < self.medium < self.high < self.critical < 1):
            raise ValueError(
                f"Thresholds must satisfy 0 < medium ({self.medium}) "
                f"< high ({self.high}) < critical ({self.critical}) < 1"
            )


# ── Default singleton instances ────────────────────────────────────────────
DEFAULT_CHURN_THRESHOLDS = ChurnThresholds()
DEFAULT_FRAUD_THRESHOLDS = FraudThresholds()


# ═══════════════════════════════════════════════════════════════════════════
# DECISION OUTPUT
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class Decision:
    """
    Structured decision output from the policy engine.

    Attributes:
        risk_level: "critical", "high", "medium", or "low"
        action: The specific action to take
        reason: Human-readable explanation of why this action was chosen
        score: The original ML score that triggered this decision
        rule: Which rule fired (for audit trail)
        priority: 1 (highest) to 4 (lowest) — for queue ordering
        metadata: Optional extra context
    """

    risk_level: str
    action: str
    reason: str
    score: float
    rule: str
    priority: int
    metadata: dict = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════
# RISK LEVEL CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════


def classify_risk(
    score: float,
    critical: float = 0.8,
    high: float = 0.6,
    medium: float = 0.3,
) -> str:
    """
    Classify a score into a risk level.

    Args:
        score: ML probability score (0-1).
        critical: Threshold for "critical" risk.
        high: Threshold for "high" risk.
        medium: Threshold for "medium" risk.

    Returns:
        "critical", "high", "medium", or "low".
    """
    if score > critical:
        return "critical"
    elif score > high:
        return "high"
    elif score > medium:
        return "medium"
    else:
        return "low"


# ═══════════════════════════════════════════════════════════════════════════
# CHURN DECISIONING
# ═══════════════════════════════════════════════════════════════════════════


# ── Churn action definitions ──────────────────────────────────────────────
CHURN_ACTIONS = {
    "offer_discount": {
        "action": "offer_discount",
        "description": "Offer personalized discount + personal call from account manager",
        "estimated_cost": 150,
        "priority": 1,
    },
    "personal_outreach": {
        "action": "personal_outreach",
        "description": "Schedule personal outreach call with customer success team",
        "estimated_cost": 50,
        "priority": 2,
    },
    "engagement_email": {
        "action": "engagement_email",
        "description": "Send targeted re-engagement email campaign",
        "estimated_cost": 5,
        "priority": 3,
    },
    "no_action": {
        "action": "no_action",
        "description": "No intervention needed — customer is healthy",
        "estimated_cost": 0,
        "priority": 4,
    },
}


def decide_churn_action(
    score: float,
    customer_value: str = "medium",
    thresholds: Optional[ChurnThresholds] = None,
) -> Decision:
    """
    Decide the retention action based on churn score and customer value.

    Business Rules:
        1. score > 0.8 AND high-value → offer_discount (max retention effort)
        2. score > 0.8 AND medium/low → personal_outreach
        3. score > 0.6                → engagement_email
        4. score > 0.3                → engagement_email (light)
        5. else                       → no_action

    Args:
        score: Churn probability (0-1) from the ML model.
        customer_value: Customer segment — "high", "medium", or "low".
        thresholds: Custom threshold overrides.

    Returns:
        Decision with risk_level, action, reason, and audit trail.

    Example:
        >>> d = decide_churn_action(0.85, "high")
        >>> d.action   # "offer_discount"
        >>> d.priority # 1
    """
    if not 0 <= score <= 1:
        raise ValueError(f"Score must be 0-1, got {score}")

    customer_value = customer_value.lower()
    if customer_value not in ("high", "medium", "low"):
        raise ValueError(f"customer_value must be high/medium/low, got '{customer_value}'")

    t = thresholds or DEFAULT_CHURN_THRESHOLDS
    risk_level = classify_risk(score, t.critical, t.high, t.medium)

    # ── Decision logic ─────────────────────────────────────────────────
    if score > t.critical and customer_value == "high":
        action_key = "offer_discount"
        rule = f"score({score:.2f}) > critical({t.critical}) AND value=high"
        reason = (
            f"High-value customer at critical churn risk ({score:.0%}). "
            f"Offering discount to maximize retention probability."
        )
    elif score > t.critical:
        action_key = "personal_outreach"
        rule = f"score({score:.2f}) > critical({t.critical}) AND value={customer_value}"
        reason = (
            f"Customer at critical churn risk ({score:.0%}). "
            f"Scheduling personal outreach (value={customer_value})."
        )
    elif score > t.high:
        action_key = "engagement_email"
        rule = f"score({score:.2f}) > high({t.high})"
        reason = (
            f"Elevated churn risk ({score:.0%}). "
            f"Sending targeted re-engagement campaign."
        )
    elif score > t.medium:
        action_key = "engagement_email"
        rule = f"score({score:.2f}) > medium({t.medium})"
        reason = (
            f"Moderate churn risk ({score:.0%}). "
            f"Adding to light-touch email sequence."
        )
    else:
        action_key = "no_action"
        rule = f"score({score:.2f}) <= medium({t.medium})"
        reason = f"Low churn risk ({score:.0%}). No intervention needed."

    action_info = CHURN_ACTIONS[action_key]

    decision = Decision(
        risk_level=risk_level,
        action=action_info["action"],
        reason=reason,
        score=score,
        rule=rule,
        priority=action_info["priority"],
        metadata={
            "customer_value": customer_value,
            "estimated_cost": action_info["estimated_cost"],
            "description": action_info["description"],
        },
    )

    logger.debug(
        f"  Churn decision: score={score:.2f} value={customer_value} "
        f"-> {action_info['action']} ({risk_level})"
    )

    return decision


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD DECISIONING
# ═══════════════════════════════════════════════════════════════════════════


# ── Fraud action definitions ──────────────────────────────────────────────
FRAUD_ACTIONS = {
    "block_transaction": {
        "action": "block_transaction",
        "description": "Block transaction immediately — notify customer and fraud team",
        "sla_minutes": 0,
        "priority": 1,
    },
    "manual_review": {
        "action": "manual_review",
        "description": "Hold transaction for manual review by fraud analyst",
        "sla_minutes": 30,
        "priority": 2,
    },
    "flag_monitor": {
        "action": "flag_monitor",
        "description": "Allow transaction but flag for post-hoc monitoring",
        "sla_minutes": 1440,
        "priority": 3,
    },
    "allow": {
        "action": "allow",
        "description": "Allow transaction — no fraud indicators detected",
        "sla_minutes": None,
        "priority": 4,
    },
}


def decide_fraud_action(
    score: float,
    thresholds: Optional[FraudThresholds] = None,
    amount: Optional[float] = None,
) -> Decision:
    """
    Decide the fraud action based on the fraud score.

    Business Rules:
        1. score > 0.9              → block_transaction
        2. score > 0.7              → manual_review
        3. score > 0.3              → flag_monitor
        4. else                     → allow

    Bonus rule:
        If amount > $5000 AND score > 0.5 → escalate to manual_review
        (high-value transactions get extra scrutiny)

    Args:
        score: Fraud probability (0-1) from the ML model.
        thresholds: Custom threshold overrides.
        amount: Optional transaction amount for value-based escalation.

    Returns:
        Decision with risk_level, action, reason, and audit trail.

    Example:
        >>> d = decide_fraud_action(0.95)
        >>> d.action   # "block_transaction"
        >>> d.priority # 1
    """
    if not 0 <= score <= 1:
        raise ValueError(f"Score must be 0-1, got {score}")

    t = thresholds or DEFAULT_FRAUD_THRESHOLDS
    risk_level = classify_risk(score, t.critical, t.high, t.medium)

    # ── Decision logic ─────────────────────────────────────────────────
    if score > t.critical:
        action_key = "block_transaction"
        rule = f"score({score:.2f}) > critical({t.critical})"
        reason = (
            f"Critical fraud risk ({score:.0%}). "
            f"Transaction blocked automatically."
        )
    elif score > t.high:
        action_key = "manual_review"
        rule = f"score({score:.2f}) > high({t.high})"
        reason = (
            f"High fraud risk ({score:.0%}). "
            f"Transaction held for analyst review (SLA: 30min)."
        )
    elif score > t.medium:
        action_key = "flag_monitor"
        rule = f"score({score:.2f}) > medium({t.medium})"
        reason = (
            f"Moderate fraud risk ({score:.0%}). "
            f"Transaction allowed but flagged for monitoring."
        )
    else:
        action_key = "allow"
        rule = f"score({score:.2f}) <= medium({t.medium})"
        reason = f"Low fraud risk ({score:.0%}). Transaction allowed."

    # ── Value-based escalation ─────────────────────────────────────────
    escalated = False
    if amount is not None and amount > 5000 and score > 0.5:
        if action_key in ("flag_monitor", "allow"):
            action_key = "manual_review"
            rule += f" + ESCALATED (amount=${amount:,.2f} > $5000)"
            reason += f" ESCALATED: High-value transaction (${amount:,.2f})."
            risk_level = "high"
            escalated = True

    action_info = FRAUD_ACTIONS[action_key]

    decision = Decision(
        risk_level=risk_level,
        action=action_info["action"],
        reason=reason,
        score=score,
        rule=rule,
        priority=action_info["priority"],
        metadata={
            "sla_minutes": action_info["sla_minutes"],
            "description": action_info["description"],
            "escalated": escalated,
            "amount": amount,
        },
    )

    logger.debug(
        f"  Fraud decision: score={score:.2f} "
        f"-> {action_info['action']} ({risk_level})"
    )

    return decision


# ═══════════════════════════════════════════════════════════════════════════
# BATCH DECISIONING
# ═══════════════════════════════════════════════════════════════════════════


def batch_churn_decisions(
    scores: list[float],
    customer_values: list[str] = None,
    thresholds: Optional[ChurnThresholds] = None,
) -> list[Decision]:
    """
    Batch churn decisions for a list of customers.

    Args:
        scores: List of churn probabilities.
        customer_values: List of customer value segments.
        thresholds: Custom thresholds.

    Returns:
        List of Decision objects, sorted by priority (highest first).
    """
    if customer_values is None:
        customer_values = ["medium"] * len(scores)

    if len(scores) != len(customer_values):
        raise ValueError("scores and customer_values must be same length")

    decisions = [
        decide_churn_action(s, v, thresholds)
        for s, v in zip(scores, customer_values)
    ]

    decisions.sort(key=lambda d: (d.priority, -d.score))
    return decisions


def batch_fraud_decisions(
    scores: list[float],
    amounts: list[float] = None,
    thresholds: Optional[FraudThresholds] = None,
) -> list[Decision]:
    """
    Batch fraud decisions for a list of transactions.

    Args:
        scores: List of fraud probabilities.
        amounts: Optional list of transaction amounts.
        thresholds: Custom thresholds.

    Returns:
        List of Decision objects, sorted by priority (highest first).
    """
    if amounts is None:
        amounts = [None] * len(scores)

    decisions = [
        decide_fraud_action(s, thresholds, a)
        for s, a in zip(scores, amounts)
    ]

    decisions.sort(key=lambda d: (d.priority, -d.score))
    return decisions


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  URRIS v3.5 — Policy Engine Demo")
    print("=" * 55)

    # Churn examples
    print("\n--- Churn Decisions ---")
    test_cases = [
        (0.92, "high"),
        (0.85, "medium"),
        (0.65, "low"),
        (0.35, "high"),
        (0.15, "medium"),
    ]
    for score, value in test_cases:
        d = decide_churn_action(score, value)
        print(f"  score={score:.2f} value={value:6s} -> "
              f"{d.action:20s} [{d.risk_level:8s}] P{d.priority}")

    # Fraud examples
    print("\n--- Fraud Decisions ---")
    fraud_cases = [
        (0.95, 200),
        (0.75, 100),
        (0.55, 8000),  # should escalate
        (0.35, 50),
        (0.10, 25),
    ]
    for score, amount in fraud_cases:
        d = decide_fraud_action(score, amount=amount)
        esc = " [ESCALATED]" if d.metadata.get("escalated") else ""
        print(f"  score={score:.2f} amt=${amount:>6,.0f} -> "
              f"{d.action:20s} [{d.risk_level:8s}] P{d.priority}{esc}")

# ============================================================================
# URRIS v3.5 — Business Metrics
# ============================================================================
# Translates ML predictions into dollar-value business impact.
#
# The core insight: accuracy doesn't matter — profit does.
#   - A churn model with 60% recall but smart targeting can save $500K/year
#   - A fraud model with 50% precision still prevents millions in losses
#
# Two functions:
#   churn_business_value()  → revenue saved by retention campaigns
#   fraud_business_value()  → losses prevented by fraud investigation
#
# All cost assumptions are configurable via function arguments.
# ============================================================================

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from loguru import logger

# ── Force UTF-8 on Windows ────────────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# 1. RESULT CONTAINERS
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class BusinessResult:
    """
    Container for business impact analysis.

    Attributes:
        model_type: 'churn' or 'fraud'.
        threshold: Classification threshold used.
        tp/fp/tn/fn: Confusion matrix counts.
        revenue_saved: Total revenue saved by correct interventions.
        cost_incurred: Total cost of actions taken (correct + incorrect).
        net_profit: revenue_saved - cost_incurred.
        missed_loss: Value lost due to missed positives (FN).
        roi: Return on investment (net_profit / cost_incurred).
        breakdown: Detailed line-item dict.
    """

    model_type: str = ""
    threshold: float = 0.5
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    revenue_saved: float = 0.0
    cost_incurred: float = 0.0
    net_profit: float = 0.0
    missed_loss: float = 0.0
    roi: float = 0.0
    breakdown: dict = field(default_factory=dict)

    def summary(self) -> str:
        """Return a formatted business impact summary."""
        lines = [
            f"\n{'='*55}",
            f"  Business Impact: {self.model_type}",
            f"  Threshold: {self.threshold}",
            f"{'='*55}",
            f"  Confusion Matrix:",
            f"    TP (correct catches):     {self.tp:>6,}",
            f"    FP (false alarms):        {self.fp:>6,}",
            f"    TN (correct ignores):     {self.tn:>6,}",
            f"    FN (missed):              {self.fn:>6,}",
            f"",
            f"  Financial Impact:",
            f"    Revenue saved (TP):     ${self.revenue_saved:>12,.2f}",
            f"    Cost incurred (TP+FP):  ${self.cost_incurred:>12,.2f}",
            f"    Missed losses (FN):     ${self.missed_loss:>12,.2f}",
            f"    ─────────────────────────────────────",
            f"    NET PROFIT:             ${self.net_profit:>12,.2f}",
            f"    ROI:                     {self.roi:>11.1f}%",
            f"{'='*55}",
        ]
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# 2. CHURN BUSINESS VALUE
# ═══════════════════════════════════════════════════════════════════════════


def churn_business_value(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
    revenue_per_save: float = 1000.0,
    cost_per_action: float = 100.0,
    avg_customer_ltv: float = 5000.0,
) -> BusinessResult:
    """
    Compute the business value of a churn prediction model.

    Business logic:
        - TP (true churn, predicted churn): We send a retention offer.
          The customer stays → we save their future revenue.
          Cost: retention action. Gain: saved revenue.
        - FP (no churn, predicted churn): We send an unnecessary offer.
          Cost: retention action. Gain: $0 (they weren't going to leave).
        - FN (true churn, predicted no churn): We miss a churner.
          They leave. Loss: their lifetime value.
        - TN (no churn, predicted no churn): Correct. No action needed.

    Args:
        y_true: True binary labels (0=retained, 1=churned).
        y_pred_proba: Predicted probability of churn (from predict_proba).
        threshold: Classification threshold.
        revenue_per_save: Revenue saved per correctly retained customer.
        cost_per_action: Cost of each retention action (email, discount, call).
        avg_customer_ltv: Average lifetime value lost per missed churner.

    Returns:
        BusinessResult with full financial breakdown.

    Example:
        >>> result = churn_business_value(y_test, model.predict_proba(X_test)[:, 1])
        >>> print(result.summary())
        >>> print(f"Net profit: ${result.net_profit:,.2f}")
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    y_pred = (y_pred_proba >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    # ── Financial calculations ─────────────────────────────────────────
    revenue_saved = tp * revenue_per_save         # churners we saved
    action_cost = (tp + fp) * cost_per_action     # all actions taken
    missed_loss = fn * avg_customer_ltv            # churners we missed
    net_profit = revenue_saved - action_cost

    roi = (net_profit / action_cost * 100) if action_cost > 0 else 0.0

    result = BusinessResult(
        model_type="Churn Retention",
        threshold=threshold,
        tp=tp, fp=fp, tn=tn, fn=fn,
        revenue_saved=revenue_saved,
        cost_incurred=action_cost,
        net_profit=net_profit,
        missed_loss=missed_loss,
        roi=roi,
        breakdown={
            "revenue_per_save": revenue_per_save,
            "cost_per_action": cost_per_action,
            "avg_customer_ltv": avg_customer_ltv,
            "customers_saved": tp,
            "false_alarms": fp,
            "missed_churners": fn,
            "total_actions": tp + fp,
        },
    )

    logger.info(result.summary())
    return result


# ═══════════════════════════════════════════════════════════════════════════
# 3. FRAUD BUSINESS VALUE
# ═══════════════════════════════════════════════════════════════════════════


def fraud_business_value(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
    avg_fraud_loss: float = 5000.0,
    investigation_cost: float = 200.0,
) -> BusinessResult:
    """
    Compute the business value of a fraud detection model.

    Business logic:
        - TP (real fraud, detected): Investigation catches fraud.
          We prevent the loss. Cost: investigation. Gain: prevented loss.
        - FP (legit txn, flagged): Unnecessary investigation.
          Cost: investigation + customer friction. Gain: $0.
        - FN (real fraud, missed): Fraud goes through undetected.
          Loss: full fraud amount.
        - TN (legit txn, not flagged): Correct. No cost.

    Args:
        y_true: True binary labels (0=legit, 1=fraud).
        y_pred_proba: Predicted probability of fraud.
        threshold: Classification threshold.
        avg_fraud_loss: Average loss per undetected fraud case.
        investigation_cost: Cost per fraud investigation.

    Returns:
        BusinessResult with full financial breakdown.

    Example:
        >>> result = fraud_business_value(y_test, model.predict_proba(X_test)[:, 1])
        >>> print(result.summary())
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    y_pred = (y_pred_proba >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    # ── Financial calculations ─────────────────────────────────────────
    prevented_loss = tp * avg_fraud_loss             # fraud we caught
    total_investigation = (tp + fp) * investigation_cost  # all investigations
    missed_loss = fn * avg_fraud_loss                 # fraud we missed
    net_profit = prevented_loss - total_investigation

    roi = (net_profit / total_investigation * 100) if total_investigation > 0 else 0.0

    result = BusinessResult(
        model_type="Fraud Prevention",
        threshold=threshold,
        tp=tp, fp=fp, tn=tn, fn=fn,
        revenue_saved=prevented_loss,
        cost_incurred=total_investigation,
        net_profit=net_profit,
        missed_loss=missed_loss,
        roi=roi,
        breakdown={
            "avg_fraud_loss": avg_fraud_loss,
            "investigation_cost": investigation_cost,
            "fraud_caught": tp,
            "false_alarms": fp,
            "fraud_missed": fn,
            "total_investigations": tp + fp,
        },
    )

    logger.info(result.summary())
    return result


# ═══════════════════════════════════════════════════════════════════════════
# 4. THRESHOLD OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════════════


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_type: str = "churn",
    thresholds: np.ndarray = None,
    **kwargs,
) -> tuple[float, BusinessResult]:
    """
    Find the classification threshold that maximizes net profit.

    Scans a range of thresholds and picks the one with the highest
    business value. This is often NOT 0.5 — for fraud, lower thresholds
    (more aggressive flagging) usually win because missing fraud is
    far more expensive than investigating a false alarm.

    Args:
        y_true: True labels.
        y_pred_proba: Predicted probabilities.
        model_type: 'churn' or 'fraud'.
        thresholds: Array of thresholds to scan. Defaults to 0.1–0.9 in 0.05 steps.
        **kwargs: Passed to churn_business_value or fraud_business_value.

    Returns:
        Tuple of (optimal_threshold, best_BusinessResult).

    Example:
        >>> best_t, best_result = find_optimal_threshold(y, proba, "fraud")
        >>> print(f"Optimal threshold: {best_t}")
        >>> print(best_result.summary())
    """
    if thresholds is None:
        thresholds = np.arange(0.10, 0.91, 0.05)

    value_fn = churn_business_value if model_type == "churn" else fraud_business_value

    best_profit = float("-inf")
    best_threshold = 0.5
    best_result = None
    all_results = []

    # Suppress per-threshold logging
    logger.disable("src.metrics.business_metrics")

    for t in thresholds:
        result = value_fn(y_true, y_pred_proba, threshold=round(t, 2), **kwargs)
        all_results.append((round(t, 2), result.net_profit, result))
        if result.net_profit > best_profit:
            best_profit = result.net_profit
            best_threshold = round(t, 2)
            best_result = result

    logger.enable("src.metrics.business_metrics")

    # Log the scan results
    logger.info(f"\n  Threshold scan ({model_type}):")
    for t, profit, _ in all_results:
        marker = " <-- BEST" if t == best_threshold else ""
        logger.info(f"    t={t:.2f}  profit=${profit:>12,.2f}{marker}")

    logger.info(f"\n  Optimal threshold: {best_threshold} (profit: ${best_profit:,.2f})")

    return best_threshold, best_result


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run business impact analysis:
        python -m src.metrics.business_metrics
    """
    from src.data.generator import generate_all
    from src.features.pipeline import build_pipeline, extract_features_and_target
    from src.models.train import train_churn_model, train_fraud_model

    print("=" * 55)
    print("  URRIS v3.5 — Business Impact Analysis")
    print("=" * 55)

    # ── Generate + train ───────────────────────────────────────────────
    datasets = generate_all(n_customers=5_000, n_transactions=50_000, seed=42)

    churn_pipe = build_pipeline("churn")
    churn_processed = churn_pipe.fit_transform(datasets["customers"])
    X_churn, y_churn = extract_features_and_target(churn_processed, "churn")

    fraud_pipe = build_pipeline("fraud", scaler="robust")
    fraud_processed = fraud_pipe.fit_transform(datasets["transactions"])
    X_fraud, y_fraud = extract_features_and_target(fraud_processed, "fraud")

    churn_model, _, churn_splits = train_churn_model(X_churn, y_churn)
    fraud_model, _, fraud_splits = train_fraud_model(X_fraud, y_fraud)

    # ── Business value at default threshold ────────────────────────────
    churn_proba = churn_model.predict_proba(churn_splits["X_test"])[:, 1]
    churn_result = churn_business_value(churn_splits["y_test"], churn_proba)
    print(churn_result.summary())

    fraud_proba = fraud_model.predict_proba(fraud_splits["X_test"])[:, 1]
    fraud_result = fraud_business_value(fraud_splits["y_test"], fraud_proba)
    print(fraud_result.summary())

    # ── Optimal threshold search ───────────────────────────────────────
    print("\n" + "-" * 55)
    print("  Threshold Optimization")
    print("-" * 55)

    best_t_churn, best_churn = find_optimal_threshold(
        churn_splits["y_test"], churn_proba, "churn"
    )
    print(f"\n  Churn optimal threshold: {best_t_churn}")
    print(best_churn.summary())

    best_t_fraud, best_fraud = find_optimal_threshold(
        fraud_splits["y_test"], fraud_proba, "fraud"
    )
    print(f"\n  Fraud optimal threshold: {best_t_fraud}")
    print(best_fraud.summary())

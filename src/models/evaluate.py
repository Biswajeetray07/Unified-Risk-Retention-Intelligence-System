# ============================================================================
# URRIS v3.5 — Full Model Evaluation
# ============================================================================
# Comprehensive evaluation module that combines ML metrics, business metrics,
# threshold optimization, and multi-model comparison into a single pipeline.
#
# This module sits above baseline.py and business_metrics.py, pulling them
# together into a unified evaluation workflow.
#
# Key functions:
#   full_evaluate()     → ML metrics + business impact + optimal threshold
#   compare_models()    → side-by-side table of multiple models
#   select_best_model() → picks winner based on configurable criteria
#
# Design:
#   - Every function returns structured data (dicts/DataFrames)
#   - All output is both logged and print-friendly
#   - Integrates with business_metrics for dollar-value impact
# ============================================================================

import sys
from typing import Optional, Literal

import numpy as np
import pandas as pd
from loguru import logger

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
)

from src.metrics.business_metrics import (
    churn_business_value,
    fraud_business_value,
    find_optimal_threshold,
    BusinessResult,
)

# ── Force UTF-8 on Windows ────────────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# 1. SINGLE MODEL EVALUATION
# ═══════════════════════════════════════════════════════════════════════════


def full_evaluate(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "model",
    model_type: Literal["churn", "fraud"] = "churn",
    optimize_threshold: bool = True,
) -> dict:
    """
    Comprehensive evaluation of a trained model.

    Combines three layers of evaluation:
        1. ML Metrics:   AUC-ROC, AUC-PR, Precision, Recall, F1, Accuracy
        2. Business:     Net profit, ROI, revenue saved / loss prevented
        3. Threshold:    Optimal threshold maximizing business profit

    Args:
        model: Fitted classifier with predict_proba().
        X_test: Test feature matrix.
        y_test: True labels.
        model_name: Display name for logging.
        model_type: "churn" or "fraud" — selects business value function.
        optimize_threshold: Whether to scan for optimal threshold.

    Returns:
        Dict with keys:
            - model_name, model_type
            - accuracy, precision, recall, f1, auc_roc, auc_pr
            - confusion_matrix, classification_report
            - business_result (BusinessResult at default threshold)
            - optimal_threshold, optimal_business (if optimize_threshold=True)

    Example:
        >>> results = full_evaluate(model, X_test, y_test, "LightGBM", "churn")
        >>> print(results["auc_roc"])
        >>> print(results["business_result"].summary())
    """
    logger.info("=" * 55)
    logger.info(f"  FULL EVALUATION: {model_name}")
    logger.info("=" * 55)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # ── Layer 1: ML Metrics ────────────────────────────────────────────
    auc_roc = round(roc_auc_score(y_test, y_proba), 4)
    auc_pr = round(average_precision_score(y_test, y_proba), 4)
    acc = round(accuracy_score(y_test, y_pred), 4)
    prec = round(precision_score(y_test, y_pred, zero_division=0), 4)
    rec = round(recall_score(y_test, y_pred, zero_division=0), 4)
    f1 = round(f1_score(y_test, y_pred, zero_division=0), 4)
    cm = confusion_matrix(y_test, y_pred)
    cr = classification_report(
        y_test, y_pred,
        target_names=["Negative", "Positive"],
        zero_division=0,
    )

    results = {
        "model_name": model_name,
        "model_type": model_type,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "confusion_matrix": cm,
        "classification_report": cr,
    }

    logger.info(f"  AUC-ROC:   {auc_roc:.4f}")
    logger.info(f"  AUC-PR:    {auc_pr:.4f}")
    logger.info(f"  Precision: {prec:.4f}")
    logger.info(f"  Recall:    {rec:.4f}")
    logger.info(f"  F1:        {f1:.4f}")

    # ── Layer 2: Business Metrics (default threshold = 0.5) ────────────
    biz_fn = churn_business_value if model_type == "churn" else fraud_business_value
    biz_result = biz_fn(y_test, y_proba, threshold=0.5)
    results["business_result"] = biz_result
    results["net_profit_default"] = biz_result.net_profit

    # ── Layer 3: Threshold Optimization ────────────────────────────────
    if optimize_threshold:
        opt_t, opt_biz = find_optimal_threshold(y_test, y_proba, model_type)
        results["optimal_threshold"] = opt_t
        results["optimal_business"] = opt_biz
        results["net_profit_optimized"] = opt_biz.net_profit

        # Recompute ML metrics at optimal threshold
        y_pred_opt = (y_proba >= opt_t).astype(int)
        results["precision_at_opt"] = round(precision_score(y_test, y_pred_opt, zero_division=0), 4)
        results["recall_at_opt"] = round(recall_score(y_test, y_pred_opt, zero_division=0), 4)
        results["f1_at_opt"] = round(f1_score(y_test, y_pred_opt, zero_division=0), 4)

        logger.info(f"\n  Optimal threshold: {opt_t}")
        logger.info(f"  Profit (default t=0.5):    ${biz_result.net_profit:>12,.2f}")
        logger.info(f"  Profit (optimal t={opt_t}):  ${opt_biz.net_profit:>12,.2f}")
        profit_lift = opt_biz.net_profit - biz_result.net_profit
        logger.info(f"  Profit lift:               ${profit_lift:>12,.2f}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# 2. PRINT EVALUATION REPORT
# ═══════════════════════════════════════════════════════════════════════════


def print_evaluation(results: dict) -> None:
    """
    Print a formatted evaluation report from full_evaluate() output.

    Args:
        results: Dict from full_evaluate().
    """
    name = results["model_name"]
    cm = results["confusion_matrix"]

    print(f"\n{'='*55}")
    print(f"  {name} — Full Evaluation Report")
    print(f"{'='*55}")
    print(f"\n  ML Metrics (threshold=0.5):")
    print(f"    AUC-ROC:   {results['auc_roc']:.4f}")
    print(f"    AUC-PR:    {results['auc_pr']:.4f}")
    print(f"    Precision: {results['precision']:.4f}")
    print(f"    Recall:    {results['recall']:.4f}")
    print(f"    F1:        {results['f1']:.4f}")
    print(f"    Accuracy:  {results['accuracy']:.4f}")

    print(f"\n  Confusion Matrix:")
    print(f"                   Predicted")
    print(f"                   Neg    Pos")
    print(f"    Actual Neg  [{cm[0][0]:>5d}  {cm[0][1]:>5d}]")
    print(f"    Actual Pos  [{cm[1][0]:>5d}  {cm[1][1]:>5d}]")

    if "business_result" in results:
        biz = results["business_result"]
        print(f"\n  Business Impact (threshold=0.5):")
        print(f"    Net Profit:  ${biz.net_profit:>12,.2f}")
        print(f"    ROI:          {biz.roi:>11.1f}%")

    if "optimal_threshold" in results:
        opt = results["optimal_business"]
        print(f"\n  Optimized (threshold={results['optimal_threshold']}):")
        print(f"    Precision:   {results.get('precision_at_opt', 'N/A')}")
        print(f"    Recall:      {results.get('recall_at_opt', 'N/A')}")
        print(f"    F1:          {results.get('f1_at_opt', 'N/A')}")
        print(f"    Net Profit:  ${opt.net_profit:>12,.2f}")
        print(f"    ROI:          {opt.roi:>11.1f}%")

    print(f"{'='*55}")


# ═══════════════════════════════════════════════════════════════════════════
# 3. MULTI-MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════


def compare_models(results_dict: dict) -> pd.DataFrame:
    """
    Build a side-by-side comparison table from multiple model evaluations.

    Accepts a dict mapping model names to their full_evaluate() results.
    Useful for comparing baseline vs advanced, or Kaggle vs synthetic.

    Args:
        results_dict: Dict of {name: full_evaluate_results}.

    Returns:
        DataFrame with one row per model, sortable by any metric.

    Example:
        >>> results = {
        ...     "Baseline (LogReg)": full_evaluate(lr, X_test, y_test, ...),
        ...     "LightGBM": full_evaluate(lgbm, X_test, y_test, ...),
        ...     "LightGBM (Tuned)": full_evaluate(tuned, X_test, y_test, ...),
        ... }
        >>> table = compare_models(results)
        >>> print(table.to_string())
    """
    rows = []
    for name, r in results_dict.items():
        row = {
            "Model": name,
            "AUC-ROC": r["auc_roc"],
            "AUC-PR": r["auc_pr"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1": r["f1"],
            "Accuracy": r["accuracy"],
        }

        # Business metrics (if available)
        if "net_profit_default" in r:
            row["Profit ($)"] = r["net_profit_default"]
        if "net_profit_optimized" in r:
            row["Profit Opt ($)"] = r["net_profit_optimized"]
        if "optimal_threshold" in r:
            row["Best Threshold"] = r["optimal_threshold"]

        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def print_comparison(table: pd.DataFrame, sort_by: str = "AUC-ROC") -> None:
    """
    Print a formatted comparison table, sorted by a metric.

    Args:
        table: DataFrame from compare_models().
        sort_by: Column to sort by (descending).
    """
    sorted_table = table.sort_values(sort_by, ascending=False).reset_index(drop=True)
    sorted_table.index = sorted_table.index + 1  # 1-indexed rank
    sorted_table.index.name = "Rank"

    print(f"\n{'='*70}")
    print(f"  Model Comparison (sorted by {sort_by})")
    print(f"{'='*70}")
    print(sorted_table.to_string())
    print(f"{'='*70}")


# ═══════════════════════════════════════════════════════════════════════════
# 4. BEST MODEL SELECTION
# ═══════════════════════════════════════════════════════════════════════════


def select_best_model(
    results_dict: dict,
    criterion: str = "auc_roc",
) -> tuple[str, dict]:
    """
    Select the best model from a set of evaluations.

    Picks the model with the highest value for the given criterion.
    Supports ML metrics (auc_roc, f1, recall, precision) and
    business metrics (net_profit_default, net_profit_optimized).

    Args:
        results_dict: Dict of {name: full_evaluate_results}.
        criterion: Metric to maximize.

    Returns:
        Tuple of (best_model_name, best_model_results).

    Example:
        >>> best_name, best_results = select_best_model(results, "net_profit_optimized")
        >>> print(f"Winner: {best_name} with ${best_results['net_profit_optimized']:,.2f}")
    """
    best_name = None
    best_value = float("-inf")
    best_results = None

    for name, r in results_dict.items():
        value = r.get(criterion, float("-inf"))
        if value > best_value:
            best_value = value
            best_name = name
            best_results = r

    logger.info(f"  Best model ({criterion}): {best_name} ({best_value})")
    return best_name, best_results


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Full evaluation pipeline:
        python -m src.models.evaluate
    """
    from src.data.generator import generate_all
    from src.features.pipeline import build_pipeline, extract_features_and_target
    from src.models.baseline import train_churn_baseline, train_fraud_baseline
    from src.models.train import train_churn_model, train_fraud_model

    print("=" * 55)
    print("  URRIS v3.5 — Full Model Evaluation")
    print("=" * 55)

    # ── Generate data + features ───────────────────────────────────────
    datasets = generate_all(n_customers=5_000, n_transactions=50_000, seed=42)

    churn_pipe = build_pipeline("churn")
    churn_processed = churn_pipe.fit_transform(datasets["customers"])
    X_churn, y_churn = extract_features_and_target(churn_processed, "churn")

    fraud_pipe = build_pipeline("fraud", scaler="robust")
    fraud_processed = fraud_pipe.fit_transform(datasets["transactions"])
    X_fraud, y_fraud = extract_features_and_target(fraud_processed, "fraud")

    # ── Train models ───────────────────────────────────────────────────
    bl_churn, _, bl_churn_splits = train_churn_baseline(X_churn, y_churn)
    adv_churn, _, adv_churn_splits = train_churn_model(X_churn, y_churn)

    bl_fraud, _, bl_fraud_splits = train_fraud_baseline(X_fraud, y_fraud)
    adv_fraud, _, adv_fraud_splits = train_fraud_model(X_fraud, y_fraud)

    # ── Full evaluation ────────────────────────────────────────────────
    churn_results = {}
    churn_results["Baseline (LogReg)"] = full_evaluate(
        bl_churn, bl_churn_splits["X_test"], bl_churn_splits["y_test"],
        "Baseline (LogReg)", "churn",
    )
    churn_results["LightGBM"] = full_evaluate(
        adv_churn, adv_churn_splits["X_test"], adv_churn_splits["y_test"],
        "LightGBM", "churn",
    )

    fraud_results = {}
    fraud_results["Baseline (DTree)"] = full_evaluate(
        bl_fraud, bl_fraud_splits["X_test"], bl_fraud_splits["y_test"],
        "Baseline (DTree)", "fraud",
    )
    fraud_results["XGBoost"] = full_evaluate(
        adv_fraud, adv_fraud_splits["X_test"], adv_fraud_splits["y_test"],
        "XGBoost", "fraud",
    )

    # ── Print reports ──────────────────────────────────────────────────
    for r in churn_results.values():
        print_evaluation(r)
    for r in fraud_results.values():
        print_evaluation(r)

    # ── Comparison tables ──────────────────────────────────────────────
    print("\n  CHURN MODELS:")
    churn_table = compare_models(churn_results)
    print_comparison(churn_table, sort_by="AUC-ROC")

    print("\n  FRAUD MODELS:")
    fraud_table = compare_models(fraud_results)
    print_comparison(fraud_table, sort_by="AUC-ROC")

    # ── Best model selection ───────────────────────────────────────────
    best_churn, _ = select_best_model(churn_results, "net_profit_optimized")
    best_fraud, _ = select_best_model(fraud_results, "net_profit_optimized")

    print(f"\n  WINNERS:")
    print(f"    Churn: {best_churn}")
    print(f"    Fraud: {best_fraud}")

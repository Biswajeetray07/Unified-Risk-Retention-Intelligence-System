# ============================================================================
# URRIS v3.5 — Baseline Models
# ============================================================================
# Simple, interpretable baseline models that establish performance benchmarks.
# Every advanced model (LightGBM, XGBoost) must beat these to justify its
# added complexity.
#
# Baselines:
#   Churn → LogisticRegression (class_weight='balanced')
#   Fraud → DecisionTreeClassifier (class_weight='balanced')
#
# Design:
#   - Fast execution (< 5 seconds each)
#   - Stratified train/test split preserving class distribution
#   - Comprehensive evaluation: AUC-ROC, Precision, Recall, F1, Confusion Matrix
#   - Returns (model, metrics_dict, split_data) for downstream use
# ============================================================================

import sys
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# ── Force UTF-8 output on Windows ─────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# 1. EVALUATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "model",
) -> dict:
    """
    Evaluate a trained classifier and return a complete metrics dictionary.

    Computes standard binary classification metrics plus a formatted
    confusion matrix. All thresholds default to 0.5 (standard baseline).

    Args:
        model: Fitted sklearn classifier with predict() and predict_proba().
        X_test: Test feature matrix.
        y_test: True labels.
        model_name: Display name for logging.

    Returns:
        Dict with keys: accuracy, precision, recall, f1, auc_roc,
        confusion_matrix, classification_report.
    """
    y_pred = model.predict(X_test)

    # AUC requires probability scores — handle models without predict_proba
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
    else:
        y_prob = None
        auc = 0.0
        logger.warning(f"   {model_name}: predict_proba not available, AUC set to 0.")

    metrics = {
        "model_name": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "auc_roc": round(auc, 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Negative", "Positive"], zero_division=0,
        ),
    }

    return metrics


def print_metrics(metrics: dict) -> None:
    """
    Print a formatted evaluation report to stdout.

    Args:
        metrics: Dict from evaluate_model().
    """
    name = metrics["model_name"]
    cm = metrics["confusion_matrix"]

    print(f"\n{'='*55}")
    print(f"  {name} — Evaluation Report")
    print(f"{'='*55}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-score:  {metrics['f1']:.4f}")
    print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                 Predicted")
    print(f"                 Neg    Pos")
    print(f"  Actual Neg  [{cm[0][0]:>5d}  {cm[0][1]:>5d}]")
    print(f"  Actual Pos  [{cm[1][0]:>5d}  {cm[1][1]:>5d}]")
    print(f"\n{metrics['classification_report']}")
    print(f"{'='*55}")


# ═══════════════════════════════════════════════════════════════════════════
# 2. CHURN BASELINE — Logistic Regression
# ═══════════════════════════════════════════════════════════════════════════


def train_churn_baseline(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Train a Logistic Regression baseline for churn prediction.

    Why Logistic Regression:
        - Interpretable coefficients (which features drive churn)
        - Fast to train (< 1 second on 10K rows)
        - Strong baseline for tabular binary classification
        - class_weight='balanced' handles the ~15% churn imbalance

    Args:
        X: Feature DataFrame (no IDs or target).
        y: Binary target Series (0/1).
        test_size: Proportion of data for test set.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (trained_model, metrics_dict, split_dict).
        split_dict contains X_train, X_test, y_train, y_test for reuse.

    Example:
        >>> model, metrics, splits = train_churn_baseline(X, y)
        >>> print_metrics(metrics)
    """
    logger.info("=" * 55)
    logger.info("  BASELINE: Churn — Logistic Regression")
    logger.info("=" * 55)
    logger.info(f"  X: {X.shape}, y: {y.shape} (churn rate: {y.mean():.2%})")

    # ── Stratified split (preserves churn ratio in both sets) ──────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info(
        f"  Split: train={len(X_train):,} (churn={y_train.mean():.2%}), "
        f"test={len(X_test):,} (churn={y_test.mean():.2%})"
    )

    # ── Train ──────────────────────────────────────────────────────────
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    logger.info("  Model fitted.")

    # ── Evaluate ───────────────────────────────────────────────────────
    metrics = evaluate_model(model, X_test, y_test, "Churn Baseline (LogisticRegression)")
    print_metrics(metrics)

    # ── Feature coefficients (top 10 most influential) ─────────────────
    if hasattr(X_train, "columns"):
        coef_df = pd.DataFrame({
            "feature": X_train.columns,
            "coefficient": model.coef_[0],
            "abs_coefficient": np.abs(model.coef_[0]),
        }).sort_values("abs_coefficient", ascending=False)
        logger.info("  Top 10 influential features (by |coefficient|):")
        for _, row in coef_df.head(10).iterrows():
            direction = "+" if row["coefficient"] > 0 else "-"
            logger.info(f"    {direction} {row['feature']:30s} {row['coefficient']:+.4f}")

    splits = {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
    }

    return model, metrics, splits


# ═══════════════════════════════════════════════════════════════════════════
# 3. FRAUD BASELINE — Decision Tree
# ═══════════════════════════════════════════════════════════════════════════


def train_fraud_baseline(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Train a Decision Tree baseline for fraud detection.

    Why Decision Tree:
        - Captures non-linear patterns (fraud is rarely linear)
        - Interpretable rules (if amount > X and velocity > Y → fraud)
        - No feature scaling required (tree-based)
        - class_weight='balanced' handles severe imbalance (~0.5% fraud)

    max_depth=6 prevents overfitting while allowing meaningful splits.

    Args:
        X: Feature DataFrame (no IDs or target).
        y: Binary target Series (0/1).
        test_size: Proportion of data for test set.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (trained_model, metrics_dict, split_dict).

    Example:
        >>> model, metrics, splits = train_fraud_baseline(X, y)
        >>> print_metrics(metrics)
    """
    logger.info("=" * 55)
    logger.info("  BASELINE: Fraud — Decision Tree")
    logger.info("=" * 55)
    logger.info(f"  X: {X.shape}, y: {y.shape} (fraud rate: {y.mean():.4%})")

    # ── Stratified split ───────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info(
        f"  Split: train={len(X_train):,} (fraud={y_train.mean():.4%}), "
        f"test={len(X_test):,} (fraud={y_test.mean():.4%})"
    )

    # ── Train ──────────────────────────────────────────────────────────
    model = DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=6,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    logger.info("  Model fitted.")

    # ── Evaluate ───────────────────────────────────────────────────────
    metrics = evaluate_model(model, X_test, y_test, "Fraud Baseline (DecisionTree)")
    print_metrics(metrics)

    # ── Feature importance (top 10) ────────────────────────────────────
    if hasattr(X_train, "columns"):
        imp_df = pd.DataFrame({
            "feature": X_train.columns,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False)
        logger.info("  Top 10 features (by Gini importance):")
        for _, row in imp_df.head(10).iterrows():
            bar = "#" * int(row["importance"] * 50)
            logger.info(f"    {row['feature']:30s} {row['importance']:.4f} {bar}")

    splits = {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
    }

    return model, metrics, splits


# ═══════════════════════════════════════════════════════════════════════════
# 4. METRICS COMPARISON TABLE
# ═══════════════════════════════════════════════════════════════════════════


def compare_models(*metrics_list: dict) -> pd.DataFrame:
    """
    Create a comparison table from multiple model evaluations.

    Args:
        *metrics_list: Variable number of metrics dicts from evaluate_model().

    Returns:
        DataFrame with one row per model, columns for each metric.

    Example:
        >>> table = compare_models(churn_metrics, fraud_metrics)
        >>> print(table.to_string())
    """
    rows = []
    for m in metrics_list:
        rows.append({
            "Model": m["model_name"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1": m["f1"],
            "AUC-ROC": m["auc_roc"],
        })
    df = pd.DataFrame(rows)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run baseline models on processed feature data:
        python -m src.models.baseline
    """
    from pathlib import Path

    from src.data.generator import generate_all
    from src.features.pipeline import build_pipeline, extract_features_and_target

    print("=" * 55)
    print("  URRIS v3.5 — Baseline Model Training")
    print("=" * 55)

    # ── Generate data + build features ─────────────────────────────────
    datasets = generate_all(n_customers=5_000, n_transactions=50_000, seed=42)

    # Churn pipeline
    churn_pipe = build_pipeline("churn")
    churn_processed = churn_pipe.fit_transform(datasets["customers"])
    X_churn, y_churn = extract_features_and_target(churn_processed, "churn")

    # Fraud pipeline
    fraud_pipe = build_pipeline("fraud", scaler="robust")
    fraud_processed = fraud_pipe.fit_transform(datasets["transactions"])
    X_fraud, y_fraud = extract_features_and_target(fraud_processed, "fraud")

    # ── Train baselines ────────────────────────────────────────────────
    churn_model, churn_metrics, churn_splits = train_churn_baseline(X_churn, y_churn)
    fraud_model, fraud_metrics, fraud_splits = train_fraud_baseline(X_fraud, y_fraud)

    # ── Comparison table ───────────────────────────────────────────────
    table = compare_models(churn_metrics, fraud_metrics)
    print(f"\n{'='*55}")
    print("  Baseline Comparison")
    print(f"{'='*55}")
    print(table.to_string(index=False))
    print(f"\n{'='*55}")

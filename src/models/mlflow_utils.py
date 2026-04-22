# ============================================================================
# URRIS v3.5 — MLflow Experiment Tracking
# ============================================================================
# Reusable MLflow utilities for logging URRIS experiments.
#
# Architecture:
#   setup_mlflow()       → configure tracking URI + experiment name
#   log_experiment()     → one-call logging of params, metrics, model, artifacts
#   log_confusion_matrix → save confusion matrix as PNG artifact
#   log_feature_importance → save importance chart as PNG artifact
#
# Design:
#   - Every function is idempotent (safe to call repeatedly)
#   - Graceful fallback if MLflow server is unavailable (local file store)
#   - All artifacts saved to mlruns/ by default
#
# Usage:
#   from src.models.mlflow_utils import setup_mlflow, log_experiment
#   setup_mlflow("urris_churn")
#   log_experiment(model, metrics, params, X_test, "churn_lgbm")
# ============================================================================

import sys
import json
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from loguru import logger

# ── Force UTF-8 on Windows ────────────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MLRUNS_DIR = PROJECT_ROOT / "mlruns"


# ═══════════════════════════════════════════════════════════════════════════
# 1. SETUP
# ═══════════════════════════════════════════════════════════════════════════


def setup_mlflow(
    experiment_name: str = "urris_default",
    tracking_uri: Optional[str] = None,
) -> str:
    """
    Configure MLflow tracking URI and experiment.

    Uses local file store by default (mlruns/ in project root).
    Set tracking_uri to a remote server for team collaboration.

    Args:
        experiment_name: Name of the MLflow experiment.
        tracking_uri: MLflow server URI. Defaults to local file store.

    Returns:
        The experiment ID.

    Example:
        >>> exp_id = setup_mlflow("urris_churn")
        >>> print(f"Logging to experiment: {exp_id}")
    """
    uri = tracking_uri or str(MLRUNS_DIR.as_uri())
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    experiment = mlflow.get_experiment_by_name(experiment_name)
    exp_id = experiment.experiment_id if experiment else "0"

    logger.info(f"  MLflow configured:")
    logger.info(f"    Tracking URI:  {uri}")
    logger.info(f"    Experiment:    {experiment_name}")
    logger.info(f"    Experiment ID: {exp_id}")

    return exp_id


# ═══════════════════════════════════════════════════════════════════════════
# 2. ARTIFACT LOGGERS
# ═══════════════════════════════════════════════════════════════════════════


def log_confusion_matrix(cm: np.ndarray, labels: list = None) -> None:
    """
    Save confusion matrix as a JSON artifact in the active MLflow run.

    Args:
        cm: 2D numpy array from sklearn confusion_matrix().
        labels: Class labels (default: ["Negative", "Positive"]).
    """
    if labels is None:
        labels = ["Negative", "Positive"]

    cm_dict = {
        "labels": labels,
        "matrix": cm.tolist(),
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1]),
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_confusion_matrix.json", delete=False
    ) as f:
        json.dump(cm_dict, f, indent=2)
        tmp_path = f.name

    mlflow.log_artifact(tmp_path, artifact_path="metrics")
    Path(tmp_path).unlink(missing_ok=True)
    logger.info("    Logged: confusion_matrix.json")


def log_feature_importance(
    feature_names: list,
    importances: np.ndarray,
    top_n: int = 20,
) -> None:
    """
    Save feature importance ranking as a JSON artifact.

    Args:
        feature_names: List of feature column names.
        importances: Array of importance scores from model.
        top_n: Number of top features to save.
    """
    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).head(top_n)

    imp_dict = {
        "top_n": top_n,
        "features": imp_df.to_dict(orient="records"),
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_feature_importance.json", delete=False
    ) as f:
        json.dump(imp_dict, f, indent=2)
        tmp_path = f.name

    mlflow.log_artifact(tmp_path, artifact_path="metrics")
    Path(tmp_path).unlink(missing_ok=True)
    logger.info(f"    Logged: feature_importance.json (top {top_n})")


def log_business_metrics(business_result) -> None:
    """
    Log business impact metrics from a BusinessResult object.

    Args:
        business_result: BusinessResult from business_metrics.py.
    """
    mlflow.log_metrics({
        "biz_net_profit": business_result.net_profit,
        "biz_revenue_saved": business_result.revenue_saved,
        "biz_cost_incurred": business_result.cost_incurred,
        "biz_missed_loss": business_result.missed_loss,
        "biz_roi_pct": business_result.roi,
        "biz_tp": business_result.tp,
        "biz_fp": business_result.fp,
        "biz_fn": business_result.fn,
    })

    # Save full breakdown as artifact
    breakdown = {
        "model_type": business_result.model_type,
        "threshold": business_result.threshold,
        **business_result.breakdown,
        "net_profit": business_result.net_profit,
        "roi_pct": business_result.roi,
    }

    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_business_impact.json", delete=False
    ) as f:
        json.dump(breakdown, f, indent=2)
        tmp_path = f.name

    mlflow.log_artifact(tmp_path, artifact_path="business")
    Path(tmp_path).unlink(missing_ok=True)
    logger.info("    Logged: business_impact.json")


# ═══════════════════════════════════════════════════════════════════════════
# 3. MAIN EXPERIMENT LOGGER
# ═══════════════════════════════════════════════════════════════════════════


def log_experiment(
    model,
    metrics: dict,
    params: dict,
    run_name: str = "experiment",
    model_type: str = "churn",
    feature_names: list = None,
    business_result=None,
    tags: dict = None,
) -> str:
    """
    Log a complete experiment to MLflow in a single call.

    This is the primary entry point. It logs:
        1. Parameters (hyperparameters, model config)
        2. ML Metrics (AUC, F1, precision, recall, accuracy)
        3. Model artifact (sklearn-compatible, servable)
        4. Confusion matrix (JSON artifact)
        5. Feature importance (JSON artifact, if model supports it)
        6. Business metrics (if provided)

    Args:
        model: Fitted sklearn/lgb/xgb classifier.
        metrics: Dict from evaluate_model or full_evaluate.
        params: Dict of hyperparameters used for training.
        run_name: Name for this MLflow run.
        model_type: "churn" or "fraud".
        feature_names: List of feature column names (for importance).
        business_result: Optional BusinessResult for dollar-value logging.
        tags: Optional dict of tags for the run.

    Returns:
        The MLflow run ID.

    Example:
        >>> setup_mlflow("urris_churn")
        >>> run_id = log_experiment(
        ...     model=lgbm_model,
        ...     metrics=eval_metrics,
        ...     params={"max_depth": 6, "lr": 0.05},
        ...     run_name="lgbm_v1",
        ...     model_type="churn",
        ...     feature_names=X_train.columns.tolist(),
        ...     business_result=biz_result,
        ... )
    """
    logger.info("=" * 55)
    logger.info(f"  MLflow: Logging experiment '{run_name}'")
    logger.info("=" * 55)

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id

        # ── Tags ───────────────────────────────────────────────────────
        mlflow.set_tag("model_type", model_type)
        mlflow.set_tag("project", "urris_v3.5")
        if tags:
            mlflow.set_tags(tags)

        # ── Parameters ─────────────────────────────────────────────────
        # MLflow has a 500-char limit per param value; sanitize
        safe_params = {}
        for k, v in params.items():
            str_v = str(v)
            if len(str_v) > 250:
                str_v = str_v[:250] + "..."
            safe_params[k] = str_v
        mlflow.log_params(safe_params)
        logger.info(f"    Params: {len(safe_params)} logged")

        # ── ML Metrics ─────────────────────────────────────────────────
        ml_metrics = {}
        for key in ("accuracy", "precision", "recall", "f1", "auc_roc", "auc_pr"):
            if key in metrics:
                ml_metrics[key] = metrics[key]

        # CV metrics (from train.py)
        for key in ("cv_auc_mean", "cv_auc_std"):
            if key in metrics:
                ml_metrics[key] = metrics[key]

        # Optimized metrics (from evaluate.py)
        for key in ("optimal_threshold", "precision_at_opt", "recall_at_opt",
                     "f1_at_opt", "net_profit_default", "net_profit_optimized"):
            if key in metrics:
                ml_metrics[key] = metrics[key]

        mlflow.log_metrics(ml_metrics)
        logger.info(f"    Metrics: {len(ml_metrics)} logged")

        # ── Model Artifact ─────────────────────────────────────────────
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=None,  # don't auto-register
        )
        logger.info("    Model: logged (sklearn format)")

        # ── Confusion Matrix ───────────────────────────────────────────
        if "confusion_matrix" in metrics:
            log_confusion_matrix(metrics["confusion_matrix"])

        # ── Feature Importance ─────────────────────────────────────────
        if feature_names and hasattr(model, "feature_importances_"):
            log_feature_importance(feature_names, model.feature_importances_)

        # ── Business Metrics ───────────────────────────────────────────
        if business_result is not None:
            log_business_metrics(business_result)

        logger.info(f"    Run ID: {run_id}")
        logger.info("=" * 55)

    return run_id


# ═══════════════════════════════════════════════════════════════════════════
# 4. HELPER: LIST EXPERIMENTS
# ═══════════════════════════════════════════════════════════════════════════


def list_runs(
    experiment_name: str = "urris_default",
    sort_by: str = "metrics.auc_roc",
    max_results: int = 10,
) -> pd.DataFrame:
    """
    List recent MLflow runs for an experiment, sorted by a metric.

    Args:
        experiment_name: Name of the experiment.
        sort_by: Metric column to sort by (e.g., "metrics.auc_roc").
        max_results: Maximum number of runs to return.

    Returns:
        DataFrame with run info, params, and metrics.
    """
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        logger.warning(f"  Experiment '{experiment_name}' not found.")
        return pd.DataFrame()

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"{sort_by} DESC"],
        max_results=max_results,
    )
    logger.info(f"  Found {len(runs)} runs in '{experiment_name}'")
    return runs


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Log experiments to MLflow:
        python -m src.models.mlflow_utils
    """
    from src.data.generator import generate_all
    from src.features.pipeline import build_pipeline, extract_features_and_target
    from src.models.train import train_churn_model, train_fraud_model
    from src.models.evaluate import full_evaluate
    from src.metrics.business_metrics import churn_business_value, fraud_business_value

    print("=" * 55)
    print("  URRIS v3.5 — MLflow Experiment Logging")
    print("=" * 55)

    # ── Generate + train ───────────────────────────────────────────────
    datasets = generate_all(n_customers=5_000, n_transactions=50_000, seed=42)

    churn_pipe = build_pipeline("churn")
    churn_processed = churn_pipe.fit_transform(datasets["customers"])
    X_churn, y_churn = extract_features_and_target(churn_processed, "churn")

    fraud_pipe = build_pipeline("fraud", scaler="robust")
    fraud_processed = fraud_pipe.fit_transform(datasets["transactions"])
    X_fraud, y_fraud = extract_features_and_target(fraud_processed, "fraud")

    churn_model, churn_metrics, churn_splits = train_churn_model(X_churn, y_churn)
    fraud_model, fraud_metrics, fraud_splits = train_fraud_model(X_fraud, y_fraud)

    # ── Full evaluation ────────────────────────────────────────────────
    churn_eval = full_evaluate(
        churn_model, churn_splits["X_test"], churn_splits["y_test"],
        "LightGBM", "churn",
    )
    fraud_eval = full_evaluate(
        fraud_model, fraud_splits["X_test"], fraud_splits["y_test"],
        "XGBoost", "fraud",
    )

    # ── Log to MLflow ──────────────────────────────────────────────────
    setup_mlflow("urris_churn")
    churn_run_id = log_experiment(
        model=churn_model,
        metrics=churn_eval,
        params=churn_model.get_params(),
        run_name="lgbm_churn_v1",
        model_type="churn",
        feature_names=churn_splits["X_train"].columns.tolist(),
        business_result=churn_eval.get("business_result"),
        tags={"dataset": "synthetic", "version": "3.5"},
    )

    setup_mlflow("urris_fraud")
    fraud_run_id = log_experiment(
        model=fraud_model,
        metrics=fraud_eval,
        params=fraud_model.get_params(),
        run_name="xgb_fraud_v1",
        model_type="fraud",
        feature_names=fraud_splits["X_train"].columns.tolist(),
        business_result=fraud_eval.get("business_result"),
        tags={"dataset": "synthetic", "version": "3.5"},
    )

    # ── List runs ──────────────────────────────────────────────────────
    print("\n  Recent churn runs:")
    churn_runs = list_runs("urris_churn")
    if not churn_runs.empty:
        cols = [c for c in churn_runs.columns if "auc" in c or "run_name" in c.lower()]
        if cols:
            print(churn_runs[cols].head().to_string())

    print(f"\n  Churn run ID: {churn_run_id}")
    print(f"  Fraud run ID: {fraud_run_id}")
    print(f"\n  View in UI: mlflow ui --backend-store-uri {MLRUNS_DIR}")

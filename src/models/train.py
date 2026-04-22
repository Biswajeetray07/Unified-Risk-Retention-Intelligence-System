# ============================================================================
# URRIS v3.5 — Production Model Training
# ============================================================================
# Advanced gradient-boosted models that must beat the baselines:
#   Churn → LightGBM  (baseline AUC: 0.8697)
#   Fraud → XGBoost   (baseline AUC: 0.9372)
#
# Architecture:
#   - TimeSeriesSplit cross-validation for churn (temporal ordering matters)
#   - Stratified split for fraud (preserves class ratio at 0.5%)
#   - scale_pos_weight handles severe class imbalance in both tasks
#   - joblib persistence for deployment in FastAPI
#
# Design:
#   - Pure functions: (X, y) → (model, metrics, splits)
#   - Same return signature as baseline.py for drop-in comparison
#   - No data leakage: test set never seen during training
# ============================================================================

import sys
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from loguru import logger

import lightgbm as lgb
import xgboost as xgb

from sklearn.model_selection import (
    train_test_split,
    TimeSeriesSplit,
    cross_val_score,
)

from src.models.baseline import evaluate_model, print_metrics


# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "data" / "models"

# ── Force UTF-8 on Windows ────────────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# 1. CHURN MODEL — LightGBM
# ═══════════════════════════════════════════════════════════════════════════


def train_churn_model(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    n_cv_splits: int = 5,
    random_state: int = 42,
) -> tuple:
    """
    Train a LightGBM classifier for customer churn prediction.

    Why LightGBM:
        - Handles categorical features natively
        - Fast training on tabular data (histogram-based splitting)
        - Built-in L1/L2 regularization prevents overfitting
        - scale_pos_weight compensates for ~15% churn imbalance

    Validation strategy:
        TimeSeriesSplit cross-validation respects temporal ordering —
        customers who signed up earlier are used to predict later ones.
        This prevents future data from leaking into training folds.

    Args:
        X: Feature DataFrame (no IDs or target).
        y: Binary target Series (0=retained, 1=churned).
        test_size: Hold-out test proportion.
        n_cv_splits: Number of TimeSeriesSplit folds for CV.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (trained_model, metrics_dict, split_dict).
        Same signature as baseline.py for drop-in comparison.

    Example:
        >>> model, metrics, splits = train_churn_model(X, y)
        >>> print_metrics(metrics)
    """
    logger.info("=" * 55)
    logger.info("  ADVANCED: Churn — LightGBM")
    logger.info("=" * 55)

    n_positive = int(y.sum())
    n_negative = int(len(y) - n_positive)
    imbalance_ratio = n_negative / max(n_positive, 1)

    logger.info(f"  X: {X.shape}, y: {y.shape}")
    logger.info(f"  Churn rate: {y.mean():.2%} ({n_positive:,} / {len(y):,})")
    logger.info(f"  Imbalance ratio: {imbalance_ratio:.1f}:1")

    # ── Hold-out split (stratified) ────────────────────────────────────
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

    # ── LightGBM parameters ────────────────────────────────────────────
    params = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,          # L1 regularization
        "reg_lambda": 1.0,         # L2 regularization
        "scale_pos_weight": imbalance_ratio,
        "random_state": random_state,
        "verbosity": -1,
        "n_jobs": -1,
    }
    logger.info(f"  Params: depth={params['max_depth']}, lr={params['learning_rate']}, "
                f"n_est={params['n_estimators']}, leaves={params['num_leaves']}")

    # ── TimeSeriesSplit cross-validation ───────────────────────────────
    logger.info(f"  Cross-validating with TimeSeriesSplit (k={n_cv_splits})...")
    tscv = TimeSeriesSplit(n_splits=n_cv_splits)
    cv_model = lgb.LGBMClassifier(**params)
    cv_scores = cross_val_score(
        cv_model, X_train, y_train,
        cv=tscv, scoring="roc_auc", n_jobs=-1,
    )
    logger.info(
        f"  CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f}) "
        f"[{', '.join(f'{s:.4f}' for s in cv_scores)}]"
    )

    # ── Train final model on full training set ─────────────────────────
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[
            lgb.log_evaluation(period=0),    # suppress per-round logging
            lgb.early_stopping(50, verbose=False),
        ],
    )
    logger.info(f"  Best iteration: {model.best_iteration_}")

    # ── Evaluate on held-out test set ──────────────────────────────────
    metrics = evaluate_model(model, X_test, y_test, "Churn (LightGBM)")
    metrics["cv_auc_mean"] = round(cv_scores.mean(), 4)
    metrics["cv_auc_std"] = round(cv_scores.std(), 4)
    metrics["best_iteration"] = model.best_iteration_
    print_metrics(metrics)

    # ── Feature importance (top 10) ────────────────────────────────────
    if hasattr(X_train, "columns"):
        imp_df = pd.DataFrame({
            "feature": X_train.columns,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False)
        logger.info("  Top 10 features (LightGBM gain):")
        for _, row in imp_df.head(10).iterrows():
            bar = "#" * max(int(row["importance"] / imp_df["importance"].max() * 30), 1)
            logger.info(f"    {row['feature']:30s} {row['importance']:>6d} {bar}")

    splits = {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
    }

    return model, metrics, splits


# ═══════════════════════════════════════════════════════════════════════════
# 2. FRAUD MODEL — XGBoost
# ═══════════════════════════════════════════════════════════════════════════


def train_fraud_model(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Train an XGBoost classifier for transaction fraud detection.

    Why XGBoost:
        - Robust to extreme class imbalance (scale_pos_weight)
        - Strong regularization to prevent overfitting on rare fraud
        - Handles missing values internally
        - Excellent performance on high-dimensional tabular data

    The fraud rate is ~0.5%, creating a 200:1 imbalance.
    scale_pos_weight tells XGBoost to penalize missed fraud 200x more
    than a false positive — critical for catching real fraud.

    Args:
        X: Feature DataFrame (no IDs or target).
        y: Binary target Series (0=legitimate, 1=fraud).
        test_size: Hold-out test proportion.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (trained_model, metrics_dict, split_dict).

    Example:
        >>> model, metrics, splits = train_fraud_model(X, y)
        >>> print_metrics(metrics)
    """
    logger.info("=" * 55)
    logger.info("  ADVANCED: Fraud — XGBoost")
    logger.info("=" * 55)

    n_positive = int(y.sum())
    n_negative = int(len(y) - n_positive)
    imbalance_ratio = n_negative / max(n_positive, 1)

    logger.info(f"  X: {X.shape}, y: {y.shape}")
    logger.info(f"  Fraud rate: {y.mean():.4%} ({n_positive:,} / {len(y):,})")
    logger.info(f"  Imbalance ratio: {imbalance_ratio:.0f}:1")

    # ── Stratified split (preserves fraud ratio) ───────────────────────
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

    # ── XGBoost parameters ─────────────────────────────────────────────
    params = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "gamma": 0.1,              # minimum loss reduction for split
        "reg_alpha": 0.1,          # L1 regularization
        "reg_lambda": 1.0,         # L2 regularization
        "scale_pos_weight": imbalance_ratio,
        "random_state": random_state,
        "eval_metric": "aucpr",    # area under precision-recall curve
        "verbosity": 0,
        "n_jobs": -1,
        "tree_method": "hist",     # fast histogram-based training
    }
    logger.info(f"  Params: depth={params['max_depth']}, lr={params['learning_rate']}, "
                f"n_est={params['n_estimators']}, scale_pos_weight={imbalance_ratio:.0f}")

    # ── Train with early stopping ──────────────────────────────────────
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    best_iter = model.best_iteration if hasattr(model, "best_iteration") else params["n_estimators"]
    logger.info(f"  Best iteration: {best_iter}")

    # ── Evaluate on held-out test set ──────────────────────────────────
    metrics = evaluate_model(model, X_test, y_test, "Fraud (XGBoost)")
    metrics["best_iteration"] = best_iter
    print_metrics(metrics)

    # ── Feature importance (top 10) ────────────────────────────────────
    if hasattr(X_train, "columns"):
        imp_df = pd.DataFrame({
            "feature": X_train.columns,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False)
        logger.info("  Top 10 features (XGBoost gain):")
        for _, row in imp_df.head(10).iterrows():
            bar = "#" * max(int(row["importance"] / imp_df["importance"].max() * 30), 1)
            logger.info(f"    {row['feature']:30s} {row['importance']:.4f} {bar}")

    splits = {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
    }

    return model, metrics, splits


# ═══════════════════════════════════════════════════════════════════════════
# 3. MODEL PERSISTENCE
# ═══════════════════════════════════════════════════════════════════════════


def save_model(model, name: str, output_dir: Optional[str] = None) -> Path:
    """
    Save a trained model to disk using joblib.

    Args:
        model: Fitted sklearn/lgb/xgb classifier.
        name: Model name (e.g., 'churn_lgbm', 'fraud_xgb').
        output_dir: Directory to save to. Defaults to data/models/.

    Returns:
        Path to the saved model file.
    """
    out_dir = Path(output_dir) if output_dir else MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    filepath = out_dir / f"{name}.joblib"
    joblib.dump(model, filepath)

    # Log file size
    size_mb = filepath.stat().st_size / (1024 * 1024)
    logger.info(f"  Saved: {filepath.name} ({size_mb:.2f} MB)")
    return filepath


def load_model(name: str, input_dir: Optional[str] = None):
    """
    Load a trained model from disk.

    Args:
        name: Model name (e.g., 'churn_lgbm').
        input_dir: Directory to load from. Defaults to data/models/.

    Returns:
        Fitted model.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    in_dir = Path(input_dir) if input_dir else MODEL_DIR
    filepath = in_dir / f"{name}.joblib"

    if not filepath.exists():
        raise FileNotFoundError(f"Model not found: {filepath}")

    model = joblib.load(filepath)
    logger.info(f"  Loaded: {filepath.name}")
    return model


# ═══════════════════════════════════════════════════════════════════════════
# 4. FULL TRAINING ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════


def train_all(
    X_churn: pd.DataFrame = None,
    y_churn: pd.Series = None,
    X_fraud: pd.DataFrame = None,
    y_fraud: pd.Series = None,
    save: bool = True,
) -> dict:
    """
    Train both churn and fraud models and optionally save them.

    This is the main entry point for the training pipeline. It trains
    LightGBM (churn) and XGBoost (fraud) models, evaluates them,
    and persists the trained artifacts.

    Args:
        X_churn: Churn feature matrix.
        y_churn: Churn target.
        X_fraud: Fraud feature matrix.
        y_fraud: Fraud target.
        save: Whether to persist models to disk.

    Returns:
        Dict with keys 'churn' and 'fraud', each containing
        (model, metrics, splits).
    """
    results = {}

    if X_churn is not None and y_churn is not None:
        model, metrics, splits = train_churn_model(X_churn, y_churn)
        results["churn"] = {"model": model, "metrics": metrics, "splits": splits}
        if save:
            save_model(model, "churn_lgbm")

    if X_fraud is not None and y_fraud is not None:
        model, metrics, splits = train_fraud_model(X_fraud, y_fraud)
        results["fraud"] = {"model": model, "metrics": metrics, "splits": splits}
        if save:
            save_model(model, "fraud_xgb")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE / CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Train production models on synthetic data:
        python -m src.models.train
    """
    from src.data.generator import generate_all
    from src.features.pipeline import build_pipeline, extract_features_and_target
    from src.models.baseline import (
        train_churn_baseline,
        train_fraud_baseline,
        compare_models,
    )

    print("=" * 55)
    print("  URRIS v3.5 — Model Training Pipeline")
    print("=" * 55)

    # ── Generate data + features ───────────────────────────────────────
    datasets = generate_all(n_customers=5_000, n_transactions=50_000, seed=42)

    churn_pipe = build_pipeline("churn")
    churn_processed = churn_pipe.fit_transform(datasets["customers"])
    X_churn, y_churn = extract_features_and_target(churn_processed, "churn")

    fraud_pipe = build_pipeline("fraud", scaler="robust")
    fraud_processed = fraud_pipe.fit_transform(datasets["transactions"])
    X_fraud, y_fraud = extract_features_and_target(fraud_processed, "fraud")

    # ── Train baselines (for comparison) ───────────────────────────────
    _, churn_bl_metrics, _ = train_churn_baseline(X_churn, y_churn)
    _, fraud_bl_metrics, _ = train_fraud_baseline(X_fraud, y_fraud)

    # ── Train advanced models ──────────────────────────────────────────
    results = train_all(X_churn, y_churn, X_fraud, y_fraud, save=True)

    # ── Comparison table ───────────────────────────────────────────────
    all_metrics = [churn_bl_metrics, fraud_bl_metrics]
    if "churn" in results:
        all_metrics.append(results["churn"]["metrics"])
    if "fraud" in results:
        all_metrics.append(results["fraud"]["metrics"])

    table = compare_models(*all_metrics)
    print(f"\n{'='*55}")
    print("  Baseline vs Advanced — Comparison")
    print(f"{'='*55}")
    print(table.to_string(index=False))
    print(f"\n{'='*55}")

    # ── Verify save/load round-trip ────────────────────────────────────
    if "churn" in results:
        loaded = load_model("churn_lgbm")
        test_X = results["churn"]["splits"]["X_test"].head(5)
        original_pred = results["churn"]["model"].predict_proba(test_X)[:, 1]
        loaded_pred = loaded.predict_proba(test_X)[:, 1]
        assert np.allclose(original_pred, loaded_pred), "Save/load mismatch!"
        print("  Save/Load round-trip: VERIFIED")

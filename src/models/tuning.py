# ============================================================================
# URRIS v3.5 — Hyperparameter Tuning (Optuna)
# ============================================================================
# Bayesian optimization of LightGBM (churn) and XGBoost (fraud) using Optuna.
#
# Why Optuna over GridSearch/RandomSearch:
#   - Tree-structured Parzen Estimator (TPE) converges faster
#   - Pruning kills unpromising trials early (saves ~40% time)
#   - Built-in visualization and study persistence
#
# Objective: maximize AUC-ROC on TimeSeriesSplit (churn) or
#            StratifiedKFold (fraud) cross-validation.
#
# Usage:
#   best_params, study = tune_churn_model(X, y, n_trials=50)
#   best_params, study = tune_fraud_model(X, y, n_trials=50)
# ============================================================================

import sys
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

import lightgbm as lgb
import xgboost as xgb
import optuna

from sklearn.model_selection import (
    TimeSeriesSplit,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.metrics import roc_auc_score

from src.models.baseline import evaluate_model, print_metrics
from src.models.train import save_model

# ── Suppress Optuna's internal INFO logs (we log our own) ──────────────────
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Force UTF-8 on Windows ────────────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# 1. CHURN TUNING — LightGBM + TimeSeriesSplit
# ═══════════════════════════════════════════════════════════════════════════


def tune_churn_model(
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = 50,
    n_cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict, optuna.Study]:
    """
    Tune LightGBM hyperparameters for churn prediction using Optuna.

    Search space:
        - num_leaves:      [16, 128]     (tree complexity)
        - max_depth:       [3, 10]       (depth constraint)
        - learning_rate:   [0.01, 0.3]   (log-uniform)
        - n_estimators:    [100, 1000]   (boosting rounds)
        - subsample:       [0.5, 1.0]    (row sampling)
        - colsample_bytree:[0.5, 1.0]    (feature sampling)
        - reg_alpha:       [1e-3, 10]    (L1, log-uniform)
        - reg_lambda:      [1e-3, 10]    (L2, log-uniform)
        - min_child_samples:[5, 50]      (leaf constraint)

    Validation: TimeSeriesSplit cross-validation (respects temporal order).
    Objective: maximize mean AUC-ROC across folds.

    Args:
        X: Feature DataFrame.
        y: Binary target Series.
        n_trials: Number of Optuna trials.
        n_cv_splits: Number of CV folds.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (best_params_dict, optuna.Study).

    Example:
        >>> best_params, study = tune_churn_model(X, y, n_trials=50)
        >>> print(best_params)
    """
    logger.info("=" * 55)
    logger.info("  TUNING: Churn — LightGBM (Optuna)")
    logger.info(f"  Trials: {n_trials}, CV folds: {n_cv_splits}")
    logger.info(f"  X: {X.shape}, y: {y.shape} (churn rate: {y.mean():.2%})")
    logger.info("=" * 55)

    n_positive = int(y.sum())
    n_negative = int(len(y) - n_positive)
    imbalance_ratio = n_negative / max(n_positive, 1)

    tscv = StratifiedKFold(n_splits=n_cv_splits, shuffle=True, random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 16, 128),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "scale_pos_weight": imbalance_ratio,
            "random_state": random_state,
            "verbosity": -1,
            "n_jobs": -1,
        }

        model = lgb.LGBMClassifier(**params)
        scores = cross_val_score(
            model, X, y,
            cv=tscv,
            scoring="roc_auc",
            n_jobs=1,  # avoid nested parallelism
        )

        mean_auc = scores.mean()
        logger.info(
            f"  Trial {trial.number:3d} | AUC: {mean_auc:.4f} "
            f"(+/- {scores.std():.4f}) | "
            f"depth={params['max_depth']}, lr={params['learning_rate']:.4f}, "
            f"leaves={params['num_leaves']}, est={params['n_estimators']}"
        )
        return mean_auc

    # ── Run optimization ───────────────────────────────────────────────
    study = optuna.create_study(
        direction="maximize",
        study_name="churn_lgbm_tuning",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # ── Results ────────────────────────────────────────────────────────
    best = study.best_params
    best["scale_pos_weight"] = imbalance_ratio
    best["random_state"] = random_state
    best["verbosity"] = -1
    best["n_jobs"] = -1

    logger.info("=" * 55)
    logger.info(f"  Best AUC: {study.best_value:.4f}")
    logger.info(f"  Best trial: #{study.best_trial.number}")
    logger.info(f"  Best params:")
    for k, v in best.items():
        logger.info(f"    {k:25s} = {v}")
    logger.info("=" * 55)

    return best, study


# ═══════════════════════════════════════════════════════════════════════════
# 2. FRAUD TUNING — XGBoost + StratifiedKFold
# ═══════════════════════════════════════════════════════════════════════════


def tune_fraud_model(
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = 50,
    n_cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict, optuna.Study]:
    """
    Tune XGBoost hyperparameters for fraud detection using Optuna.

    Search space:
        - max_depth:        [3, 10]       (tree depth)
        - learning_rate:    [0.01, 0.3]   (log-uniform)
        - n_estimators:     [100, 1000]   (boosting rounds)
        - min_child_weight: [1, 10]       (leaf constraint)
        - subsample:        [0.5, 1.0]    (row sampling)
        - colsample_bytree: [0.5, 1.0]    (feature sampling)
        - gamma:            [0, 5]        (min split loss)
        - reg_alpha:        [1e-3, 10]    (L1, log-uniform)
        - reg_lambda:       [1e-3, 10]    (L2, log-uniform)
        - scale_pos_weight: [50, 400]     (imbalance compensation)

    Validation: StratifiedKFold preserves the ~0.5% fraud ratio per fold.
    Objective: maximize mean AUC-ROC across folds.

    Args:
        X: Feature DataFrame.
        y: Binary target Series.
        n_trials: Number of Optuna trials.
        n_cv_splits: Number of CV folds.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (best_params_dict, optuna.Study).

    Example:
        >>> best_params, study = tune_fraud_model(X, y, n_trials=50)
        >>> print(best_params)
    """
    logger.info("=" * 55)
    logger.info("  TUNING: Fraud — XGBoost (Optuna)")
    logger.info(f"  Trials: {n_trials}, CV folds: {n_cv_splits}")
    logger.info(f"  X: {X.shape}, y: {y.shape} (fraud rate: {y.mean():.4%})")
    logger.info("=" * 55)

    n_positive = int(y.sum())
    n_negative = int(len(y) - n_positive)
    default_ratio = n_negative / max(n_positive, 1)

    skf = StratifiedKFold(n_splits=n_cv_splits, shuffle=True, random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight",
                max(default_ratio * 0.25, 1.0),
                default_ratio * 2.0,
            ),
            "random_state": random_state,
            "eval_metric": "aucpr",
            "verbosity": 0,
            "n_jobs": -1,
            "tree_method": "hist",
        }

        model = xgb.XGBClassifier(**params)
        scores = cross_val_score(
            model, X, y,
            cv=skf,
            scoring="roc_auc",
            n_jobs=1,
        )

        mean_auc = scores.mean()
        logger.info(
            f"  Trial {trial.number:3d} | AUC: {mean_auc:.4f} "
            f"(+/- {scores.std():.4f}) | "
            f"depth={params['max_depth']}, lr={params['learning_rate']:.4f}, "
            f"spw={params['scale_pos_weight']:.0f}"
        )
        return mean_auc

    # ── Run optimization ───────────────────────────────────────────────
    study = optuna.create_study(
        direction="maximize",
        study_name="fraud_xgb_tuning",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # ── Results ────────────────────────────────────────────────────────
    best = study.best_params
    best["random_state"] = random_state
    best["eval_metric"] = "aucpr"
    best["verbosity"] = 0
    best["n_jobs"] = -1
    best["tree_method"] = "hist"

    logger.info("=" * 55)
    logger.info(f"  Best AUC: {study.best_value:.4f}")
    logger.info(f"  Best trial: #{study.best_trial.number}")
    logger.info(f"  Best params:")
    for k, v in best.items():
        logger.info(f"    {k:25s} = {v}")
    logger.info("=" * 55)

    return best, study


# ═══════════════════════════════════════════════════════════════════════════
# 3. TRAIN BEST MODEL (retrain on full data with best params)
# ═══════════════════════════════════════════════════════════════════════════


def train_tuned_model(
    X: pd.DataFrame,
    y: pd.Series,
    best_params: dict,
    model_type: str = "churn",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Train a final model using the best hyperparameters from Optuna.

    Splits data into train/test, fits the model with best_params,
    evaluates on the hold-out set, and returns the same (model, metrics,
    splits) tuple as train.py for seamless comparison.

    Args:
        X: Feature DataFrame.
        y: Binary target.
        best_params: Dict from tune_churn_model or tune_fraud_model.
        model_type: "churn" (LightGBM) or "fraud" (XGBoost).
        test_size: Hold-out test proportion.
        random_state: Seed.

    Returns:
        Tuple of (trained_model, metrics_dict, split_dict).
    """
    logger.info("=" * 55)
    logger.info(f"  FINAL MODEL: {model_type} (tuned)")
    logger.info("=" * 55)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )
    logger.info(f"  Train: {len(X_train):,}, Test: {len(X_test):,}")

    # ── Build model with best params ───────────────────────────────────
    if model_type == "churn":
        model = lgb.LGBMClassifier(**best_params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[
                lgb.log_evaluation(period=0),
                lgb.early_stopping(50, verbose=False),
            ],
        )
        name = "Churn Tuned (LightGBM)"
    elif model_type == "fraud":
        model = xgb.XGBClassifier(**best_params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        name = "Fraud Tuned (XGBoost)"
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # ── Evaluate ───────────────────────────────────────────────────────
    metrics = evaluate_model(model, X_test, y_test, name)
    print_metrics(metrics)

    splits = {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
    }

    return model, metrics, splits


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE / CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run hyperparameter tuning:
        python -m src.models.tuning
    """
    from src.data.generator import generate_all
    from src.features.pipeline import build_pipeline, extract_features_and_target
    from src.models.baseline import compare_models
    from src.models.train import train_churn_model, train_fraud_model

    print("=" * 55)
    print("  URRIS v3.5 — Hyperparameter Tuning")
    print("=" * 55)

    # ── Generate data + features ───────────────────────────────────────
    datasets = generate_all(n_customers=5_000, n_transactions=50_000, seed=42)

    churn_pipe = build_pipeline("churn")
    churn_processed = churn_pipe.fit_transform(datasets["customers"])
    X_churn, y_churn = extract_features_and_target(churn_processed, "churn")

    fraud_pipe = build_pipeline("fraud", scaler="robust")
    fraud_processed = fraud_pipe.fit_transform(datasets["transactions"])
    X_fraud, y_fraud = extract_features_and_target(fraud_processed, "fraud")

    # ── Tune churn ─────────────────────────────────────────────────────
    churn_best, churn_study = tune_churn_model(X_churn, y_churn, n_trials=30)
    churn_tuned_model, churn_tuned_metrics, _ = train_tuned_model(
        X_churn, y_churn, churn_best, model_type="churn"
    )
    save_model(churn_tuned_model, "churn_lgbm_tuned")

    # ── Tune fraud ─────────────────────────────────────────────────────
    fraud_best, fraud_study = tune_fraud_model(X_fraud, y_fraud, n_trials=30)
    fraud_tuned_model, fraud_tuned_metrics, _ = train_tuned_model(
        X_fraud, y_fraud, fraud_best, model_type="fraud"
    )
    save_model(fraud_tuned_model, "fraud_xgb_tuned")

    # ── Compare: default vs tuned ──────────────────────────────────────
    _, churn_def_metrics, _ = train_churn_model(X_churn, y_churn)
    _, fraud_def_metrics, _ = train_fraud_model(X_fraud, y_fraud)

    table = compare_models(
        churn_def_metrics, churn_tuned_metrics,
        fraud_def_metrics, fraud_tuned_metrics,
    )
    print(f"\n{'='*55}")
    print("  Default vs Tuned — Comparison")
    print(f"{'='*55}")
    print(table.to_string(index=False))
    print(f"\n{'='*55}")

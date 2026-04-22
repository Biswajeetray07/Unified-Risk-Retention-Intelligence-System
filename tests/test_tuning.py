# ============================================================================
# URRIS v3.5 — Tests for Optuna Hyperparameter Tuning
# ============================================================================
# Uses a small trial count (n_trials=3) for speed — validates correctness,
# not convergence. Full tuning runs are done via CLI.
# ============================================================================

import numpy as np
import pandas as pd
import pytest
import optuna

import lightgbm as lgb
import xgboost as xgb

from src.data.generator import generate_all
from src.features.pipeline import build_pipeline, extract_features_and_target
from src.models.tuning import (
    tune_churn_model,
    tune_fraud_model,
    train_tuned_model,
)


# ── Shared fixtures ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def churn_Xy():
    datasets = generate_all(n_customers=300, n_transactions=1_000, seed=42)
    pipe = build_pipeline("churn")
    processed = pipe.fit_transform(datasets["customers"])
    return extract_features_and_target(processed, "churn")


@pytest.fixture(scope="module")
def fraud_Xy():
    datasets = generate_all(n_customers=200, n_transactions=3_000, seed=42)
    pipe = build_pipeline("fraud", scaler="robust")
    processed = pipe.fit_transform(datasets["transactions"])
    return extract_features_and_target(processed, "fraud")


# ═══════════════════════════════════════════════════════════════════════════
# CHURN TUNING TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestTuneChurn:
    """Tests for tune_churn_model()."""

    def test_returns_params_and_study(self, churn_Xy):
        X, y = churn_Xy
        best_params, study = tune_churn_model(X, y, n_trials=3, n_cv_splits=2)
        assert isinstance(best_params, dict)
        assert isinstance(study, optuna.Study)

    def test_best_params_has_required_keys(self, churn_Xy):
        X, y = churn_Xy
        best_params, _ = tune_churn_model(X, y, n_trials=3, n_cv_splits=2)
        required = {"num_leaves", "max_depth", "learning_rate", "n_estimators"}
        assert required.issubset(set(best_params.keys()))

    def test_study_has_correct_trial_count(self, churn_Xy):
        X, y = churn_Xy
        _, study = tune_churn_model(X, y, n_trials=3, n_cv_splits=2)
        assert len(study.trials) == 3

    def test_best_value_is_valid_auc(self, churn_Xy):
        X, y = churn_Xy
        _, study = tune_churn_model(X, y, n_trials=3, n_cv_splits=2)
        assert 0.0 <= study.best_value <= 1.0

    def test_study_maximizes(self, churn_Xy):
        X, y = churn_Xy
        _, study = tune_churn_model(X, y, n_trials=3, n_cv_splits=2)
        assert study.direction == optuna.study.StudyDirection.MAXIMIZE


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD TUNING TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestTuneFraud:
    """Tests for tune_fraud_model()."""

    def test_returns_params_and_study(self, fraud_Xy):
        X, y = fraud_Xy
        best_params, study = tune_fraud_model(X, y, n_trials=3, n_cv_splits=2)
        assert isinstance(best_params, dict)
        assert isinstance(study, optuna.Study)

    def test_best_params_has_required_keys(self, fraud_Xy):
        X, y = fraud_Xy
        best_params, _ = tune_fraud_model(X, y, n_trials=3, n_cv_splits=2)
        required = {"max_depth", "learning_rate", "n_estimators", "scale_pos_weight"}
        assert required.issubset(set(best_params.keys()))

    def test_study_has_correct_trial_count(self, fraud_Xy):
        X, y = fraud_Xy
        _, study = tune_fraud_model(X, y, n_trials=3, n_cv_splits=2)
        assert len(study.trials) == 3

    def test_best_value_is_valid_auc(self, fraud_Xy):
        X, y = fraud_Xy
        _, study = tune_fraud_model(X, y, n_trials=3, n_cv_splits=2)
        assert 0.0 <= study.best_value <= 1.0


# ═══════════════════════════════════════════════════════════════════════════
# TRAIN TUNED MODEL TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestTrainTunedModel:
    """Tests for train_tuned_model()."""

    def test_churn_tuned_returns_correct_types(self, churn_Xy):
        X, y = churn_Xy
        best_params, _ = tune_churn_model(X, y, n_trials=3, n_cv_splits=2)
        model, metrics, splits = train_tuned_model(X, y, best_params, "churn")
        assert isinstance(model, lgb.LGBMClassifier)
        assert isinstance(metrics, dict)
        assert "X_test" in splits

    def test_fraud_tuned_returns_correct_types(self, fraud_Xy):
        X, y = fraud_Xy
        best_params, _ = tune_fraud_model(X, y, n_trials=3, n_cv_splits=2)
        model, metrics, splits = train_tuned_model(X, y, best_params, "fraud")
        assert isinstance(model, xgb.XGBClassifier)
        assert isinstance(metrics, dict)

    def test_tuned_model_produces_probabilities(self, churn_Xy):
        X, y = churn_Xy
        best_params, _ = tune_churn_model(X, y, n_trials=3, n_cv_splits=2)
        model, _, splits = train_tuned_model(X, y, best_params, "churn")
        proba = model.predict_proba(splits["X_test"])
        assert proba.shape[1] == 2
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_invalid_model_type_raises(self, churn_Xy):
        X, y = churn_Xy
        with pytest.raises(ValueError, match="Unknown model_type"):
            train_tuned_model(X, y, {}, "invalid")

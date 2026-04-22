# ============================================================================
# URRIS v3.5 — Tests for Production Model Training
# ============================================================================

import numpy as np
import pandas as pd
import pytest

import lightgbm as lgb
import xgboost as xgb

from src.data.generator import generate_all
from src.features.pipeline import build_pipeline, extract_features_and_target
from src.models.train import (
    train_churn_model,
    train_fraud_model,
    save_model,
    load_model,
    train_all,
)
from src.models.baseline import train_churn_baseline, train_fraud_baseline


# ── Shared fixtures ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def churn_Xy():
    """Generate churn features + target."""
    datasets = generate_all(n_customers=500, n_transactions=2_000, seed=42)
    pipe = build_pipeline("churn")
    processed = pipe.fit_transform(datasets["customers"])
    return extract_features_and_target(processed, "churn")


@pytest.fixture(scope="module")
def fraud_Xy():
    """Generate fraud features + target."""
    datasets = generate_all(n_customers=200, n_transactions=5_000, seed=42)
    pipe = build_pipeline("fraud", scaler="robust")
    processed = pipe.fit_transform(datasets["transactions"])
    return extract_features_and_target(processed, "fraud")


# ═══════════════════════════════════════════════════════════════════════════
# CHURN MODEL TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestChurnModel:
    """Tests for train_churn_model()."""

    def test_returns_tuple_of_three(self, churn_Xy):
        X, y = churn_Xy
        result = train_churn_model(X, y)
        assert len(result) == 3

    def test_model_is_lightgbm(self, churn_Xy):
        X, y = churn_Xy
        model, _, _ = train_churn_model(X, y)
        assert isinstance(model, lgb.LGBMClassifier)

    def test_metrics_dict_has_required_keys(self, churn_Xy):
        X, y = churn_Xy
        _, metrics, _ = train_churn_model(X, y)
        required = {"accuracy", "precision", "recall", "f1", "auc_roc",
                     "cv_auc_mean", "cv_auc_std", "best_iteration"}
        assert required.issubset(set(metrics.keys()))

    def test_splits_have_correct_keys(self, churn_Xy):
        X, y = churn_Xy
        _, _, splits = train_churn_model(X, y)
        assert "X_train" in splits
        assert "X_test" in splits
        assert "y_train" in splits
        assert "y_test" in splits

    def test_auc_above_random(self, churn_Xy):
        """LightGBM should beat random (AUC > 0.5)."""
        X, y = churn_Xy
        _, metrics, _ = train_churn_model(X, y)
        assert metrics["auc_roc"] > 0.5

    def test_beats_baseline(self, churn_Xy):
        """LightGBM AUC should be >= LogisticRegression AUC."""
        X, y = churn_Xy
        _, lgbm_metrics, _ = train_churn_model(X, y)
        _, lr_metrics, _ = train_churn_baseline(X, y)
        # Allow small tolerance (LightGBM should generally match or beat)
        assert lgbm_metrics["auc_roc"] >= lr_metrics["auc_roc"] - 0.05

    def test_reproducibility(self, churn_Xy):
        X, y = churn_Xy
        _, m1, _ = train_churn_model(X, y, random_state=42)
        _, m2, _ = train_churn_model(X, y, random_state=42)
        assert m1["auc_roc"] == m2["auc_roc"]

    def test_predict_proba_works(self, churn_Xy):
        X, y = churn_Xy
        model, _, splits = train_churn_model(X, y)
        proba = model.predict_proba(splits["X_test"])
        assert proba.shape[1] == 2
        assert (proba >= 0).all() and (proba <= 1).all()


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD MODEL TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFraudModel:
    """Tests for train_fraud_model()."""

    def test_returns_tuple_of_three(self, fraud_Xy):
        X, y = fraud_Xy
        result = train_fraud_model(X, y)
        assert len(result) == 3

    def test_model_is_xgboost(self, fraud_Xy):
        X, y = fraud_Xy
        model, _, _ = train_fraud_model(X, y)
        assert isinstance(model, xgb.XGBClassifier)

    def test_metrics_dict_has_required_keys(self, fraud_Xy):
        X, y = fraud_Xy
        _, metrics, _ = train_fraud_model(X, y)
        required = {"accuracy", "precision", "recall", "f1", "auc_roc"}
        assert required.issubset(set(metrics.keys()))

    def test_auc_above_random(self, fraud_Xy):
        X, y = fraud_Xy
        _, metrics, _ = train_fraud_model(X, y)
        assert metrics["auc_roc"] > 0.5

    def test_reproducibility(self, fraud_Xy):
        X, y = fraud_Xy
        _, m1, _ = train_fraud_model(X, y, random_state=42)
        _, m2, _ = train_fraud_model(X, y, random_state=42)
        assert m1["auc_roc"] == m2["auc_roc"]

    def test_predict_proba_works(self, fraud_Xy):
        X, y = fraud_Xy
        model, _, splits = train_fraud_model(X, y)
        proba = model.predict_proba(splits["X_test"])
        assert proba.shape[1] == 2


# ═══════════════════════════════════════════════════════════════════════════
# PERSISTENCE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestModelPersistence:
    """Tests for save_model / load_model round-trip."""

    def test_churn_save_load_roundtrip(self, churn_Xy, tmp_path):
        X, y = churn_Xy
        model, _, splits = train_churn_model(X, y)

        save_model(model, "test_churn_lgbm", output_dir=str(tmp_path))
        loaded = load_model("test_churn_lgbm", input_dir=str(tmp_path))

        test_X = splits["X_test"].head(5)
        original = model.predict_proba(test_X)[:, 1]
        reloaded = loaded.predict_proba(test_X)[:, 1]
        np.testing.assert_array_almost_equal(original, reloaded)

    def test_fraud_save_load_roundtrip(self, fraud_Xy, tmp_path):
        X, y = fraud_Xy
        model, _, splits = train_fraud_model(X, y)

        save_model(model, "test_fraud_xgb", output_dir=str(tmp_path))
        loaded = load_model("test_fraud_xgb", input_dir=str(tmp_path))

        test_X = splits["X_test"].head(5)
        original = model.predict_proba(test_X)[:, 1]
        reloaded = loaded.predict_proba(test_X)[:, 1]
        np.testing.assert_array_almost_equal(original, reloaded)

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_model("nonexistent", input_dir=str(tmp_path))


# ═══════════════════════════════════════════════════════════════════════════
# TRAIN ALL TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestTrainAll:
    """Tests for train_all()."""

    def test_returns_dict_with_both(self, churn_Xy, fraud_Xy):
        X_c, y_c = churn_Xy
        X_f, y_f = fraud_Xy
        results = train_all(X_c, y_c, X_f, y_f, save=False)
        assert "churn" in results
        assert "fraud" in results

    def test_churn_only(self, churn_Xy):
        X, y = churn_Xy
        results = train_all(X, y, save=False)
        assert "churn" in results
        assert "fraud" not in results

    def test_results_contain_model_and_metrics(self, churn_Xy):
        X, y = churn_Xy
        results = train_all(X, y, save=False)
        assert "model" in results["churn"]
        assert "metrics" in results["churn"]
        assert "splits" in results["churn"]

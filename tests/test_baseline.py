# ============================================================================
# URRIS v3.5 — Tests for Baseline Models
# ============================================================================

import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.data.generator import generate_all
from src.features.pipeline import build_pipeline, extract_features_and_target
from src.models.baseline import (
    evaluate_model,
    print_metrics,
    train_churn_baseline,
    train_fraud_baseline,
    compare_models,
)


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
# EVALUATE MODEL TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestEvaluateModel:
    """Tests for the evaluate_model() helper."""

    def test_returns_dict(self, churn_Xy):
        X, y = churn_Xy
        model = LogisticRegression(max_iter=500, random_state=42)
        model.fit(X, y)
        metrics = evaluate_model(model, X, y, "test_model")
        assert isinstance(metrics, dict)

    def test_required_keys(self, churn_Xy):
        X, y = churn_Xy
        model = LogisticRegression(max_iter=500, random_state=42)
        model.fit(X, y)
        metrics = evaluate_model(model, X, y, "test_model")
        required = {"model_name", "accuracy", "precision", "recall", "f1",
                     "auc_roc", "confusion_matrix", "classification_report"}
        assert required.issubset(set(metrics.keys()))

    def test_metrics_in_range(self, churn_Xy):
        X, y = churn_Xy
        model = LogisticRegression(max_iter=500, random_state=42)
        model.fit(X, y)
        metrics = evaluate_model(model, X, y, "test_model")
        for key in ("accuracy", "precision", "recall", "f1", "auc_roc"):
            assert 0.0 <= metrics[key] <= 1.0

    def test_confusion_matrix_shape(self, churn_Xy):
        X, y = churn_Xy
        model = LogisticRegression(max_iter=500, random_state=42)
        model.fit(X, y)
        metrics = evaluate_model(model, X, y, "test_model")
        assert metrics["confusion_matrix"].shape == (2, 2)


# ═══════════════════════════════════════════════════════════════════════════
# CHURN BASELINE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestChurnBaseline:
    """Tests for train_churn_baseline()."""

    def test_returns_tuple_of_three(self, churn_Xy):
        X, y = churn_Xy
        result = train_churn_baseline(X, y)
        assert len(result) == 3

    def test_model_is_logistic_regression(self, churn_Xy):
        X, y = churn_Xy
        model, _, _ = train_churn_baseline(X, y)
        assert isinstance(model, LogisticRegression)

    def test_metrics_dict_returned(self, churn_Xy):
        X, y = churn_Xy
        _, metrics, _ = train_churn_baseline(X, y)
        assert "accuracy" in metrics
        assert "auc_roc" in metrics

    def test_splits_returned(self, churn_Xy):
        X, y = churn_Xy
        _, _, splits = train_churn_baseline(X, y)
        assert "X_train" in splits
        assert "X_test" in splits
        assert "y_train" in splits
        assert "y_test" in splits

    def test_split_sizes(self, churn_Xy):
        X, y = churn_Xy
        _, _, splits = train_churn_baseline(X, y, test_size=0.2)
        total = len(splits["X_train"]) + len(splits["X_test"])
        assert total == len(X)

    def test_auc_above_random(self, churn_Xy):
        """Baseline should beat random (AUC > 0.5)."""
        X, y = churn_Xy
        _, metrics, _ = train_churn_baseline(X, y)
        assert metrics["auc_roc"] > 0.5

    def test_reproducibility(self, churn_Xy):
        """Same seed → same results."""
        X, y = churn_Xy
        _, m1, _ = train_churn_baseline(X, y, random_state=42)
        _, m2, _ = train_churn_baseline(X, y, random_state=42)
        assert m1["auc_roc"] == m2["auc_roc"]
        assert m1["f1"] == m2["f1"]


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD BASELINE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFraudBaseline:
    """Tests for train_fraud_baseline()."""

    def test_returns_tuple_of_three(self, fraud_Xy):
        X, y = fraud_Xy
        result = train_fraud_baseline(X, y)
        assert len(result) == 3

    def test_model_is_decision_tree(self, fraud_Xy):
        X, y = fraud_Xy
        model, _, _ = train_fraud_baseline(X, y)
        assert isinstance(model, DecisionTreeClassifier)

    def test_metrics_dict_returned(self, fraud_Xy):
        X, y = fraud_Xy
        _, metrics, _ = train_fraud_baseline(X, y)
        assert "accuracy" in metrics
        assert "auc_roc" in metrics

    def test_splits_returned(self, fraud_Xy):
        X, y = fraud_Xy
        _, _, splits = train_fraud_baseline(X, y)
        assert "X_train" in splits
        assert "X_test" in splits

    def test_max_depth_respected(self, fraud_Xy):
        X, y = fraud_Xy
        model, _, _ = train_fraud_baseline(X, y)
        assert model.get_depth() <= 6

    def test_reproducibility(self, fraud_Xy):
        X, y = fraud_Xy
        _, m1, _ = train_fraud_baseline(X, y, random_state=42)
        _, m2, _ = train_fraud_baseline(X, y, random_state=42)
        assert m1["f1"] == m2["f1"]


# ═══════════════════════════════════════════════════════════════════════════
# COMPARE MODELS TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestCompareModels:
    """Tests for compare_models()."""

    def test_returns_dataframe(self, churn_Xy, fraud_Xy):
        _, m1, _ = train_churn_baseline(*churn_Xy)
        _, m2, _ = train_fraud_baseline(*fraud_Xy)
        table = compare_models(m1, m2)
        assert isinstance(table, pd.DataFrame)

    def test_correct_row_count(self, churn_Xy, fraud_Xy):
        _, m1, _ = train_churn_baseline(*churn_Xy)
        _, m2, _ = train_fraud_baseline(*fraud_Xy)
        table = compare_models(m1, m2)
        assert len(table) == 2

    def test_has_metric_columns(self, churn_Xy):
        _, m1, _ = train_churn_baseline(*churn_Xy)
        table = compare_models(m1)
        expected_cols = {"Model", "Accuracy", "Precision", "Recall", "F1", "AUC-ROC"}
        assert expected_cols.issubset(set(table.columns))

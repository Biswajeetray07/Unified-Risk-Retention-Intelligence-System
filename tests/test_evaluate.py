# ============================================================================
# URRIS v3.5 — Tests for Full Model Evaluation
# ============================================================================

import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.data.generator import generate_all
from src.features.pipeline import build_pipeline, extract_features_and_target
from src.metrics.business_metrics import BusinessResult
from src.models.evaluate import (
    full_evaluate,
    print_evaluation,
    compare_models,
    print_comparison,
    select_best_model,
)


# ── Shared fixtures ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def churn_data():
    """Return (model, X_test, y_test) for churn."""
    datasets = generate_all(n_customers=500, n_transactions=2_000, seed=42)
    pipe = build_pipeline("churn")
    processed = pipe.fit_transform(datasets["customers"])
    X, y = extract_features_and_target(processed, "churn")

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    model = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test


@pytest.fixture(scope="module")
def fraud_data():
    """Return (model, X_test, y_test) for fraud."""
    datasets = generate_all(n_customers=200, n_transactions=3_000, seed=42)
    pipe = build_pipeline("fraud", scaler="robust")
    processed = pipe.fit_transform(datasets["transactions"])
    X, y = extract_features_and_target(processed, "fraud")

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    model = DecisionTreeClassifier(class_weight="balanced", max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test


# ═══════════════════════════════════════════════════════════════════════════
# FULL EVALUATE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFullEvaluate:
    """Tests for full_evaluate()."""

    def test_returns_dict(self, churn_data):
        model, X_test, y_test = churn_data
        results = full_evaluate(model, X_test, y_test, "test", "churn")
        assert isinstance(results, dict)

    def test_ml_metrics_present(self, churn_data):
        model, X_test, y_test = churn_data
        results = full_evaluate(model, X_test, y_test, "test", "churn")
        for key in ("auc_roc", "auc_pr", "precision", "recall", "f1", "accuracy"):
            assert key in results
            assert 0.0 <= results[key] <= 1.0

    def test_confusion_matrix_present(self, churn_data):
        model, X_test, y_test = churn_data
        results = full_evaluate(model, X_test, y_test, "test", "churn")
        assert "confusion_matrix" in results
        assert results["confusion_matrix"].shape == (2, 2)

    def test_business_result_present(self, churn_data):
        model, X_test, y_test = churn_data
        results = full_evaluate(model, X_test, y_test, "test", "churn")
        assert "business_result" in results
        assert isinstance(results["business_result"], BusinessResult)

    def test_optimal_threshold_present(self, churn_data):
        model, X_test, y_test = churn_data
        results = full_evaluate(model, X_test, y_test, "test", "churn", optimize_threshold=True)
        assert "optimal_threshold" in results
        assert 0.0 < results["optimal_threshold"] < 1.0
        assert "optimal_business" in results

    def test_no_threshold_optimization(self, churn_data):
        model, X_test, y_test = churn_data
        results = full_evaluate(model, X_test, y_test, "test", "churn", optimize_threshold=False)
        assert "optimal_threshold" not in results

    def test_fraud_model_type(self, fraud_data):
        model, X_test, y_test = fraud_data
        results = full_evaluate(model, X_test, y_test, "test", "fraud")
        assert results["model_type"] == "fraud"
        assert "business_result" in results

    def test_optimized_metrics_at_threshold(self, churn_data):
        model, X_test, y_test = churn_data
        results = full_evaluate(model, X_test, y_test, "test", "churn")
        for key in ("precision_at_opt", "recall_at_opt", "f1_at_opt"):
            assert key in results
            assert 0.0 <= results[key] <= 1.0


# ═══════════════════════════════════════════════════════════════════════════
# PRINT EVALUATION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestPrintEvaluation:
    """Tests for print_evaluation() — just verify it doesn't crash."""

    def test_print_churn(self, churn_data, capsys):
        model, X_test, y_test = churn_data
        results = full_evaluate(model, X_test, y_test, "test", "churn")
        print_evaluation(results)
        captured = capsys.readouterr()
        assert "AUC-ROC" in captured.out
        assert "Net Profit" in captured.out

    def test_print_without_optimization(self, churn_data, capsys):
        model, X_test, y_test = churn_data
        results = full_evaluate(model, X_test, y_test, "test", "churn", optimize_threshold=False)
        print_evaluation(results)
        captured = capsys.readouterr()
        assert "AUC-ROC" in captured.out


# ═══════════════════════════════════════════════════════════════════════════
# COMPARE MODELS TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestCompareModels:
    """Tests for compare_models()."""

    def test_returns_dataframe(self, churn_data):
        model, X_test, y_test = churn_data
        r1 = full_evaluate(model, X_test, y_test, "model_a", "churn")
        r2 = full_evaluate(model, X_test, y_test, "model_b", "churn")
        table = compare_models({"A": r1, "B": r2})
        assert isinstance(table, pd.DataFrame)
        assert len(table) == 2

    def test_has_ml_columns(self, churn_data):
        model, X_test, y_test = churn_data
        r1 = full_evaluate(model, X_test, y_test, "model_a", "churn")
        table = compare_models({"A": r1})
        expected = {"Model", "AUC-ROC", "AUC-PR", "Precision", "Recall", "F1"}
        assert expected.issubset(set(table.columns))

    def test_has_business_columns(self, churn_data):
        model, X_test, y_test = churn_data
        r1 = full_evaluate(model, X_test, y_test, "model_a", "churn")
        table = compare_models({"A": r1})
        assert "Profit ($)" in table.columns
        assert "Best Threshold" in table.columns

    def test_print_comparison_no_crash(self, churn_data, capsys):
        model, X_test, y_test = churn_data
        r1 = full_evaluate(model, X_test, y_test, "model_a", "churn")
        table = compare_models({"A": r1})
        print_comparison(table)
        captured = capsys.readouterr()
        assert "Model Comparison" in captured.out


# ═══════════════════════════════════════════════════════════════════════════
# BEST MODEL SELECTION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestSelectBestModel:
    """Tests for select_best_model()."""

    def test_returns_name_and_results(self, churn_data):
        model, X_test, y_test = churn_data
        r1 = full_evaluate(model, X_test, y_test, "model_a", "churn")
        results = {"A": r1}
        name, best = select_best_model(results, "auc_roc")
        assert name == "A"
        assert isinstance(best, dict)

    def test_picks_higher_auc(self, churn_data):
        model, X_test, y_test = churn_data
        r1 = full_evaluate(model, X_test, y_test, "model_a", "churn")
        r2 = full_evaluate(model, X_test, y_test, "model_b", "churn")
        # Force r2 to have higher AUC for testing
        r2["auc_roc"] = r1["auc_roc"] + 0.01
        name, _ = select_best_model({"A": r1, "B": r2}, "auc_roc")
        assert name == "B"

    def test_picks_by_profit(self, churn_data):
        model, X_test, y_test = churn_data
        r1 = full_evaluate(model, X_test, y_test, "cheap", "churn")
        r2 = full_evaluate(model, X_test, y_test, "profitable", "churn")
        r2["net_profit_optimized"] = r1["net_profit_optimized"] + 10000
        name, _ = select_best_model({"cheap": r1, "profitable": r2}, "net_profit_optimized")
        assert name == "profitable"

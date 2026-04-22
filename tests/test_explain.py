# ============================================================================
# URRIS v3.5 — Tests for SHAP Explanations
# ============================================================================

import numpy as np
import pandas as pd
import pytest

import lightgbm as lgb

from src.data.generator import generate_all
from src.features.pipeline import build_pipeline, extract_features_and_target
from src.models.explain import (
    get_global_importance,
    explain_prediction,
    explain_batch,
    format_explanation_for_api,
)


# ── Shared fixture ─────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def churn_model_and_data():
    """Train a LightGBM model and return (model, X_test, y_test)."""
    datasets = generate_all(n_customers=300, n_transactions=1_000, seed=42)
    pipe = build_pipeline("churn")
    processed = pipe.fit_transform(datasets["customers"])
    X, y = extract_features_and_target(processed, "churn")

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    model = lgb.LGBMClassifier(
        n_estimators=50, max_depth=4, verbosity=-1, n_jobs=-1,
        scale_pos_weight=n_neg / max(n_pos, 1), random_state=42,
    )
    model.fit(X_train, y_train)
    return model, X_test, y_test


# ═══════════════════════════════════════════════════════════════════════════
# GLOBAL IMPORTANCE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestGlobalImportance:
    """Tests for get_global_importance()."""

    def test_returns_dataframe(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = get_global_importance(model, X_test)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = get_global_importance(model, X_test)
        assert "feature" in result.columns
        assert "mean_abs_shap" in result.columns
        assert "rank" in result.columns

    def test_sorted_by_importance(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = get_global_importance(model, X_test)
        shap_vals = result["mean_abs_shap"].tolist()
        assert shap_vals == sorted(shap_vals, reverse=True)

    def test_top_n_respected(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = get_global_importance(model, X_test, top_n=5)
        assert len(result) <= 5

    def test_values_are_nonnegative(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = get_global_importance(model, X_test)
        assert (result["mean_abs_shap"] >= 0).all()


# ═══════════════════════════════════════════════════════════════════════════
# LOCAL EXPLANATION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestExplainPrediction:
    """Tests for explain_prediction()."""

    def test_returns_dict(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = explain_prediction(model, X_test.iloc[[0]])
        assert isinstance(result, dict)

    def test_has_required_keys(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = explain_prediction(model, X_test.iloc[[0]])
        required = {"prediction", "probability", "base_value",
                     "top_positive", "top_negative", "all_contributions"}
        assert required.issubset(set(result.keys()))

    def test_prediction_is_binary(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = explain_prediction(model, X_test.iloc[[0]])
        assert result["prediction"] in (0, 1)

    def test_probability_in_range(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = explain_prediction(model, X_test.iloc[[0]])
        assert 0.0 <= result["probability"] <= 1.0

    def test_contributions_have_feature_names(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = explain_prediction(model, X_test.iloc[[0]])
        for c in result["all_contributions"]:
            assert "feature" in c
            assert "shap_value" in c
            assert "impact" in c

    def test_positive_contributions_are_positive(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = explain_prediction(model, X_test.iloc[[0]])
        for c in result["top_positive"]:
            assert c["shap_value"] > 0

    def test_negative_contributions_are_negative(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = explain_prediction(model, X_test.iloc[[0]])
        for c in result["top_negative"]:
            assert c["shap_value"] < 0

    def test_multi_row_raises(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        with pytest.raises(ValueError, match="Expected 1 row"):
            explain_prediction(model, X_test.head(3))


# ═══════════════════════════════════════════════════════════════════════════
# BATCH EXPLANATION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestExplainBatch:
    """Tests for explain_batch()."""

    def test_returns_list(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = explain_batch(model, X_test.head(3))
        assert isinstance(result, list)
        assert len(result) == 3

    def test_each_item_is_explanation(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        result = explain_batch(model, X_test.head(2))
        for exp in result:
            assert "prediction" in exp
            assert "probability" in exp


# ═══════════════════════════════════════════════════════════════════════════
# API FORMAT TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFormatExplanation:
    """Tests for format_explanation_for_api()."""

    def test_returns_dict(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        exp = explain_prediction(model, X_test.iloc[[0]])
        api = format_explanation_for_api(exp)
        assert isinstance(api, dict)

    def test_has_risk_level(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        exp = explain_prediction(model, X_test.iloc[[0]])
        api = format_explanation_for_api(exp)
        assert api["risk_level"] in ("HIGH", "MEDIUM", "LOW")

    def test_reasons_are_lists(self, churn_model_and_data):
        model, X_test, _ = churn_model_and_data
        exp = explain_prediction(model, X_test.iloc[[0]])
        api = format_explanation_for_api(exp)
        assert isinstance(api["reasons_for"], list)
        assert isinstance(api["reasons_against"], list)

    def test_json_serializable(self, churn_model_and_data):
        import json
        model, X_test, _ = churn_model_and_data
        exp = explain_prediction(model, X_test.iloc[[0]])
        api = format_explanation_for_api(exp)
        serialized = json.dumps(api)
        assert isinstance(serialized, str)

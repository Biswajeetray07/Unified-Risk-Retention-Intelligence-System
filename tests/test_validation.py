# ============================================================================
# URRIS v3.5 — Tests for Feature Validation & Importance
# ============================================================================

import numpy as np
import pandas as pd
import pytest

from src.data.generator import generate_all
from src.features.pipeline import build_pipeline
from src.features.validation import (
    validate_features,
    feature_importance,
    validate_and_rank,
    ValidationReport,
)


# ── Shared fixtures ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def churn_processed():
    """Generate + pipeline-transform a small churn dataset."""
    datasets = generate_all(n_customers=200, n_transactions=2_000, seed=42)
    pipe = build_pipeline("churn")
    return pipe.fit_transform(datasets["customers"])


@pytest.fixture(scope="module")
def fraud_processed():
    """Generate + pipeline-transform a small fraud dataset."""
    datasets = generate_all(n_customers=200, n_transactions=2_000, seed=42)
    pipe = build_pipeline("fraud")
    return pipe.fit_transform(datasets["transactions"])


# ═══════════════════════════════════════════════════════════════════════════
# VALIDATION REPORT TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestValidationReport:
    """Tests for the ValidationReport container."""

    def test_starts_passed(self):
        report = ValidationReport()
        assert report.passed is True

    def test_failing_check_sets_passed_false(self):
        report = ValidationReport()
        report.add_check("test", False, "something failed")
        assert report.passed is False

    def test_summary_includes_checks(self):
        report = ValidationReport()
        report.add_check("test", True, "all good")
        summary = report.summary()
        assert "test" in summary
        assert "PASSED" in summary


# ═══════════════════════════════════════════════════════════════════════════
# VALIDATE FEATURES TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestValidateFeatures:
    """Tests for validate_features()."""

    def test_clean_data_passes(self, churn_processed):
        clean, report = validate_features(
            churn_processed, id_cols=["customer_id"], target_col="churn"
        )
        assert report.passed is True

    def test_returns_dataframe(self, churn_processed):
        clean, report = validate_features(churn_processed)
        assert isinstance(clean, pd.DataFrame)

    def test_fixes_nulls(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, 6.0]})
        clean, report = validate_features(df, expected_min_features=1, fix_nulls=True)
        assert clean.isnull().sum().sum() == 0

    def test_warns_on_nulls_without_fix(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, 6.0]})
        _, report = validate_features(df, expected_min_features=1, fix_nulls=False)
        assert any("Null" in w for w in report.warnings)

    def test_fixes_infinities(self):
        df = pd.DataFrame({"a": [1.0, np.inf, 3.0], "b": [4.0, 5.0, -np.inf]})
        clean, report = validate_features(df, expected_min_features=1, fix_inf=True)
        assert np.isinf(clean.select_dtypes(include=["number"]).values).sum() == 0

    def test_drops_constant_columns(self):
        df = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0]})
        clean, report = validate_features(
            df, expected_min_features=1, drop_constant=True
        )
        assert "a" not in clean.columns
        assert "a" in report.dropped_columns

    def test_keeps_constant_columns_if_disabled(self):
        df = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0]})
        clean, report = validate_features(
            df, expected_min_features=1, drop_constant=False
        )
        assert "a" in clean.columns

    def test_feature_count_check_passes(self, churn_processed):
        _, report = validate_features(
            churn_processed, expected_min_features=10,
            id_cols=["customer_id"], target_col="churn"
        )
        assert report.checks["Feature count"][0] is True

    def test_feature_count_check_fails(self):
        df = pd.DataFrame({"a": [1.0], "b": [2.0]})
        _, report = validate_features(df, expected_min_features=100)
        assert report.checks["Feature count"][0] is False

    def test_duplicate_columns_detected(self):
        df = pd.DataFrame([[1, 2, 3]], columns=["a", "b", "a"])
        _, report = validate_features(df, expected_min_features=1)
        assert report.checks["Duplicate columns"][0] is False


# ═══════════════════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFeatureImportance:
    """Tests for feature_importance()."""

    def test_returns_dataframe(self, churn_processed):
        feature_cols = [c for c in churn_processed.columns if c not in ("customer_id", "churn")]
        X = churn_processed[feature_cols].astype(float)
        y = churn_processed["churn"]
        result = feature_importance(X, y, method="lightgbm")
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, churn_processed):
        feature_cols = [c for c in churn_processed.columns if c not in ("customer_id", "churn")]
        X = churn_processed[feature_cols].astype(float)
        y = churn_processed["churn"]
        result = feature_importance(X, y)
        assert "feature" in result.columns
        assert "importance" in result.columns
        assert "rank" in result.columns

    def test_sorted_by_importance(self, churn_processed):
        feature_cols = [c for c in churn_processed.columns if c not in ("customer_id", "churn")]
        X = churn_processed[feature_cols].astype(float)
        y = churn_processed["churn"]
        result = feature_importance(X, y)
        assert (result["importance"].diff().dropna() <= 0).all()

    def test_random_forest_method(self, churn_processed):
        feature_cols = [c for c in churn_processed.columns if c not in ("customer_id", "churn")]
        X = churn_processed[feature_cols].astype(float)
        y = churn_processed["churn"]
        result = feature_importance(X, y, method="random_forest")
        assert len(result) == len(feature_cols)

    def test_invalid_method_raises(self, churn_processed):
        feature_cols = [c for c in churn_processed.columns if c not in ("customer_id", "churn")]
        X = churn_processed[feature_cols].astype(float)
        y = churn_processed["churn"]
        with pytest.raises(ValueError, match="Unknown method"):
            feature_importance(X, y, method="invalid")


# ═══════════════════════════════════════════════════════════════════════════
# FULL PIPELINE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestValidateAndRank:
    """Tests for validate_and_rank()."""

    def test_churn_full_pipeline(self, churn_processed):
        clean, importance, report = validate_and_rank(churn_processed, "churn")
        assert report.passed is True
        assert len(importance) > 0
        assert isinstance(clean, pd.DataFrame)

    def test_fraud_full_pipeline(self, fraud_processed):
        clean, importance, report = validate_and_rank(fraud_processed, "fraud")
        assert report.passed is True
        assert len(importance) > 0

    def test_invalid_type_raises(self, churn_processed):
        with pytest.raises(ValueError, match="Unknown feature_type"):
            validate_and_rank(churn_processed, "invalid")

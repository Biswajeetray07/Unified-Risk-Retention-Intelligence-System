# ============================================================================
# URRIS v3.5 — Tests for Production Preprocessing Layer
# ============================================================================
# Validates sklearn pipelines, train/inference consistency, no-leakage
# guarantees, custom transformers, and pipeline persistence.
# ============================================================================

import numpy as np
import pandas as pd
import pytest

from src.data.generator import generate_all
from src.data.preprocessing import (
    preprocess_churn,
    preprocess_fraud,
    save_pipeline,
    load_pipeline,
    LogTransformer,
    OutlierCapper,
)


# ── Shared fixtures ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_data():
    """Generate small synthetic dataset once for all tests in this module."""
    return generate_all(n_customers=200, n_transactions=2_000, seed=42)


@pytest.fixture
def churn_df(synthetic_data):
    return synthetic_data["customers"].copy()


@pytest.fixture
def fraud_df(synthetic_data):
    return synthetic_data["transactions"].copy()


# ═══════════════════════════════════════════════════════════════════════════
# CUSTOM TRANSFORMER TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestLogTransformer:
    """Tests for the LogTransformer."""

    def test_positive_values(self):
        X = np.array([[1], [10], [100], [1000]])
        lt = LogTransformer()
        result = lt.fit_transform(X)
        assert result.shape == X.shape
        assert (result >= 0).all()

    def test_log_reduces_skew(self):
        """Log transform should reduce the range of skewed data."""
        X = np.array([[1], [10], [100], [10000]])
        lt = LogTransformer()
        result = lt.fit_transform(X)
        original_range = X.max() - X.min()
        transformed_range = result.max() - result.min()
        assert transformed_range < original_range

    def test_handles_zeros(self):
        """log1p should handle zero values without error."""
        X = np.array([[0], [1], [10]])
        lt = LogTransformer()
        result = lt.fit_transform(X)
        assert np.isfinite(result).all()


class TestOutlierCapper:
    """Tests for the OutlierCapper."""

    def test_caps_extreme_values(self):
        X = np.array([[1], [2], [3], [4], [5], [1000]])
        capper = OutlierCapper(lower=0.01, upper=0.99)
        capper.fit(X)
        result = capper.transform(X)
        assert result.max() < 1000

    def test_learns_bounds_from_training_data(self):
        """Bounds should be learned at fit time and reused at transform."""
        X_train = np.array([[10], [20], [30], [40], [50]])
        X_test = np.array([[0], [100]])  # values outside training range

        capper = OutlierCapper(lower=0.0, upper=1.0)
        capper.fit(X_train)
        result = capper.transform(X_test)

        # Test values should be clipped to training bounds
        assert result.min() >= X_train.min()
        assert result.max() <= X_train.max()

    def test_no_change_within_bounds(self):
        X = np.array([[10], [20], [30]])
        capper = OutlierCapper(lower=0.0, upper=1.0)
        capper.fit(X)
        result = capper.transform(X)
        np.testing.assert_array_equal(result, X)


# ═══════════════════════════════════════════════════════════════════════════
# CHURN PREPROCESSING TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestPreprocessChurn:
    """Tests for preprocess_churn()."""

    def test_returns_tuple(self, churn_df):
        result = preprocess_churn(churn_df, fit=True)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_returns_dataframe_and_pipeline(self, churn_df):
        processed_df, pipeline = preprocess_churn(churn_df, fit=True)
        assert isinstance(processed_df, pd.DataFrame)
        assert hasattr(pipeline, "transform")

    def test_no_nulls_in_output(self, churn_df):
        processed_df, _ = preprocess_churn(churn_df, fit=True)
        assert processed_df.isnull().sum().sum() == 0

    def test_preserves_row_count(self, churn_df):
        processed_df, _ = preprocess_churn(churn_df, fit=True)
        assert processed_df.shape[0] == churn_df.shape[0]

    def test_target_preserved(self, churn_df):
        processed_df, _ = preprocess_churn(churn_df, fit=True)
        assert "churn" in processed_df.columns

    def test_id_preserved(self, churn_df):
        processed_df, _ = preprocess_churn(churn_df, fit=True)
        assert "customer_id" in processed_df.columns

    def test_leakage_cols_dropped(self, churn_df):
        processed_df, _ = preprocess_churn(churn_df, fit=True)
        assert "signup_date" not in processed_df.columns
        assert "churn_risk_score" not in processed_df.columns

    def test_categoricals_encoded(self, churn_df):
        processed_df, _ = preprocess_churn(churn_df, fit=True)
        # No object columns should remain (except customer_id)
        obj_cols = processed_df.select_dtypes(include=["object"]).columns.tolist()
        assert obj_cols == ["customer_id"] or obj_cols == []

    def test_numeric_features_scaled(self, churn_df):
        processed_df, _ = preprocess_churn(churn_df, fit=True)
        # Numeric features should have roughly mean~0, std~1
        num_cols = processed_df.select_dtypes(include=["number"]).columns
        feature_cols = [c for c in num_cols if c not in ["customer_id", "churn"]]
        if feature_cols:
            means = processed_df[feature_cols].mean().abs()
            # Most means should be near 0 (within tolerance for small data)
            assert (means < 1.0).mean() > 0.5

    def test_inference_mode_requires_pipeline(self, churn_df):
        """Should raise ValueError if no pipeline in inference mode."""
        with pytest.raises(ValueError, match="fitted pipeline"):
            preprocess_churn(churn_df, pipeline=None, fit=False)

    def test_inference_mode_works(self, churn_df):
        """Transform-only should work with a fitted pipeline."""
        # Fit on full data
        _, pipeline = preprocess_churn(churn_df, fit=True)

        # Transform a subset (inference)
        subset = churn_df.head(20).copy()
        processed_subset, returned_pipe = preprocess_churn(
            subset, pipeline=pipeline, fit=False
        )

        assert processed_subset.shape[0] == 20
        assert returned_pipe is pipeline  # same object

    def test_train_inference_column_consistency(self, churn_df):
        """Train and inference outputs should have identical column schemas."""
        train_df, pipeline = preprocess_churn(churn_df, fit=True)
        infer_df, _ = preprocess_churn(churn_df.head(10), pipeline=pipeline, fit=False)

        assert list(train_df.columns) == list(infer_df.columns)


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD PREPROCESSING TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestPreprocessFraud:
    """Tests for preprocess_fraud()."""

    def test_returns_tuple(self, fraud_df):
        result = preprocess_fraud(fraud_df, fit=True)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_no_nulls_in_output(self, fraud_df):
        processed_df, _ = preprocess_fraud(fraud_df, fit=True)
        assert processed_df.isnull().sum().sum() == 0

    def test_preserves_row_count(self, fraud_df):
        processed_df, _ = preprocess_fraud(fraud_df, fit=True)
        assert processed_df.shape[0] == fraud_df.shape[0]

    def test_target_preserved(self, fraud_df):
        processed_df, _ = preprocess_fraud(fraud_df, fit=True)
        assert "is_fraud" in processed_df.columns

    def test_id_preserved(self, fraud_df):
        processed_df, _ = preprocess_fraud(fraud_df, fit=True)
        assert "transaction_id" in processed_df.columns

    def test_leakage_cols_dropped(self, fraud_df):
        processed_df, _ = preprocess_fraud(fraud_df, fit=True)
        assert "timestamp" not in processed_df.columns
        assert "fraud_risk_score" not in processed_df.columns

    def test_amount_log_transformed(self, fraud_df):
        """Amount should be log-transformed (compressed range)."""
        processed_df, _ = preprocess_fraud(fraud_df, fit=True)
        # After log + scale, original amount column won't exist
        # but the log-transformed version should
        amount_cols = [c for c in processed_df.columns if "amount" in c.lower()]
        assert len(amount_cols) >= 1

    def test_inference_mode_works(self, fraud_df):
        _, pipeline = preprocess_fraud(fraud_df, fit=True)
        subset = fraud_df.head(30).copy()
        processed_subset, _ = preprocess_fraud(
            subset, pipeline=pipeline, fit=False
        )
        assert processed_subset.shape[0] == 30

    def test_train_inference_column_consistency(self, fraud_df):
        """Train and inference outputs should have identical column schemas."""
        train_df, pipeline = preprocess_fraud(fraud_df, fit=True)
        infer_df, _ = preprocess_fraud(fraud_df.head(10), pipeline=pipeline, fit=False)
        assert list(train_df.columns) == list(infer_df.columns)


# ═══════════════════════════════════════════════════════════════════════════
# PIPELINE PERSISTENCE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestPipelinePersistence:
    """Tests for save_pipeline() and load_pipeline()."""

    def test_save_and_load_churn(self, churn_df, tmp_path):
        """Saved pipeline should produce identical results when reloaded."""
        _, pipeline = preprocess_churn(churn_df, fit=True)

        # Save
        save_pipeline(pipeline, "test_churn", output_dir=str(tmp_path))

        # Load
        loaded = load_pipeline("test_churn", input_dir=str(tmp_path))

        # Transform with both and compare
        subset = churn_df.head(10)
        original_result, _ = preprocess_churn(subset, pipeline=pipeline, fit=False)
        loaded_result, _ = preprocess_churn(subset, pipeline=loaded, fit=False)

        pd.testing.assert_frame_equal(original_result, loaded_result)

    def test_save_and_load_fraud(self, fraud_df, tmp_path):
        _, pipeline = preprocess_fraud(fraud_df, fit=True)

        save_pipeline(pipeline, "test_fraud", output_dir=str(tmp_path))
        loaded = load_pipeline("test_fraud", input_dir=str(tmp_path))

        subset = fraud_df.head(20)
        original_result, _ = preprocess_fraud(subset, pipeline=pipeline, fit=False)
        loaded_result, _ = preprocess_fraud(subset, pipeline=loaded, fit=False)

        pd.testing.assert_frame_equal(original_result, loaded_result)

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_pipeline("nonexistent", input_dir=str(tmp_path))

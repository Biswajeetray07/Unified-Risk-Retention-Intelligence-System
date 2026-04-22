# ============================================================================
# URRIS v3.5 — Tests for Unified sklearn Pipeline
# ============================================================================
# Validates pipeline construction, fit/transform consistency, train/inference
# parity, persistence (save→load→transform), and feature extraction.
# ============================================================================

import numpy as np
import pandas as pd
import pytest

from src.data.generator import generate_all
from src.features.pipeline import (
    build_pipeline,
    save_pipeline,
    load_pipeline,
    extract_features_and_target,
    ChurnFeatureTransformer,
    FraudFeatureTransformer,
    DataFrameScaler,
)


# ── Shared fixtures ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_data():
    """Generate small synthetic dataset once for all tests."""
    return generate_all(n_customers=200, n_transactions=2_000, seed=42)


@pytest.fixture
def churn_df(synthetic_data):
    return synthetic_data["customers"].copy()


@pytest.fixture
def fraud_df(synthetic_data):
    return synthetic_data["transactions"].copy()


# ═══════════════════════════════════════════════════════════════════════════
# PIPELINE CONSTRUCTION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestBuildPipeline:
    """Tests for build_pipeline()."""

    def test_churn_pipeline_creates(self):
        pipe = build_pipeline("churn")
        assert pipe is not None
        assert len(pipe.steps) == 2

    def test_fraud_pipeline_creates(self):
        pipe = build_pipeline("fraud")
        assert pipe is not None
        assert len(pipe.steps) == 2

    def test_invalid_type_raises(self):
        with pytest.raises(ValueError, match="Unknown feature_type"):
            build_pipeline("invalid")

    def test_pipeline_step_names(self):
        pipe = build_pipeline("churn")
        step_names = [name for name, _ in pipe.steps]
        assert "feature_engineer" in step_names
        assert "scaler" in step_names

    def test_robust_scaler_option(self):
        pipe = build_pipeline("fraud", scaler="robust")
        scaler_step = pipe.named_steps["scaler"]
        from sklearn.preprocessing import RobustScaler
        assert scaler_step.scaler_class == RobustScaler


# ═══════════════════════════════════════════════════════════════════════════
# CHURN PIPELINE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestChurnPipeline:
    """Tests for the churn pipeline end-to-end."""

    def test_fit_transform_returns_dataframe(self, churn_df):
        pipe = build_pipeline("churn")
        result = pipe.fit_transform(churn_df)
        assert isinstance(result, pd.DataFrame)

    def test_preserves_row_count(self, churn_df):
        pipe = build_pipeline("churn")
        result = pipe.fit_transform(churn_df)
        assert result.shape[0] == churn_df.shape[0]

    def test_target_preserved(self, churn_df):
        pipe = build_pipeline("churn")
        result = pipe.fit_transform(churn_df)
        assert "churn" in result.columns

    def test_id_preserved(self, churn_df):
        pipe = build_pipeline("churn")
        result = pipe.fit_transform(churn_df)
        assert "customer_id" in result.columns

    def test_features_scaled(self, churn_df):
        """Numeric features should have roughly mean≈0 after standard scaling."""
        pipe = build_pipeline("churn")
        result = pipe.fit_transform(churn_df)
        feature_cols = [c for c in result.columns if c not in ("customer_id", "churn")]
        means = result[feature_cols].mean().abs()
        # Most means should be near zero
        assert (means < 0.5).mean() > 0.7

    def test_no_nulls(self, churn_df):
        pipe = build_pipeline("churn")
        result = pipe.fit_transform(churn_df)
        assert result.isnull().sum().sum() == 0

    def test_no_infinities(self, churn_df):
        pipe = build_pipeline("churn")
        result = pipe.fit_transform(churn_df)
        numeric = result.select_dtypes(include=["number"])
        assert np.isinf(numeric.values).sum() == 0

    def test_transform_only_works(self, churn_df):
        """transform() should work after fit() with consistent columns."""
        pipe = build_pipeline("churn")
        pipe.fit(churn_df)
        result = pipe.transform(churn_df.head(10))
        assert result.shape[0] == 10

    def test_train_inference_consistency(self, churn_df):
        """Train and inference should produce identical column schemas."""
        pipe = build_pipeline("churn")
        train_result = pipe.fit_transform(churn_df)
        infer_result = pipe.transform(churn_df.head(20))
        assert list(train_result.columns) == list(infer_result.columns)


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD PIPELINE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFraudPipeline:
    """Tests for the fraud pipeline end-to-end."""

    def test_fit_transform_returns_dataframe(self, fraud_df):
        pipe = build_pipeline("fraud", scaler="robust")
        result = pipe.fit_transform(fraud_df)
        assert isinstance(result, pd.DataFrame)

    def test_preserves_row_count(self, fraud_df):
        pipe = build_pipeline("fraud")
        result = pipe.fit_transform(fraud_df)
        assert result.shape[0] == fraud_df.shape[0]

    def test_target_preserved(self, fraud_df):
        pipe = build_pipeline("fraud")
        result = pipe.fit_transform(fraud_df)
        assert "is_fraud" in result.columns

    def test_ids_preserved(self, fraud_df):
        pipe = build_pipeline("fraud")
        result = pipe.fit_transform(fraud_df)
        assert "transaction_id" in result.columns
        assert "customer_id" in result.columns

    def test_no_nulls(self, fraud_df):
        pipe = build_pipeline("fraud")
        result = pipe.fit_transform(fraud_df)
        assert result.isnull().sum().sum() == 0

    def test_train_inference_consistency(self, fraud_df):
        pipe = build_pipeline("fraud")
        train_result = pipe.fit_transform(fraud_df)
        infer_result = pipe.transform(fraud_df.head(30))
        assert list(train_result.columns) == list(infer_result.columns)


# ═══════════════════════════════════════════════════════════════════════════
# EXTRACT FEATURES AND TARGET TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestExtractFeaturesAndTarget:
    """Tests for extract_features_and_target()."""

    def test_churn_extraction(self, churn_df):
        pipe = build_pipeline("churn")
        processed = pipe.fit_transform(churn_df)
        X, y = extract_features_and_target(processed, "churn")

        assert "customer_id" not in X.columns
        assert "churn" not in X.columns
        assert len(y) == len(X)
        assert set(y.unique()).issubset({0, 1})

    def test_fraud_extraction(self, fraud_df):
        pipe = build_pipeline("fraud")
        processed = pipe.fit_transform(fraud_df)
        X, y = extract_features_and_target(processed, "fraud")

        assert "transaction_id" not in X.columns
        assert "customer_id" not in X.columns
        assert "is_fraud" not in X.columns
        assert len(y) == len(X)

    def test_feature_count_churn(self, churn_df):
        pipe = build_pipeline("churn")
        processed = pipe.fit_transform(churn_df)
        X, _ = extract_features_and_target(processed, "churn")
        assert X.shape[1] >= 15

    def test_feature_count_fraud(self, fraud_df):
        pipe = build_pipeline("fraud")
        processed = pipe.fit_transform(fraud_df)
        X, _ = extract_features_and_target(processed, "fraud")
        assert X.shape[1] >= 20


# ═══════════════════════════════════════════════════════════════════════════
# PERSISTENCE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestPipelinePersistence:
    """Tests for save/load pipeline round-trip."""

    def test_churn_save_load_roundtrip(self, churn_df, tmp_path):
        pipe = build_pipeline("churn")
        pipe.fit(churn_df)

        # Save
        save_pipeline(pipe, "test_churn_full", output_dir=str(tmp_path))

        # Load
        loaded = load_pipeline("test_churn_full", input_dir=str(tmp_path))

        # Compare outputs
        subset = churn_df.head(10)
        original = pipe.transform(subset)
        reloaded = loaded.transform(subset)
        pd.testing.assert_frame_equal(original, reloaded)

    def test_fraud_save_load_roundtrip(self, fraud_df, tmp_path):
        pipe = build_pipeline("fraud")
        pipe.fit(fraud_df)

        save_pipeline(pipe, "test_fraud_full", output_dir=str(tmp_path))
        loaded = load_pipeline("test_fraud_full", input_dir=str(tmp_path))

        subset = fraud_df.head(20)
        original = pipe.transform(subset)
        reloaded = loaded.transform(subset)
        pd.testing.assert_frame_equal(original, reloaded)

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_pipeline("nonexistent", input_dir=str(tmp_path))

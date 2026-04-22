# ============================================================================
# URRIS v3.5 — Tests for Churn Feature Engineering
# ============================================================================
# Validates feature shapes, no-leakage guarantees, correct computation,
# missing-value safety, and composability of individual feature helpers.
# ============================================================================

import numpy as np
import pandas as pd
import pytest

from src.data.generator import generate_customers, generate_behavior, generate_churn_labels
from src.features.churn_features import (
    build_churn_features,
    compute_rfm,
    compute_engagement_features,
    compute_behavioral_features,
    compute_account_features,
    describe_features,
)


# ── Shared fixtures ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def base_data():
    """Generate small synthetic dataset once for all tests."""
    customers = generate_customers(n=500, seed=42)
    behavior = generate_behavior(customers, seed=42)
    churn_labels = generate_churn_labels(customers, behavior, seed=42)
    # Merge churn label into customers (matches build_churn_features expectations)
    customers_full = customers.merge(churn_labels[["customer_id", "churn"]], on="customer_id")
    return customers_full, behavior


@pytest.fixture
def customers(base_data):
    return base_data[0].copy()


@pytest.fixture
def behavior(base_data):
    return base_data[1].copy()


@pytest.fixture
def merged(customers, behavior):
    return customers.merge(behavior, on="customer_id")


# ═══════════════════════════════════════════════════════════════════════════
# RFM TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeRFM:
    """Tests for compute_rfm()."""

    def test_output_shape(self, merged):
        rfm = compute_rfm(merged)
        assert rfm.shape[0] == merged.shape[0]

    def test_required_columns(self, merged):
        rfm = compute_rfm(merged)
        expected = {"rfm_recency", "rfm_frequency", "rfm_monetary",
                    "rfm_r_score", "rfm_f_score", "rfm_m_score", "rfm_score"}
        assert expected.issubset(set(rfm.columns))

    def test_scores_range(self, merged):
        rfm = compute_rfm(merged)
        for col in ["rfm_r_score", "rfm_f_score", "rfm_m_score"]:
            assert rfm[col].min() >= 1
            assert rfm[col].max() <= 5

    def test_composite_score_range(self, merged):
        rfm = compute_rfm(merged)
        assert rfm["rfm_score"].min() >= 3
        assert rfm["rfm_score"].max() <= 15

    def test_no_nulls(self, merged):
        rfm = compute_rfm(merged)
        assert rfm.isnull().sum().sum() == 0

    def test_handles_missing_values(self, merged):
        """Should handle NaN gracefully in input columns."""
        df = merged.copy()
        df.loc[df.index[:10], "last_login_days"] = np.nan
        df.loc[df.index[10:20], "login_count_30d"] = np.nan
        rfm = compute_rfm(df)
        assert rfm.isnull().sum().sum() == 0


# ═══════════════════════════════════════════════════════════════════════════
# ENGAGEMENT TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeEngagement:
    """Tests for compute_engagement_features()."""

    def test_output_shape(self, merged):
        eng = compute_engagement_features(merged)
        assert eng.shape[0] == merged.shape[0]

    def test_required_columns(self, merged):
        eng = compute_engagement_features(merged)
        expected = {"avg_session_depth", "session_intensity",
                    "engagement_ratio", "is_power_user", "session_quality_score"}
        assert expected.issubset(set(eng.columns))

    def test_no_nulls(self, merged):
        eng = compute_engagement_features(merged)
        assert eng.isnull().sum().sum() == 0

    def test_no_infinities(self, merged):
        """Division-by-zero should never produce inf values."""
        eng = compute_engagement_features(merged)
        numeric = eng.select_dtypes(include=["number"])
        assert np.isinf(numeric.values).sum() == 0

    def test_power_user_is_binary(self, merged):
        eng = compute_engagement_features(merged)
        assert set(eng["is_power_user"].unique()).issubset({0, 1})

    def test_power_user_about_10_percent(self, merged):
        eng = compute_engagement_features(merged)
        rate = eng["is_power_user"].mean()
        assert 0.05 < rate < 0.20  # ~10% with tolerance


# ═══════════════════════════════════════════════════════════════════════════
# BEHAVIORAL TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeBehavioral:
    """Tests for compute_behavioral_features()."""

    def test_output_shape(self, merged):
        beh = compute_behavioral_features(merged)
        assert beh.shape[0] == merged.shape[0]

    def test_inactivity_flag_is_binary(self, merged):
        beh = compute_behavioral_features(merged)
        assert set(beh["is_inactive"].unique()).issubset({0, 1})

    def test_inactivity_severity_range(self, merged):
        beh = compute_behavioral_features(merged)
        assert beh["inactivity_severity"].min() >= 0
        assert beh["inactivity_severity"].max() <= 3

    def test_support_burden_no_inf(self, merged):
        beh = compute_behavioral_features(merged)
        assert np.isinf(beh["support_burden"].values).sum() == 0

    def test_high_value_at_risk_is_binary(self, merged):
        beh = compute_behavioral_features(merged)
        assert set(beh["is_high_value_at_risk"].unique()).issubset({0, 1})

    def test_handles_missing_support_col(self, merged):
        """Should work even if support_tickets_90d is missing."""
        df = merged.drop(columns=["support_tickets_90d"])
        beh = compute_behavioral_features(df)
        assert "support_burden" in beh.columns
        assert (beh["support_burden"] == 0.0).all()


# ═══════════════════════════════════════════════════════════════════════════
# ACCOUNT TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeAccount:
    """Tests for compute_account_features()."""

    def test_output_shape(self, merged):
        acc = compute_account_features(merged)
        assert acc.shape[0] == merged.shape[0]

    def test_tenure_months_positive(self, merged):
        acc = compute_account_features(merged)
        assert (acc["tenure_months"] >= 0).all()

    def test_contract_commitment_ordinal(self, merged):
        acc = compute_account_features(merged)
        assert set(acc["contract_commitment"].unique()).issubset({0, 1, 2})

    def test_is_new_customer_binary(self, merged):
        acc = compute_account_features(merged)
        assert set(acc["is_new_customer"].unique()).issubset({0, 1})

    def test_no_raw_tenure_bucket(self, merged):
        """The raw categorical tenure_bucket should be dropped."""
        acc = compute_account_features(merged)
        assert "tenure_bucket" not in acc.columns

    def test_handles_missing_contract(self, merged):
        df = merged.drop(columns=["contract_type"])
        acc = compute_account_features(df)
        assert (acc["contract_commitment"] == 0).all()


# ═══════════════════════════════════════════════════════════════════════════
# FULL PIPELINE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestBuildChurnFeatures:
    """Tests for the main build_churn_features() function."""

    def test_returns_dataframe(self, customers, behavior):
        result = build_churn_features(customers, behavior)
        assert isinstance(result, pd.DataFrame)

    def test_preserves_row_count(self, customers, behavior):
        result = build_churn_features(customers, behavior)
        assert result.shape[0] == len(customers)

    def test_customer_id_preserved(self, customers, behavior):
        result = build_churn_features(customers, behavior)
        assert "customer_id" in result.columns

    def test_target_preserved(self, customers, behavior):
        result = build_churn_features(customers, behavior)
        assert "churn" in result.columns

    def test_no_raw_columns_leaked(self, customers, behavior):
        """Raw input columns should NOT appear in the output."""
        result = build_churn_features(customers, behavior)
        raw_cols = {"last_login_days", "login_count_30d", "session_duration_mins",
                    "pages_viewed_30d", "support_tickets_90d", "monthly_charges",
                    "total_charges", "tenure_days", "contract_type"}
        leaked = raw_cols & set(result.columns)
        assert len(leaked) == 0, f"Raw columns leaked: {leaked}"

    def test_no_leakage_columns(self, customers, behavior):
        """Leakage columns (risk_score, signup_date) must not appear."""
        result = build_churn_features(customers, behavior)
        assert "churn_risk_score" not in result.columns
        assert "signup_date" not in result.columns

    def test_no_nulls(self, customers, behavior):
        result = build_churn_features(customers, behavior)
        feature_cols = [c for c in result.columns if c not in ("customer_id", "churn")]
        assert result[feature_cols].isnull().sum().sum() == 0

    def test_no_infinities(self, customers, behavior):
        result = build_churn_features(customers, behavior)
        numeric = result.select_dtypes(include=["number"])
        assert np.isinf(numeric.values).sum() == 0

    def test_feature_count(self, customers, behavior):
        """Should produce at least 15 engineered features."""
        result = build_churn_features(customers, behavior)
        feature_cols = [c for c in result.columns if c not in ("customer_id", "churn")]
        assert len(feature_cols) >= 15

    def test_describe_features(self, customers, behavior):
        result = build_churn_features(customers, behavior)
        summary = describe_features(result)
        assert isinstance(summary, pd.DataFrame)
        assert "mean" in summary.columns
        assert len(summary) > 0

# ============================================================================
# URRIS v3.5 — Tests for Fraud Feature Engineering
# ============================================================================
# Validates feature shapes, no-leakage guarantees, correct computation,
# performance on larger datasets, and composability of helpers.
# ============================================================================

import numpy as np
import pandas as pd
import pytest

from src.data.generator import generate_all
from src.features.fraud_features import (
    build_fraud_features,
    compute_velocity_features,
    compute_amount_features,
    compute_temporal_features,
    compute_device_features,
    compute_geo_features,
)


# ── Shared fixture ─────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def transactions():
    """Generate small synthetic transaction dataset once for all tests."""
    datasets = generate_all(n_customers=200, n_transactions=3_000, seed=42)
    return datasets["transactions"]


# ═══════════════════════════════════════════════════════════════════════════
# VELOCITY TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestVelocityFeatures:
    """Tests for compute_velocity_features()."""

    def test_output_shape(self, transactions):
        vel = compute_velocity_features(transactions)
        assert vel.shape[0] == transactions.shape[0]

    def test_required_columns(self, transactions):
        vel = compute_velocity_features(transactions)
        expected = {"txn_count_1h", "txn_count_24h", "txn_sum_1h",
                    "txn_sum_24h", "txn_rate_1h"}
        assert expected.issubset(set(vel.columns))

    def test_counts_non_negative(self, transactions):
        vel = compute_velocity_features(transactions)
        assert (vel["txn_count_1h"] >= 0).all()
        assert (vel["txn_count_24h"] >= 0).all()

    def test_24h_gte_1h(self, transactions):
        """24-hour count should always be >= 1-hour count."""
        vel = compute_velocity_features(transactions)
        assert (vel["txn_count_24h"] >= vel["txn_count_1h"]).all()

    def test_no_nulls(self, transactions):
        vel = compute_velocity_features(transactions)
        assert vel.isnull().sum().sum() == 0


# ═══════════════════════════════════════════════════════════════════════════
# AMOUNT TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestAmountFeatures:
    """Tests for compute_amount_features()."""

    def test_output_shape(self, transactions):
        amt = compute_amount_features(transactions)
        assert amt.shape[0] == transactions.shape[0]

    def test_required_columns(self, transactions):
        amt = compute_amount_features(transactions)
        expected = {"amount_log", "customer_mean_amount", "customer_std_amount",
                    "amount_zscore", "amount_to_mean_ratio", "is_high_amount"}
        assert expected.issubset(set(amt.columns))

    def test_log_amount_positive(self, transactions):
        amt = compute_amount_features(transactions)
        assert (amt["amount_log"] >= 0).all()

    def test_zscore_has_variance(self, transactions):
        """Z-scores should not all be identical."""
        amt = compute_amount_features(transactions)
        assert amt["amount_zscore"].std() > 0

    def test_high_amount_is_binary(self, transactions):
        amt = compute_amount_features(transactions)
        assert set(amt["is_high_amount"].unique()).issubset({0, 1})

    def test_no_infinities(self, transactions):
        amt = compute_amount_features(transactions)
        numeric = amt.select_dtypes(include=["number"])
        assert np.isinf(numeric.values).sum() == 0


# ═══════════════════════════════════════════════════════════════════════════
# TEMPORAL TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestTemporalFeatures:
    """Tests for compute_temporal_features()."""

    def test_output_shape(self, transactions):
        temp = compute_temporal_features(transactions)
        assert temp.shape[0] == transactions.shape[0]

    def test_hour_range(self, transactions):
        temp = compute_temporal_features(transactions)
        assert temp["txn_hour"].min() >= 0
        assert temp["txn_hour"].max() <= 23

    def test_day_of_week_range(self, transactions):
        temp = compute_temporal_features(transactions)
        assert temp["txn_day_of_week"].min() >= 0
        assert temp["txn_day_of_week"].max() <= 6

    def test_binary_flags(self, transactions):
        temp = compute_temporal_features(transactions)
        assert set(temp["is_weekend"].unique()).issubset({0, 1})
        assert set(temp["is_late_night"].unique()).issubset({0, 1})
        assert set(temp["is_rapid_succession"].unique()).issubset({0, 1})

    def test_no_nulls(self, transactions):
        temp = compute_temporal_features(transactions)
        assert temp.isnull().sum().sum() == 0


# ═══════════════════════════════════════════════════════════════════════════
# DEVICE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestDeviceFeatures:
    """Tests for compute_device_features()."""

    def test_output_shape(self, transactions):
        dev = compute_device_features(transactions)
        assert dev.shape[0] == transactions.shape[0]

    def test_device_count_positive(self, transactions):
        dev = compute_device_features(transactions)
        assert (dev["device_txn_count"] >= 1).all()
        assert (dev["customer_device_count"] >= 1).all()

    def test_frequency_ratio_range(self, transactions):
        dev = compute_device_features(transactions)
        assert (dev["device_frequency_ratio"] >= 0).all()
        assert (dev["device_frequency_ratio"] <= 1).all()

    def test_rare_device_is_binary(self, transactions):
        dev = compute_device_features(transactions)
        assert set(dev["is_rare_device"].unique()).issubset({0, 1})


# ═══════════════════════════════════════════════════════════════════════════
# GEO TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestGeoFeatures:
    """Tests for compute_geo_features()."""

    def test_output_shape(self, transactions):
        geo = compute_geo_features(transactions)
        assert geo.shape[0] == transactions.shape[0]

    def test_location_count_positive(self, transactions):
        geo = compute_geo_features(transactions)
        assert (geo["customer_location_count"] >= 1).all()

    def test_frequency_ratio_range(self, transactions):
        geo = compute_geo_features(transactions)
        assert (geo["location_frequency_ratio"] >= 0).all()
        assert (geo["location_frequency_ratio"] <= 1).all()

    def test_rare_location_is_binary(self, transactions):
        geo = compute_geo_features(transactions)
        assert set(geo["is_rare_location"].unique()).issubset({0, 1})

    def test_location_change_non_negative(self, transactions):
        geo = compute_geo_features(transactions)
        assert (geo["location_change_count"] >= 0).all()


# ═══════════════════════════════════════════════════════════════════════════
# FULL PIPELINE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestBuildFraudFeatures:
    """Tests for the main build_fraud_features() function."""

    def test_returns_dataframe(self, transactions):
        result = build_fraud_features(transactions)
        assert isinstance(result, pd.DataFrame)

    def test_preserves_row_count(self, transactions):
        result = build_fraud_features(transactions)
        assert result.shape[0] == transactions.shape[0]

    def test_ids_preserved(self, transactions):
        result = build_fraud_features(transactions)
        assert "transaction_id" in result.columns
        assert "customer_id" in result.columns

    def test_target_preserved(self, transactions):
        result = build_fraud_features(transactions)
        assert "is_fraud" in result.columns

    def test_no_raw_columns_leaked(self, transactions):
        """Raw input columns should NOT appear in the output."""
        result = build_fraud_features(transactions)
        raw_cols = {"timestamp", "merchant", "device_id", "location", "amount"}
        leaked = raw_cols & set(result.columns)
        assert len(leaked) == 0, f"Raw columns leaked: {leaked}"

    def test_no_leakage_columns(self, transactions):
        result = build_fraud_features(transactions)
        assert "fraud_risk_score" not in result.columns

    def test_no_nulls(self, transactions):
        result = build_fraud_features(transactions)
        feature_cols = [c for c in result.columns
                        if c not in ("transaction_id", "customer_id", "is_fraud")]
        assert result[feature_cols].isnull().sum().sum() == 0

    def test_no_infinities(self, transactions):
        result = build_fraud_features(transactions)
        numeric = result.select_dtypes(include=["number"])
        assert np.isinf(numeric.values).sum() == 0

    def test_feature_count(self, transactions):
        """Should produce at least 20 engineered features."""
        result = build_fraud_features(transactions)
        feature_cols = [c for c in result.columns
                        if c not in ("transaction_id", "customer_id", "is_fraud")]
        assert len(feature_cols) >= 20

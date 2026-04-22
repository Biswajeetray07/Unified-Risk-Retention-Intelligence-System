# ============================================================================
# URRIS v3.5 — Tests for Synthetic Data Generator
# ============================================================================
# Validates shape, distributions, label rates, reproducibility, and schema.
# Uses small dataset sizes for fast test execution.
# ============================================================================

import numpy as np
import pandas as pd
import pytest

from src.data.generator import (
    generate_customers,
    generate_transactions,
    generate_behavior,
    generate_churn_labels,
    generate_fraud_labels,
    generate_all,
)


# ── Small sizes for fast tests ─────────────────────────────────────────────
TEST_CUSTOMERS = 500
TEST_TRANSACTIONS = 5_000
TEST_SEED = 42


# ═══════════════════════════════════════════════════════════════════════════
# CUSTOMER TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestGenerateCustomers:
    """Tests for customer generation."""

    def test_shape(self):
        df = generate_customers(n=TEST_CUSTOMERS, seed=TEST_SEED)
        assert df.shape[0] == TEST_CUSTOMERS
        assert "customer_id" in df.columns
        assert "tenure_days" in df.columns
        assert "monthly_charges" in df.columns

    def test_unique_ids(self):
        df = generate_customers(n=TEST_CUSTOMERS, seed=TEST_SEED)
        assert df["customer_id"].nunique() == TEST_CUSTOMERS

    def test_no_nulls(self):
        df = generate_customers(n=TEST_CUSTOMERS, seed=TEST_SEED)
        assert df.isnull().sum().sum() == 0

    def test_tenure_bounds(self):
        df = generate_customers(n=TEST_CUSTOMERS, seed=TEST_SEED)
        assert df["tenure_days"].min() >= 30
        assert df["tenure_days"].max() <= 2190

    def test_charges_positive(self):
        df = generate_customers(n=TEST_CUSTOMERS, seed=TEST_SEED)
        assert (df["monthly_charges"] > 0).all()
        assert (df["total_charges"] > 0).all()

    def test_contract_types_valid(self):
        df = generate_customers(n=TEST_CUSTOMERS, seed=TEST_SEED)
        valid = {"Month-to-month", "One year", "Two year"}
        assert set(df["contract_type"].unique()).issubset(valid)

    def test_reproducibility(self):
        df1 = generate_customers(n=100, seed=99)
        df2 = generate_customers(n=100, seed=99)
        pd.testing.assert_frame_equal(df1, df2)


# ═══════════════════════════════════════════════════════════════════════════
# TRANSACTION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestGenerateTransactions:
    """Tests for transaction generation."""

    @pytest.fixture
    def customers(self):
        return generate_customers(n=TEST_CUSTOMERS, seed=TEST_SEED)

    def test_shape(self, customers):
        df = generate_transactions(customers, n=TEST_TRANSACTIONS, seed=TEST_SEED)
        assert df.shape[0] == TEST_TRANSACTIONS

    def test_required_columns(self, customers):
        df = generate_transactions(customers, n=TEST_TRANSACTIONS, seed=TEST_SEED)
        expected = {
            "transaction_id", "customer_id", "amount", "timestamp",
            "merchant", "device_id", "location", "is_new_device", "is_geo_mismatch",
        }
        assert expected.issubset(set(df.columns))

    def test_unique_txn_ids(self, customers):
        df = generate_transactions(customers, n=TEST_TRANSACTIONS, seed=TEST_SEED)
        assert df["transaction_id"].nunique() == TEST_TRANSACTIONS

    def test_all_customers_referenced(self, customers):
        """All transaction customer_ids should exist in the customer table."""
        df = generate_transactions(customers, n=TEST_TRANSACTIONS, seed=TEST_SEED)
        valid_ids = set(customers["customer_id"])
        assert set(df["customer_id"].unique()).issubset(valid_ids)

    def test_amount_positive(self, customers):
        df = generate_transactions(customers, n=TEST_TRANSACTIONS, seed=TEST_SEED)
        assert (df["amount"] > 0).all()

    def test_new_device_rate(self, customers):
        """~5% of transactions should use a new device."""
        df = generate_transactions(customers, n=TEST_TRANSACTIONS, seed=TEST_SEED)
        rate = df["is_new_device"].mean()
        assert 0.02 < rate < 0.10  # generous bounds for stochastic test

    def test_geo_mismatch_rate(self, customers):
        """~3% of transactions should have geo mismatch."""
        df = generate_transactions(customers, n=TEST_TRANSACTIONS, seed=TEST_SEED)
        rate = df["is_geo_mismatch"].mean()
        assert 0.01 < rate < 0.07


# ═══════════════════════════════════════════════════════════════════════════
# BEHAVIOR TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestGenerateBehavior:
    """Tests for behavior/event generation."""

    @pytest.fixture
    def customers(self):
        return generate_customers(n=TEST_CUSTOMERS, seed=TEST_SEED)

    def test_shape(self, customers):
        df = generate_behavior(customers, seed=TEST_SEED)
        assert df.shape[0] == TEST_CUSTOMERS

    def test_required_columns(self, customers):
        df = generate_behavior(customers, seed=TEST_SEED)
        expected = {
            "customer_id", "login_count_30d", "session_duration_mins",
            "last_login_days", "support_tickets_90d", "pages_viewed_30d",
        }
        assert expected.issubset(set(df.columns))

    def test_no_nulls(self, customers):
        df = generate_behavior(customers, seed=TEST_SEED)
        assert df.isnull().sum().sum() == 0

    def test_login_bounds(self, customers):
        df = generate_behavior(customers, seed=TEST_SEED)
        assert df["login_count_30d"].min() >= 0
        assert df["login_count_30d"].max() <= 60

    def test_last_login_bounds(self, customers):
        df = generate_behavior(customers, seed=TEST_SEED)
        assert df["last_login_days"].min() >= 0
        assert df["last_login_days"].max() <= 180


# ═══════════════════════════════════════════════════════════════════════════
# CHURN LABEL TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestChurnLabels:
    """Tests for churn label generation."""

    @pytest.fixture
    def data(self):
        customers = generate_customers(n=TEST_CUSTOMERS, seed=TEST_SEED)
        behavior = generate_behavior(customers, seed=TEST_SEED)
        return customers, behavior

    def test_churn_rate_near_target(self, data):
        """Churn rate should be approximately 15%."""
        customers, behavior = data
        labels = generate_churn_labels(customers, behavior, target_rate=0.15, seed=TEST_SEED)
        rate = labels["churn"].mean()
        assert 0.10 < rate < 0.20  # within 5pp tolerance

    def test_binary_labels(self, data):
        customers, behavior = data
        labels = generate_churn_labels(customers, behavior, seed=TEST_SEED)
        assert set(labels["churn"].unique()).issubset({0, 1})

    def test_risk_score_range(self, data):
        customers, behavior = data
        labels = generate_churn_labels(customers, behavior, seed=TEST_SEED)
        assert labels["churn_risk_score"].min() >= 0
        assert labels["churn_risk_score"].max() <= 1

    def test_all_customers_labeled(self, data):
        customers, behavior = data
        labels = generate_churn_labels(customers, behavior, seed=TEST_SEED)
        assert len(labels) == len(customers)


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD LABEL TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFraudLabels:
    """Tests for fraud label generation."""

    @pytest.fixture
    def transactions(self):
        customers = generate_customers(n=TEST_CUSTOMERS, seed=TEST_SEED)
        return generate_transactions(customers, n=TEST_TRANSACTIONS, seed=TEST_SEED)

    def test_fraud_rate_near_target(self, transactions):
        """Fraud rate should be approximately 0.5%."""
        labels = generate_fraud_labels(transactions, target_rate=0.005, seed=TEST_SEED)
        rate = labels["is_fraud"].mean()
        assert 0.001 < rate < 0.015  # within tolerance

    def test_binary_labels(self, transactions):
        labels = generate_fraud_labels(transactions, seed=TEST_SEED)
        assert set(labels["is_fraud"].unique()).issubset({0, 1})

    def test_all_transactions_labeled(self, transactions):
        labels = generate_fraud_labels(transactions, seed=TEST_SEED)
        assert len(labels) == len(transactions)


# ═══════════════════════════════════════════════════════════════════════════
# FULL PIPELINE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestGenerateAll:
    """Tests for the full generate_all() pipeline."""

    def test_returns_all_datasets(self):
        result = generate_all(
            n_customers=100, n_transactions=1_000, seed=TEST_SEED
        )
        assert "customers" in result
        assert "transactions" in result
        assert "behavior" in result
        assert "churn_labels" in result
        assert "fraud_labels" in result

    def test_customers_have_labels(self):
        result = generate_all(
            n_customers=100, n_transactions=1_000, seed=TEST_SEED
        )
        assert "churn" in result["customers"].columns
        assert "login_count_30d" in result["customers"].columns

    def test_transactions_have_labels(self):
        result = generate_all(
            n_customers=100, n_transactions=1_000, seed=TEST_SEED
        )
        assert "is_fraud" in result["transactions"].columns

    def test_no_nulls_anywhere(self):
        result = generate_all(
            n_customers=100, n_transactions=1_000, seed=TEST_SEED
        )
        for name, df in result.items():
            assert df.isnull().sum().sum() == 0, f"Nulls found in {name}"

    def test_reproducibility(self):
        r1 = generate_all(n_customers=50, n_transactions=500, seed=123)
        r2 = generate_all(n_customers=50, n_transactions=500, seed=123)
        pd.testing.assert_frame_equal(r1["customers"], r2["customers"])
        pd.testing.assert_frame_equal(r1["transactions"], r2["transactions"])

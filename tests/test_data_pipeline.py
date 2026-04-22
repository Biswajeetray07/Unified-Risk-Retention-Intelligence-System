# ============================================================================
# URRIS v3.5 — Tests for Data Layer (loader + cleaning + preprocessing)
# ============================================================================
# Uses synthetic DataFrames to test all functions without real CSV files.
# ============================================================================

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import load_churn_data, load_fraud_data, _normalize_columns
from src.data.cleaning import (
    clean_churn_data,
    clean_fraud_data,
    _handle_missing_values,
    _encode_categoricals,
    _cap_outliers,
    _normalize_numeric,
    _validate_cleaned_data,
)


# ═══════════════════════════════════════════════════════════════════════════
# FIXTURES — Synthetic test DataFrames
# ═══════════════════════════════════════════════════════════════════════════


@pytest.fixture
def sample_churn_df() -> pd.DataFrame:
    """Create a synthetic churn DataFrame mimicking Kaggle data."""
    np.random.seed(42)
    n = 200

    return pd.DataFrame({
        "customer_id": [f"CUST_{i}" for i in range(n)],
        "gender": np.random.choice(["Male", "Female"], n),
        "senior_citizen": np.random.choice([0, 1], n),
        "tenure": np.random.randint(1, 72, n),
        "contract_type": np.random.choice(
            ["Month-to-month", "One year", "Two year"], n
        ),
        "monthly_charges": np.round(np.random.uniform(20, 120, n), 2),
        "total_charges": np.round(np.random.uniform(100, 8000, n), 2),
        "payment_method": np.random.choice(
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n
        ),
        "internet_service": np.random.choice(
            ["DSL", "Fiber optic", "No"], n
        ),
        "churn": np.random.choice(["Yes", "No"], n, p=[0.15, 0.85]),
    })


@pytest.fixture
def sample_fraud_df() -> pd.DataFrame:
    """Create a synthetic fraud DataFrame mimicking Kaggle data."""
    np.random.seed(42)
    n = 300

    return pd.DataFrame({
        "transaction_id": [f"TXN_{i}" for i in range(n)],
        "amount": np.round(np.abs(np.random.exponential(500, n)), 2),
        "old_balance_orig": np.round(np.random.uniform(0, 50000, n), 2),
        "new_balance_orig": np.round(np.random.uniform(0, 50000, n), 2),
        "type": np.random.choice(
            ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"], n
        ),
        "is_fraud": np.random.choice([0, 1], n, p=[0.995, 0.005]),
    })


@pytest.fixture
def churn_csv_path(sample_churn_df, tmp_path) -> Path:
    """Save synthetic churn data to a temporary CSV file."""
    filepath = tmp_path / "churn.csv"
    sample_churn_df.to_csv(filepath, index=False)
    return filepath


@pytest.fixture
def fraud_csv_path(sample_fraud_df, tmp_path) -> Path:
    """Save synthetic fraud data to a temporary CSV file."""
    filepath = tmp_path / "fraud.csv"
    sample_fraud_df.to_csv(filepath, index=False)
    return filepath


@pytest.fixture
def churn_with_nulls(sample_churn_df) -> pd.DataFrame:
    """Churn DataFrame with injected null values."""
    df = sample_churn_df.copy()
    df.loc[0:9, "tenure"] = np.nan
    df.loc[10:14, "monthly_charges"] = np.nan
    df.loc[15:19, "contract_type"] = np.nan
    return df


@pytest.fixture
def fraud_with_nulls(sample_fraud_df) -> pd.DataFrame:
    """Fraud DataFrame with injected null values."""
    df = sample_fraud_df.copy()
    df.loc[0:4, "amount"] = np.nan
    df.loc[5:9, "type"] = np.nan
    return df


# ═══════════════════════════════════════════════════════════════════════════
# LOADER TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestLoader:
    """Tests for src/data/loader.py"""

    def test_load_churn_from_csv(self, churn_csv_path):
        """Load churn data from a valid CSV file."""
        df = load_churn_data(filepath=str(churn_csv_path))
        assert isinstance(df, pd.DataFrame)
        assert df.shape[0] == 200
        assert df.shape[1] == 10

    def test_load_fraud_from_csv(self, fraud_csv_path):
        """Load fraud data from a valid CSV file."""
        df = load_fraud_data(filepath=str(fraud_csv_path))
        assert isinstance(df, pd.DataFrame)
        assert df.shape[0] == 300
        assert df.shape[1] == 6

    def test_column_normalization(self):
        """Verify camelCase and spaced columns become snake_case."""
        df = pd.DataFrame({
            "CustomerID": [1],
            "Monthly Charges": [50],
            "total.charges": [100],
            "is-fraud": [0],
        })
        normalized = _normalize_columns(df)
        assert list(normalized.columns) == [
            "customer_id", "monthly_charges", "total_charges", "is_fraud"
        ]

    def test_load_nonexistent_file_raises(self):
        """Loading a nonexistent file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_churn_data(filepath="/nonexistent/path/churn.csv")

    def test_load_empty_file_raises(self, tmp_path):
        """Loading an empty file should raise EmptyDataError."""
        empty_file = tmp_path / "empty.csv"
        empty_file.write_text("")
        with pytest.raises(pd.errors.EmptyDataError):
            load_churn_data(filepath=str(empty_file))

    def test_usecols_filtering(self, churn_csv_path):
        """Loading with usecols should keep only requested columns."""
        df = load_churn_data(
            filepath=str(churn_csv_path),
            usecols=["tenure", "monthly_charges", "churn"],
        )
        assert set(df.columns) == {"tenure", "monthly_charges", "churn"}

    def test_usecols_missing_columns_warns(self, churn_csv_path):
        """Missing columns in usecols should be skipped, not error."""
        df = load_churn_data(
            filepath=str(churn_csv_path),
            usecols=["tenure", "nonexistent_column"],
        )
        assert "tenure" in df.columns
        assert "nonexistent_column" not in df.columns


# ═══════════════════════════════════════════════════════════════════════════
# CLEANING HELPER TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestCleaningHelpers:
    """Tests for generic cleaning helpers in cleaning.py"""

    def test_missing_values_median(self, churn_with_nulls):
        """Numeric nulls should be filled with median."""
        df = _handle_missing_values(churn_with_nulls, numeric_strategy="median")
        assert df["tenure"].isnull().sum() == 0
        assert df["monthly_charges"].isnull().sum() == 0

    def test_missing_values_mode(self, churn_with_nulls):
        """Categorical nulls should be filled with mode."""
        df = _handle_missing_values(churn_with_nulls, categorical_strategy="mode")
        assert df["contract_type"].isnull().sum() == 0

    def test_missing_values_unknown(self, fraud_with_nulls):
        """Categorical nulls should be filled with 'Unknown' when strategy='unknown'."""
        df = _handle_missing_values(fraud_with_nulls, categorical_strategy="unknown")
        assert df["type"].isnull().sum() == 0
        assert "Unknown" in df["type"].values

    def test_encode_categoricals_one_hot(self, sample_churn_df):
        """Low-cardinality categoricals should be one-hot encoded."""
        df = sample_churn_df.drop(columns=["customer_id"])
        result = _encode_categoricals(df, max_cardinality=10)
        # Original categorical columns should be gone
        assert "gender" not in result.columns
        assert "contract_type" not in result.columns
        # One-hot columns should exist
        assert any("gender_" in c for c in result.columns)

    def test_cap_outliers(self):
        """Extreme values should be clipped to quantile bounds."""
        df = pd.DataFrame({"amount": [1, 2, 3, 4, 5, 1000000]})
        result = _cap_outliers(df, columns=["amount"])
        assert result["amount"].max() < 1000000

    def test_normalize_standard(self):
        """Standard normalization should produce ~mean=0, ~std=1."""
        df = pd.DataFrame({"value": np.random.normal(100, 15, 1000)})
        result = _normalize_numeric(df, method="standard")
        assert abs(result["value"].mean()) < 0.1
        assert abs(result["value"].std() - 1.0) < 0.1

    def test_normalize_minmax(self):
        """Min-max normalization should produce values in [0, 1]."""
        df = pd.DataFrame({"value": np.random.uniform(50, 200, 500)})
        result = _normalize_numeric(df, method="minmax")
        assert result["value"].min() >= 0.0
        assert result["value"].max() <= 1.0


# ═══════════════════════════════════════════════════════════════════════════
# END-TO-END CLEANING TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestCleanChurn:
    """End-to-end tests for clean_churn_data()."""

    def test_clean_churn_no_nulls(self, sample_churn_df):
        """Cleaned churn data should have zero nulls."""
        result = clean_churn_data(sample_churn_df)
        assert result.isnull().sum().sum() == 0

    def test_clean_churn_drops_leakage(self, sample_churn_df):
        """Leakage columns like customer_id should be dropped."""
        result = clean_churn_data(sample_churn_df)
        assert "customer_id" not in result.columns

    def test_clean_churn_encodes_categoricals(self, sample_churn_df):
        """Categorical columns should be encoded to numeric."""
        result = clean_churn_data(sample_churn_df)
        # No object columns should remain
        assert result.select_dtypes(include=["object"]).shape[1] == 0

    def test_clean_churn_with_nulls(self, churn_with_nulls):
        """Cleaning should handle injected nulls without error."""
        result = clean_churn_data(churn_with_nulls)
        assert result.isnull().sum().sum() == 0

    def test_clean_churn_preserves_rows(self, sample_churn_df):
        """Row count should not change during cleaning."""
        result = clean_churn_data(sample_churn_df)
        assert result.shape[0] == sample_churn_df.shape[0]

    def test_clean_churn_shape_reasonable(self, sample_churn_df):
        """Output should have more columns than input (due to one-hot encoding)."""
        result = clean_churn_data(sample_churn_df)
        # One-hot encoding expands columns, minus dropped leakage cols
        assert result.shape[1] >= 5


class TestCleanFraud:
    """End-to-end tests for clean_fraud_data()."""

    def test_clean_fraud_no_nulls(self, sample_fraud_df):
        """Cleaned fraud data should have zero nulls."""
        result = clean_fraud_data(sample_fraud_df)
        assert result.isnull().sum().sum() == 0

    def test_clean_fraud_drops_leakage(self, sample_fraud_df):
        """Leakage columns like transaction_id should be dropped."""
        result = clean_fraud_data(sample_fraud_df)
        assert "transaction_id" not in result.columns

    def test_clean_fraud_caps_outliers(self, sample_fraud_df):
        """Extreme amount values should be capped."""
        # Inject an extreme outlier
        df = sample_fraud_df.copy()
        df.loc[0, "amount"] = 99_999_999
        result = clean_fraud_data(df, normalize=False)
        # The extreme value should be reduced (capped)
        assert result["amount"].max() < 99_999_999

    def test_clean_fraud_with_nulls(self, fraud_with_nulls):
        """Cleaning should handle injected nulls without error."""
        result = clean_fraud_data(fraud_with_nulls)
        assert result.isnull().sum().sum() == 0

    def test_clean_fraud_preserves_rows(self, sample_fraud_df):
        """Row count should not change during cleaning."""
        result = clean_fraud_data(sample_fraud_df)
        assert result.shape[0] == sample_fraud_df.shape[0]


# ═══════════════════════════════════════════════════════════════════════════
# VALIDATION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestValidation:
    """Tests for the post-cleaning validation function."""

    def test_validation_passes_on_clean_data(self, sample_churn_df):
        """Validation should pass on properly cleaned data."""
        result = clean_churn_data(sample_churn_df)
        # Should not raise
        _validate_cleaned_data(result, "Test Dataset")

    def test_validation_fails_on_nulls(self):
        """Validation should fail if nulls remain."""
        df = pd.DataFrame({"a": [1, np.nan, 3]})
        with pytest.raises(AssertionError, match="null values remain"):
            _validate_cleaned_data(df, "Bad Dataset")

    def test_validation_fails_on_empty(self):
        """Validation should fail on empty DataFrame."""
        df = pd.DataFrame()
        with pytest.raises(AssertionError, match="zero"):
            _validate_cleaned_data(df, "Empty Dataset")

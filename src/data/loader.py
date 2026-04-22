# ============================================================================
# URRIS v3.5 — Data Loader
# ============================================================================
# Loads raw Kaggle datasets (churn + fraud) from CSV files.
# Column names normalized on load. Summary stats logged automatically.
# ============================================================================

from pathlib import Path
from typing import Optional
import re

import pandas as pd
from loguru import logger

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
EXTERNAL_DATA_DIR = PROJECT_ROOT / "data" / "external"


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to lowercase_with_underscores."""
    normalized = []
    for col in df.columns:
        name = str(col).strip()
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
        name = re.sub(r"[\s\-\.]+", "_", name)
        name = name.lower()
        name = re.sub(r"_+", "_", name).strip("_")
        normalized.append(name)
    df.columns = normalized
    return df


def _log_summary(df: pd.DataFrame, name: str) -> None:
    """Log shape, dtypes, nulls, and memory for a loaded DataFrame."""
    null_count = df.isnull().sum().sum()
    null_pct = (null_count / df.size) * 100 if df.size > 0 else 0
    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    dtype_str = ", ".join(f"{v}x {k}" for k, v in df.dtypes.value_counts().to_dict().items())

    logger.info(f"{'─' * 60}")
    logger.info(f"📋 Dataset: {name}")
    logger.info(f"   Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")
    logger.info(f"   Dtypes: {dtype_str}")
    logger.info(f"   Missing: {null_count:,} cells ({null_pct:.2f}%)")
    logger.info(f"   Memory: {mem_mb:.2f} MB")
    logger.info(f"{'─' * 60}")


def _load_csv(
    filepath: Path,
    dataset_name: str,
    usecols: Optional[list[str]] = None,
    dtype_overrides: Optional[dict] = None,
    parse_dates: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Generic CSV loader with validation, normalization, and logging.

    Args:
        filepath: Path to the CSV file.
        dataset_name: Human-readable name for logging.
        usecols: Optional columns to keep (applied after normalization).
        dtype_overrides: Optional {column: dtype} for explicit casting.
        parse_dates: Optional columns to parse as datetime.

    Returns:
        Loaded and column-normalized DataFrame.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        pd.errors.EmptyDataError: If the CSV file is empty.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        logger.error(f"File not found: {filepath}")
        raise FileNotFoundError(f"Dataset file not found: {filepath}")

    if filepath.stat().st_size == 0:
        logger.error(f"File is empty: {filepath}")
        raise pd.errors.EmptyDataError(f"Dataset file is empty: {filepath}")

    logger.info(f"Loading {dataset_name} from: {filepath}")

    df = pd.read_csv(filepath, dtype=dtype_overrides, parse_dates=parse_dates, low_memory=False)
    df = _normalize_columns(df)

    # Filter columns if requested (post-normalization)
    if usecols is not None:
        available = [c for c in usecols if c in df.columns]
        missing = [c for c in usecols if c not in df.columns]
        if missing:
            logger.warning(f"Requested columns not found (skipped): {missing}")
        df = df[available]

    _log_summary(df, dataset_name)
    return df


# ── Public API: Synthetic / Raw CSV ────────────────────────────────────────


def load_churn_data(
    filepath: Optional[str] = None,
    usecols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Load the customer churn dataset from CSV.

    Args:
        filepath: Path to churn CSV. Defaults to data/raw/churn.csv.
        usecols: Optional column names to keep (after normalization).

    Returns:
        Raw churn DataFrame with normalized column names.
    """
    if filepath is None:
        filepath = DEFAULT_DATA_DIR / "churn.csv"
    return _load_csv(filepath=Path(filepath), dataset_name="Churn Dataset", usecols=usecols)


def load_fraud_data(
    filepath: Optional[str] = None,
    usecols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Load the transaction fraud dataset from CSV.

    Args:
        filepath: Path to fraud CSV. Defaults to data/raw/fraud.csv.
        usecols: Optional column names to keep (after normalization).

    Returns:
        Raw fraud DataFrame with normalized column names.
    """
    if filepath is None:
        filepath = DEFAULT_DATA_DIR / "fraud.csv"
    return _load_csv(filepath=Path(filepath), dataset_name="Fraud Dataset", usecols=usecols)


# ═══════════════════════════════════════════════════════════════════════════
# KAGGLE DATASET LOADERS
# ═══════════════════════════════════════════════════════════════════════════
# These functions load the real-world Kaggle datasets from data/external/
# and normalize them into the schema the URRIS pipeline expects.
#
# Datasets:
#   1. Telco_customer_churn.xlsx  → Churn prediction
#   2. creditcard.csv             → Fraud detection
# ═══════════════════════════════════════════════════════════════════════════


def load_kaggle_churn(
    filepath: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load the IBM Telco Customer Churn dataset (Excel) from data/external/.

    Transformations applied:
        - Reads .xlsx file
        - Normalizes column names (CamelCase → snake_case)
        - Renames columns to match URRIS schema:
            customerID → customer_id
            tenure → tenure_days (× 30, converting months to days)
            MonthlyCharges → monthly_charges
            TotalCharges → total_charges (with string→float fix)
            Contract → contract_type
            Churn → churn (Yes/No → 1/0)
        - Adds synthetic behavior columns with defaults
          so the feature pipeline can run without modification

    Args:
        filepath: Path to the .xlsx file. Defaults to
                  data/external/Telco_customer_churn.xlsx.

    Returns:
        DataFrame with URRIS-compatible column names and types.

    Raises:
        FileNotFoundError: If the Excel file does not exist.
    """
    if filepath is None:
        filepath = EXTERNAL_DATA_DIR / "Telco_customer_churn.xlsx"

    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Kaggle churn dataset not found: {filepath}")

    logger.info(f"Loading Kaggle Telco Churn from: {filepath}")

    # Read Excel
    df = pd.read_excel(filepath, engine="openpyxl")
    _log_summary(df, "Kaggle Telco Churn (raw)")

    # ── Normalize column names ─────────────────────────────────────────
    df = _normalize_columns(df)

    # ── Rename to URRIS schema ─────────────────────────────────────────
    rename_map = {
        "customer_id": "customer_id",
        "tenure_months": "tenure_days",  # Will convert to days later
        "monthly_charges": "monthly_charges",
        "total_charges": "total_charges",
        "contract": "contract_type",
        "churn_value": "churn",          # 1/0 column in Kaggle Excel
    }
    # Apply renames (only for columns that exist)
    existing_renames = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=existing_renames)

    # ── Fix TotalCharges: some rows are blank strings ──────────────────
    if "total_charges" in df.columns:
        df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
        n_fixed = df["total_charges"].isna().sum()
        if n_fixed > 0:
            # tenure_days still holds months at this stage
            df["total_charges"] = df["total_charges"].fillna(
                df["monthly_charges"] * df["tenure_days"]
            )
            logger.info(f"   Fixed {n_fixed} blank TotalCharges values")

    # ── Convert tenure from months → days ──────────────────────────────
    if "tenure_days" in df.columns:
        df["tenure_days"] = (df["tenure_days"] * 30).astype(int)
        logger.info(f"   Converted tenure months → days (×30)")

    # ── Encode target: Yes/No → 1/0 ───────────────────────────────────
    if "churn" in df.columns:
        df["churn"] = df["churn"].map({"Yes": 1, "No": 0, 1: 1, 0: 0}).fillna(0).astype(int)
        logger.info(f"   Churn rate: {df['churn'].mean():.2%}")

    # ── Standardize contract_type values ───────────────────────────────
    if "contract_type" in df.columns:
        contract_map = {
            "month_to_month": "Month-to-month",
            "month-to-month": "Month-to-month",
            "one_year": "One year",
            "one year": "One year",
            "two_year": "Two year",
            "two year": "Two year",
        }
        df["contract_type"] = df["contract_type"].str.strip().str.lower().map(
            contract_map
        ).fillna("Month-to-month")

    # ── Generate synthetic behavior columns ────────────────────────────
    # The Telco dataset doesn't have login/session data, so we derive
    # reasonable proxies from the available features.
    rng = np.random.default_rng(42)
    n = len(df)

    # Proxy: active customers (short last_login, high logins) vs inactive
    # Use tenure and churn as signals
    tenure_norm = df["tenure_days"].values / max(df["tenure_days"].max(), 1)

    # Churned customers → fewer logins, longer last_login
    is_churned = df["churn"].values if "churn" in df.columns else np.zeros(n)

    df["login_count_30d"] = np.where(
        is_churned,
        rng.poisson(lam=4, size=n),      # churners: low login count
        rng.poisson(lam=15, size=n),      # retainers: higher login count
    ).clip(0, 60)

    df["session_duration_mins"] = np.where(
        is_churned,
        rng.gamma(2, 3, size=n),          # churners: shorter sessions
        rng.gamma(4, 5, size=n),          # retainers: longer sessions
    ).clip(0.5, 120).round(1)

    df["last_login_days"] = np.where(
        is_churned,
        rng.exponential(40, size=n),      # churners: longer since last login
        rng.exponential(8, size=n),       # retainers: recent logins
    ).clip(0, 180).astype(int)

    df["support_tickets_90d"] = rng.poisson(lam=1.5, size=n)
    df["pages_viewed_30d"] = (
        df["login_count_30d"] * rng.uniform(3, 8, size=n)
    ).clip(0, 500).astype(int)

    # ── Add signup_date (synthetic, derived from tenure) ───────────────
    ref_date = pd.Timestamp("2024-12-31")
    df["signup_date"] = ref_date - pd.to_timedelta(df["tenure_days"], unit="D")

    # ── Add churn_risk_score placeholder (will be dropped by pipeline) ─
    df["churn_risk_score"] = 0.0

    _log_summary(df, "Kaggle Telco Churn (processed)")
    logger.info(f"   ✅ Kaggle churn loaded: {df.shape}")
    return df


def load_kaggle_fraud(
    filepath: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load the Kaggle Credit Card Fraud Detection dataset from data/external/.

    The original dataset has PCA-transformed features (V1-V28), Amount, Time,
    and Class. This function transforms it into the URRIS fraud schema by:
        - Renaming Class → is_fraud
        - Deriving timestamp from Time (seconds from epoch)
        - Using Amount directly as amount
        - Generating synthetic customer_id, transaction_id, device_id,
          location, merchant columns for the feature pipeline
        - Generating is_new_device and is_geo_mismatch signals

    This allows the full fraud feature pipeline (velocity, device, geo,
    temporal, amount features) to run on real-world fraud data.

    Args:
        filepath: Path to creditcard.csv. Defaults to
                  data/external/creditcard.csv.

    Returns:
        DataFrame with URRIS-compatible fraud schema.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    if filepath is None:
        filepath = EXTERNAL_DATA_DIR / "creditcard.csv"

    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Kaggle fraud dataset not found: {filepath}")

    logger.info(f"Loading Kaggle Credit Card Fraud from: {filepath}")

    df = pd.read_csv(filepath, low_memory=False)
    _log_summary(df, "Kaggle Credit Card Fraud (raw)")

    df = _normalize_columns(df)

    # ── Rename target: class → is_fraud ────────────────────────────────
    if "class" in df.columns:
        df = df.rename(columns={"class": "is_fraud"})
    logger.info(f"   Fraud rate: {df['is_fraud'].mean():.4%}")

    # ── Rename amount column ───────────────────────────────────────────
    # Column is already 'amount' after normalization

    # ── Generate transaction IDs ───────────────────────────────────────
    n = len(df)
    df["transaction_id"] = [f"KGL_{i:08d}" for i in range(1, n + 1)]

    # ── Derive timestamp from Time column ──────────────────────────────
    # Time = seconds elapsed from the first transaction in the dataset
    base_ts = pd.Timestamp("2024-09-01")
    if "time" in df.columns:
        df["timestamp"] = base_ts + pd.to_timedelta(df["time"], unit="s")
        df = df.drop(columns=["time"])
    else:
        df["timestamp"] = base_ts

    # ── Generate synthetic customer IDs ────────────────────────────────
    # Group by amount patterns to create pseudo-customers (~1000 customers)
    rng = np.random.default_rng(42)
    n_customers = min(1000, n // 50)
    customer_ids = [f"CUST_{i:06d}" for i in range(1, n_customers + 1)]
    df["customer_id"] = rng.choice(customer_ids, size=n)

    # ── Generate synthetic device / location / merchant columns ────────
    devices = [
        "iPhone_14", "iPhone_15", "Samsung_S23", "Samsung_S24",
        "Pixel_7", "Pixel_8", "iPad_Pro", "MacBook",
        "Windows_PC", "Android_Tablet", "Chrome_OS",
    ]
    locations = [
        "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
        "Philadelphia", "San Antonio", "San Diego", "Dallas", "Austin",
        "Miami", "Atlanta", "Denver", "Seattle", "Boston",
    ]
    merchants = [
        "Amazon", "Walmart", "Target", "BestBuy", "Costco",
        "Starbucks", "McDonalds", "Uber", "Netflix", "Spotify",
        "Apple", "Google", "Shell", "Chevron", "HomeDepot",
    ]

    df["device_id"] = rng.choice(devices, size=n)
    df["location"] = rng.choice(locations, size=n)
    df["merchant"] = rng.choice(merchants, size=n)

    # ── is_new_device: correlate with fraud label for realism ──────────
    # Fraudulent transactions are more likely on new devices
    is_fraud_arr = df["is_fraud"].values
    base_new_device = rng.random(size=n) < 0.05  # 5% baseline
    fraud_new_device = rng.random(size=n) < 0.30  # 30% for fraud
    df["is_new_device"] = np.where(
        is_fraud_arr, fraud_new_device, base_new_device
    ).astype(int)

    # ── is_geo_mismatch: correlate with fraud label ────────────────────
    base_geo = rng.random(size=n) < 0.03          # 3% baseline
    fraud_geo = rng.random(size=n) < 0.25         # 25% for fraud
    df["is_geo_mismatch"] = np.where(
        is_fraud_arr, fraud_geo, base_geo
    ).astype(int)

    # ── Add fraud_risk_score placeholder (dropped by pipeline) ─────────
    df["fraud_risk_score"] = 0.0

    _log_summary(df, "Kaggle Credit Card Fraud (processed)")
    logger.info(f"   ✅ Kaggle fraud loaded: {df.shape}")
    return df


# ── Example Usage ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("URRIS v3.5 — Data Loader Test")
    print("=" * 60)

    try:
        churn_df = load_churn_data()
        print(f"\n✅ Churn loaded: {churn_df.shape}")
        print(f"   Columns: {list(churn_df.columns[:10])}")
    except FileNotFoundError:
        print("\n⚠️  churn.csv not found — place it in data/raw/")

    try:
        fraud_df = load_fraud_data()
        print(f"\n✅ Fraud loaded: {fraud_df.shape}")
        print(f"   Columns: {list(fraud_df.columns[:10])}")
    except FileNotFoundError:
        print("\n⚠️  fraud.csv not found — place it in data/raw/")

    print("\n" + "=" * 60)
    print("Testing Kaggle Loaders")
    print("=" * 60)

    try:
        kaggle_churn = load_kaggle_churn()
        print(f"\n✅ Kaggle churn loaded: {kaggle_churn.shape}")
        print(f"   Columns: {list(kaggle_churn.columns[:15])}")
        print(f"   Churn rate: {kaggle_churn['churn'].mean():.2%}")
    except FileNotFoundError as e:
        print(f"\n⚠️  {e}")

    try:
        kaggle_fraud = load_kaggle_fraud()
        print(f"\n✅ Kaggle fraud loaded: {kaggle_fraud.shape}")
        print(f"   Columns: {list(kaggle_fraud.columns[:15])}")
        print(f"   Fraud rate: {kaggle_fraud['is_fraud'].mean():.4%}")
    except FileNotFoundError as e:
        print(f"\n⚠️  {e}")

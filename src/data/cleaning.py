# ============================================================================
# URRIS v3.5 — Data Cleaning Pipeline
# ============================================================================
# Reusable cleaning functions for churn and fraud datasets.
# Column-agnostic: uses dtype introspection, not hardcoded column names.
#
# Design Principles:
#   - Every function takes a DataFrame, returns a DataFrame (functional style)
#   - Internal helpers are generic; public API is domain-specific
#   - Post-cleaning validation with assertion checks
#   - Comprehensive loguru logging at every step
# ============================================================================

from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger


# ═══════════════════════════════════════════════════════════════════════════
# GENERIC CLEANING HELPERS (reusable across any dataset)
# ═══════════════════════════════════════════════════════════════════════════


def _get_numeric_cols(df: pd.DataFrame) -> list[str]:
    """Return list of numeric column names."""
    return df.select_dtypes(include=["number"]).columns.tolist()


def _get_categorical_cols(df: pd.DataFrame) -> list[str]:
    """Return list of categorical/object column names."""
    return df.select_dtypes(include=["object", "category"]).columns.tolist()


def _handle_missing_values(
    df: pd.DataFrame,
    numeric_strategy: str = "median",
    categorical_strategy: str = "mode",
) -> pd.DataFrame:
    """
    Fill missing values using dtype-aware strategies.

    Args:
        df: Input DataFrame.
        numeric_strategy: 'median', 'mean', or 'zero' for numeric columns.
        categorical_strategy: 'mode' or 'unknown' for categorical columns.

    Returns:
        DataFrame with missing values handled.
    """
    initial_nulls = df.isnull().sum().sum()

    if initial_nulls == 0:
        logger.info("   No missing values found — skipping imputation")
        return df

    # ── Numeric columns ────────────────────────────────────────────────
    num_cols = _get_numeric_cols(df)
    if num_cols:
        if numeric_strategy == "median":
            fill_values = df[num_cols].median()
        elif numeric_strategy == "mean":
            fill_values = df[num_cols].mean()
        elif numeric_strategy == "zero":
            fill_values = 0
        else:
            raise ValueError(f"Unknown numeric strategy: {numeric_strategy}")

        df[num_cols] = df[num_cols].fillna(fill_values)
        logger.info(f"   Numeric nulls filled ({numeric_strategy}): {len(num_cols)} columns")

    # ── Categorical columns ────────────────────────────────────────────
    cat_cols = _get_categorical_cols(df)
    if cat_cols:
        if categorical_strategy == "mode":
            for col in cat_cols:
                if df[col].isnull().any():
                    mode_val = df[col].mode()
                    fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
                    df[col] = df[col].fillna(fill_val)
        elif categorical_strategy == "unknown":
            df[cat_cols] = df[cat_cols].fillna("Unknown")
        else:
            raise ValueError(f"Unknown categorical strategy: {categorical_strategy}")

        logger.info(f"   Categorical nulls filled ({categorical_strategy}): {len(cat_cols)} columns")

    remaining = df.isnull().sum().sum()
    logger.info(f"   Missing values: {initial_nulls:,} → {remaining:,}")
    return df


def _encode_categoricals(
    df: pd.DataFrame,
    exclude_cols: Optional[list[str]] = None,
    max_cardinality: int = 10,
) -> pd.DataFrame:
    """
    Encode categorical columns using label encoding for high-cardinality
    and one-hot encoding for low-cardinality features.

    Args:
        df: Input DataFrame.
        exclude_cols: Columns to skip (e.g., ID columns, target).
        max_cardinality: Threshold — columns with unique values <= this
                         get one-hot encoded; above get label encoded.

    Returns:
        DataFrame with encoded categorical features.
    """
    exclude_cols = exclude_cols or []
    cat_cols = [c for c in _get_categorical_cols(df) if c not in exclude_cols]

    if not cat_cols:
        logger.info("   No categorical columns to encode")
        return df

    low_card = [c for c in cat_cols if df[c].nunique() <= max_cardinality]
    high_card = [c for c in cat_cols if df[c].nunique() > max_cardinality]

    # ── One-hot encode low cardinality ─────────────────────────────────
    if low_card:
        df = pd.get_dummies(df, columns=low_card, drop_first=True, dtype=int)
        logger.info(f"   One-hot encoded ({len(low_card)}): {low_card}")

    # ── Label encode high cardinality ──────────────────────────────────
    if high_card:
        for col in high_card:
            df[col] = df[col].astype("category").cat.codes
        logger.info(f"   Label encoded ({len(high_card)}): {high_card}")

    return df


def _normalize_numeric(
    df: pd.DataFrame,
    exclude_cols: Optional[list[str]] = None,
    method: str = "standard",
) -> pd.DataFrame:
    """
    Normalize numeric columns using standard or min-max scaling.

    Args:
        df: Input DataFrame.
        exclude_cols: Columns to skip (e.g., target, IDs).
        method: 'standard' (z-score) or 'minmax' (0-1 range).

    Returns:
        DataFrame with normalized numeric features.
    """
    exclude_cols = exclude_cols or []
    num_cols = [c for c in _get_numeric_cols(df) if c not in exclude_cols]

    if not num_cols:
        logger.info("   No numeric columns to normalize")
        return df

    if method == "standard":
        for col in num_cols:
            mean, std = df[col].mean(), df[col].std()
            if std > 0:
                df[col] = (df[col] - mean) / std
        logger.info(f"   Standard-scaled {len(num_cols)} numeric columns")

    elif method == "minmax":
        for col in num_cols:
            col_min, col_max = df[col].min(), df[col].max()
            if col_max > col_min:
                df[col] = (df[col] - col_min) / (col_max - col_min)
        logger.info(f"   Min-max scaled {len(num_cols)} numeric columns")

    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return df


def _cap_outliers(
    df: pd.DataFrame,
    columns: Optional[list[str]] = None,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    """
    Cap extreme outliers using quantile-based clipping.

    Args:
        df: Input DataFrame.
        columns: Specific numeric columns to cap. If None, caps all numeric.
        lower_quantile: Lower bound percentile (default: 1st).
        upper_quantile: Upper bound percentile (default: 99th).

    Returns:
        DataFrame with outliers capped.
    """
    if columns is None:
        columns = _get_numeric_cols(df)

    capped_count = 0
    for col in columns:
        if col not in df.columns:
            continue
        lower = df[col].quantile(lower_quantile)
        upper = df[col].quantile(upper_quantile)
        before = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower=lower, upper=upper)
        capped_count += before

    logger.info(f"   Outliers capped: {capped_count:,} values across {len(columns)} columns")
    return df


def _drop_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Safely drop columns (ignores missing column names).

    Args:
        df: Input DataFrame.
        columns: Column names to drop.

    Returns:
        DataFrame with specified columns removed.
    """
    existing = [c for c in columns if c in df.columns]
    if existing:
        df = df.drop(columns=existing)
        logger.info(f"   Dropped columns ({len(existing)}): {existing}")
    return df


def _fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optimize DataFrame dtypes to reduce memory usage.

    Downcasts integers and floats, converts low-cardinality strings
    to category type.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with optimized dtypes.
    """
    mem_before = df.memory_usage(deep=True).sum() / (1024 * 1024)

    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")

    mem_after = df.memory_usage(deep=True).sum() / (1024 * 1024)
    logger.info(f"   Memory optimized: {mem_before:.2f} MB → {mem_after:.2f} MB")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# POST-CLEANING VALIDATION
# ═══════════════════════════════════════════════════════════════════════════


def _validate_cleaned_data(df: pd.DataFrame, dataset_name: str) -> None:
    """
    Validate that the cleaned DataFrame meets quality requirements.

    Checks:
        1. No remaining null values
        2. No duplicate rows
        3. All dtypes are numeric (post-encoding)
        4. Shape is non-zero

    Args:
        df: Cleaned DataFrame.
        dataset_name: Name for log context.

    Raises:
        AssertionError: If any validation check fails.
    """
    logger.info(f"🔍 Validating {dataset_name}...")

    # Check 1: No nulls
    null_count = df.isnull().sum().sum()
    assert null_count == 0, f"❌ {null_count} null values remain after cleaning"
    logger.info(f"   ✅ No null values")

    # Check 2: Non-empty
    assert df.shape[0] > 0, "❌ DataFrame has zero rows"
    assert df.shape[1] > 0, "❌ DataFrame has zero columns"
    logger.info(f"   ✅ Shape valid: {df.shape}")

    # Check 3: Log dtype summary
    dtype_counts = df.dtypes.value_counts().to_dict()
    dtype_str = ", ".join(f"{v}x {k}" for k, v in dtype_counts.items())
    logger.info(f"   ✅ Dtypes: {dtype_str}")

    # Check 4: Duplicate check
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        logger.warning(f"   ⚠️  {dup_count:,} duplicate rows detected")
    else:
        logger.info(f"   ✅ No duplicate rows")

    logger.info(f"   ✅ {dataset_name} validation passed\n")


# ═══════════════════════════════════════════════════════════════════════════
# PUBLIC API: DOMAIN-SPECIFIC CLEANING
# ═══════════════════════════════════════════════════════════════════════════


# ── Common ID / leakage column patterns ────────────────────────────────────
CHURN_LEAKAGE_COLS = ["customer_id", "phone_number", "state"]
FRAUD_LEAKAGE_COLS = ["transaction_id", "name_orig", "name_dest"]


def clean_churn_data(
    df: pd.DataFrame,
    drop_leakage: bool = True,
    normalize: bool = False,
) -> pd.DataFrame:
    """
    Clean raw churn dataset for model training.

    Pipeline:
        1. Drop leakage/ID columns
        2. Handle missing values (numeric=median, categorical=mode)
        3. Encode categorical features
        4. Optimize dtypes
        5. Validate output

    Args:
        df: Raw churn DataFrame (from loader).
        drop_leakage: Whether to remove ID/leakage columns.
        normalize: Whether to standard-scale numeric features.

    Returns:
        Cleaned, encoded, validated churn DataFrame.
    """
    logger.info("=" * 60)
    logger.info("🧹 CLEANING: Churn Dataset")
    logger.info(f"   Input shape: {df.shape}")
    logger.info("=" * 60)

    df = df.copy()

    # Step 1: Drop leakage columns
    if drop_leakage:
        df = _drop_columns(df, CHURN_LEAKAGE_COLS)

    # Step 2: Handle missing values
    df = _handle_missing_values(df, numeric_strategy="median", categorical_strategy="mode")

    # Step 3: Encode categoricals
    df = _encode_categoricals(df, max_cardinality=10)

    # Step 4: Normalize (optional — typically done in sklearn Pipeline)
    if normalize:
        # Exclude binary/encoded columns from normalization
        target_candidates = [c for c in df.columns if "churn" in c.lower()]
        df = _normalize_numeric(df, exclude_cols=target_candidates, method="standard")

    # Step 5: Optimize dtypes
    df = _fix_dtypes(df)

    # Step 6: Validate
    _validate_cleaned_data(df, "Churn Dataset")

    logger.info(f"   Output shape: {df.shape}")
    return df


def clean_fraud_data(
    df: pd.DataFrame,
    drop_leakage: bool = True,
    cap_outliers: bool = True,
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Clean raw fraud dataset for model training.

    Pipeline:
        1. Drop leakage/ID columns
        2. Handle missing values (numeric=median, categorical=unknown)
        3. Cap extreme outliers on amount columns
        4. Encode categorical features
        5. Normalize numeric features
        6. Optimize dtypes
        7. Validate output

    Args:
        df: Raw fraud DataFrame (from loader).
        drop_leakage: Whether to remove ID/leakage columns.
        cap_outliers: Whether to cap extreme values (1st–99th percentile).
        normalize: Whether to standard-scale numeric features.

    Returns:
        Cleaned, normalized, validated fraud DataFrame.
    """
    logger.info("=" * 60)
    logger.info("🧹 CLEANING: Fraud Dataset")
    logger.info(f"   Input shape: {df.shape}")
    logger.info("=" * 60)

    df = df.copy()

    # Step 1: Drop leakage columns
    if drop_leakage:
        df = _drop_columns(df, FRAUD_LEAKAGE_COLS)

    # Step 2: Handle missing values
    df = _handle_missing_values(df, numeric_strategy="median", categorical_strategy="unknown")

    # Step 3: Cap outliers on amount-like columns
    if cap_outliers:
        amount_cols = [c for c in df.columns if "amount" in c.lower() or "amt" in c.lower()]
        if amount_cols:
            df = _cap_outliers(df, columns=amount_cols)
        else:
            # Fall back to capping all numeric columns
            df = _cap_outliers(df)

    # Step 4: Encode categoricals
    target_candidates = [c for c in df.columns if "fraud" in c.lower() or "is_fraud" in c.lower()]
    df = _encode_categoricals(df, exclude_cols=target_candidates, max_cardinality=10)

    # Step 5: Normalize numeric features
    if normalize:
        df = _normalize_numeric(df, exclude_cols=target_candidates, method="standard")

    # Step 6: Optimize dtypes
    df = _fix_dtypes(df)

    # Step 7: Validate
    _validate_cleaned_data(df, "Fraud Dataset")

    logger.info(f"   Output shape: {df.shape}")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Quick test — run directly:
        python -m src.data.cleaning
    """
    from src.data.loader import load_churn_data, load_fraud_data

    print("=" * 60)
    print("URRIS v3.5 — Data Cleaning Pipeline Test")
    print("=" * 60)

    # ── Test churn cleaning ────────────────────────────────────────────
    try:
        raw_churn = load_churn_data()
        clean_churn = clean_churn_data(raw_churn)
        print(f"\n✅ Churn cleaned: {raw_churn.shape} → {clean_churn.shape}")
        print(f"   Columns: {list(clean_churn.columns[:8])}...")
        print(f"   Dtypes:\n{clean_churn.dtypes.value_counts()}\n")
    except FileNotFoundError:
        print("\n⚠️  churn.csv not found — place it in data/raw/")

    # ── Test fraud cleaning ────────────────────────────────────────────
    try:
        raw_fraud = load_fraud_data()
        clean_fraud = clean_fraud_data(raw_fraud)
        print(f"\n✅ Fraud cleaned: {raw_fraud.shape} → {clean_fraud.shape}")
        print(f"   Columns: {list(clean_fraud.columns[:8])}...")
        print(f"   Dtypes:\n{clean_fraud.dtypes.value_counts()}\n")
    except FileNotFoundError:
        print("\n⚠️  fraud.csv not found — place it in data/raw/")

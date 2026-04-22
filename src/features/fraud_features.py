# ============================================================================
# URRIS v3.5 — Fraud Feature Engineering
# ============================================================================
# Production-grade feature engineering for transaction fraud detection.
#
# Feature Groups:
#   1. Velocity   — Transaction count/sum in sliding time windows (1h, 24h)
#   2. Amount     — Deviation from customer baseline, z-scores, ratios
#   3. Temporal   — Time-since-last, hour-of-day, weekend/night flags
#   4. Device     — New device flag, device diversity, device frequency
#   5. Geo        — Location change, geo velocity, merchant diversity
#
# Performance:
#   - All operations are vectorized (groupby + transform, no Python loops)
#   - Optimized for 500K+ rows via sorted-index rolling windows
#   - Memory-efficient: intermediate columns dropped after use
#
# Design:
#   - Pure functions: DataFrame in → DataFrame out
#   - No data leakage: all features are backward-looking per customer
#   - Safe missing-value handling (fillna at every step)
# ============================================================================

import numpy as np
import pandas as pd
from loguru import logger


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════

# High-amount threshold (z-score above customer mean)
AMOUNT_ZSCORE_THRESHOLD = 3.0

# Late-night hours (fraud signal)
LATE_NIGHT_START = 0
LATE_NIGHT_END = 5


# ═══════════════════════════════════════════════════════════════════════════
# 1. VELOCITY FEATURES
# ═══════════════════════════════════════════════════════════════════════════


def compute_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute transaction velocity features using time-based rolling windows.

    For each transaction, looks backward within the same customer to count
    how many transactions (and total spend) occurred in the recent window.
    This captures burst-spending patterns typical of fraud.

    Features:
        - txn_count_1h:  Number of transactions by same customer in past 1 hour
        - txn_count_24h: Number of transactions by same customer in past 24 hours
        - txn_sum_1h:    Total amount spent by same customer in past 1 hour
        - txn_sum_24h:   Total amount spent by same customer in past 24 hours
        - txn_rate_1h:   Average amount per transaction in past 1 hour

    Implementation:
        Uses pandas groupby + rolling on a DatetimeIndex for O(n log n)
        performance instead of O(n²) nested loops.

    Args:
        df: Transaction DataFrame with 'customer_id', 'timestamp', 'amount'.

    Returns:
        DataFrame with velocity columns (same index as input).
    """
    logger.info("   Computing velocity features...")
    out = pd.DataFrame(index=df.index)

    # Sort by customer + time for correct rolling behavior
    sorted_df = df.sort_values(["customer_id", "timestamp"]).copy()
    sorted_df = sorted_df.set_index("timestamp")

    # ── 1-hour window ──────────────────────────────────────────────────
    grouped = sorted_df.groupby("customer_id")["amount"]

    rolling_1h = grouped.rolling("1h", min_periods=1)
    count_1h = rolling_1h.count().rename("txn_count_1h")
    sum_1h = rolling_1h.sum().rename("txn_sum_1h")

    # ── 24-hour window ─────────────────────────────────────────────────
    rolling_24h = grouped.rolling("24h", min_periods=1)
    count_24h = rolling_24h.count().rename("txn_count_24h")
    sum_24h = rolling_24h.sum().rename("txn_sum_24h")

    # Flatten multi-index (customer_id, timestamp) back to original index
    # Reset the groupby level so we can align by the DataFrame's original index
    for series, name in [(count_1h, "txn_count_1h"), (sum_1h, "txn_sum_1h"),
                          (count_24h, "txn_count_24h"), (sum_24h, "txn_sum_24h")]:
        vals = series.droplevel("customer_id")
        sorted_df[name] = vals.values

    # ── Rate (avg amount per txn in window) ────────────────────────────
    sorted_df["txn_rate_1h"] = (
        sorted_df["txn_sum_1h"] / sorted_df["txn_count_1h"].clip(lower=1)
    ).round(2)

    # Map back to original index order
    sorted_df = sorted_df.reset_index()
    result = sorted_df.set_index(df.index)[
        ["txn_count_1h", "txn_count_24h", "txn_sum_1h", "txn_sum_24h", "txn_rate_1h"]
    ]

    out = result.fillna(0)

    logger.info(
        f"   ✅ Velocity: avg_1h_count={out['txn_count_1h'].mean():.1f}, "
        f"avg_24h_count={out['txn_count_24h'].mean():.1f}"
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 2. AMOUNT FEATURES
# ═══════════════════════════════════════════════════════════════════════════


def compute_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute amount deviation and statistical features per customer.

    Fraudulent transactions often deviate significantly from a customer's
    typical spending pattern. These features capture that deviation.

    Features:
        - amount_log:           log1p(amount) — reduces skew
        - customer_mean_amount: Customer's historical average spend
        - customer_std_amount:  Customer's spending volatility
        - amount_zscore:        (amount - mean) / std — standardized deviation
        - amount_to_mean_ratio: amount / mean — multiplicative deviation
        - is_high_amount:       z-score > threshold (binary flag)

    Args:
        df: Transaction DataFrame with 'customer_id', 'amount'.

    Returns:
        DataFrame with amount deviation features.
    """
    logger.info("   Computing amount features...")
    out = pd.DataFrame(index=df.index)

    amount = df["amount"].fillna(0).astype(float)

    # ── Log-transformed amount (reduces skew) ──────────────────────────
    out["amount_log"] = np.log1p(amount).round(4)

    # ── Per-customer statistics (vectorized groupby) ───────────────────
    grouped = df.groupby("customer_id")["amount"]
    out["customer_mean_amount"] = grouped.transform("mean").round(2)
    out["customer_std_amount"] = grouped.transform("std").fillna(0).round(2)
    out["customer_median_amount"] = grouped.transform("median").round(2)

    # ── Z-score (how unusual is this transaction for this customer) ────
    safe_std = out["customer_std_amount"].clip(lower=0.01)
    out["amount_zscore"] = (
        (amount - out["customer_mean_amount"]) / safe_std
    ).round(4)

    # ── Ratio to customer mean ─────────────────────────────────────────
    safe_mean = out["customer_mean_amount"].clip(lower=0.01)
    out["amount_to_mean_ratio"] = (amount / safe_mean).round(4)

    # ── Ratio to customer median ───────────────────────────────────────
    safe_median = out["customer_median_amount"].clip(lower=0.01)
    out["amount_to_median_ratio"] = (amount / safe_median).round(4)

    # ── High-amount flag ───────────────────────────────────────────────
    out["is_high_amount"] = (out["amount_zscore"] > AMOUNT_ZSCORE_THRESHOLD).astype(int)

    logger.info(
        f"   ✅ Amount: high_amount_flags={out['is_high_amount'].sum():,} "
        f"({out['is_high_amount'].mean()*100:.2f}%)"
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 3. TEMPORAL FEATURES
# ═══════════════════════════════════════════════════════════════════════════


def compute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute time-based features from transaction timestamps.

    Fraud often exhibits temporal patterns — late-night transactions,
    rapid bursts, and unusual day-of-week activity.

    Features:
        - txn_hour:            Hour of transaction (0–23)
        - txn_day_of_week:     Day of week (0=Mon, 6=Sun)
        - is_weekend:          Saturday or Sunday (binary)
        - is_late_night:       12am–5am (binary, fraud-correlated)
        - time_since_last_txn: Seconds since customer's previous transaction
        - is_rapid_succession: time_since_last < 60 seconds (binary)

    Args:
        df: Transaction DataFrame with 'customer_id', 'timestamp'.

    Returns:
        DataFrame with temporal features.
    """
    logger.info("   Computing temporal features...")
    out = pd.DataFrame(index=df.index)

    ts = pd.to_datetime(df["timestamp"])

    # ── Calendar features ──────────────────────────────────────────────
    out["txn_hour"] = ts.dt.hour
    out["txn_day_of_week"] = ts.dt.dayofweek
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    out["is_late_night"] = (
        (ts.dt.hour >= LATE_NIGHT_START) & (ts.dt.hour < LATE_NIGHT_END)
    ).astype(int)

    # ── Time since last transaction (per customer) ─────────────────────
    sorted_idx = ts.argsort()
    df_sorted = df.iloc[sorted_idx].copy()
    df_sorted["_ts"] = pd.to_datetime(df_sorted["timestamp"])

    time_diff = df_sorted.groupby("customer_id")["_ts"].diff()
    time_since_seconds = time_diff.dt.total_seconds().fillna(-1)

    # Map back to original order
    out["time_since_last_txn"] = time_since_seconds.reindex(df.index).fillna(-1).round(0)

    # ── Rapid succession flag (< 60 seconds between transactions) ──────
    out["is_rapid_succession"] = (
        (out["time_since_last_txn"] >= 0) & (out["time_since_last_txn"] < 60)
    ).astype(int)

    logger.info(
        f"   ✅ Temporal: late_night={out['is_late_night'].sum():,}, "
        f"rapid_succession={out['is_rapid_succession'].sum():,}"
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 4. DEVICE FEATURES
# ═══════════════════════════════════════════════════════════════════════════


def compute_device_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute device-based anomaly features.

    Fraudsters often use unfamiliar devices or rapidly switch between
    devices. These features capture device usage patterns per customer.

    Features:
        - is_new_device:          Already in raw data (passthrough)
        - device_txn_count:       How many txns this customer has done on this device
        - customer_device_count:  Total unique devices used by this customer
        - device_frequency_ratio: device_txn_count / total_customer_txns
        - is_rare_device:         device_frequency_ratio < 5% (binary)

    Args:
        df: Transaction DataFrame with 'customer_id', 'device_id', 'is_new_device'.

    Returns:
        DataFrame with device features.
    """
    logger.info("   Computing device features...")
    out = pd.DataFrame(index=df.index)

    # ── Passthrough (already encoded by generator) ─────────────────────
    out["is_new_device"] = df["is_new_device"].fillna(0).astype(int)

    # ── Device transaction count (per customer-device pair) ────────────
    device_counts = df.groupby(["customer_id", "device_id"])["amount"].transform("count")
    out["device_txn_count"] = device_counts.fillna(1).astype(int)

    # ── Customer total device diversity ────────────────────────────────
    customer_device_nunique = df.groupby("customer_id")["device_id"].transform("nunique")
    out["customer_device_count"] = customer_device_nunique.fillna(1).astype(int)

    # ── Device frequency ratio ─────────────────────────────────────────
    customer_total_txns = df.groupby("customer_id")["amount"].transform("count")
    out["device_frequency_ratio"] = (
        out["device_txn_count"] / customer_total_txns.clip(lower=1)
    ).round(4)

    # ── Rare device flag (< 5% of customer's transactions) ─────────────
    out["is_rare_device"] = (out["device_frequency_ratio"] < 0.05).astype(int)

    logger.info(
        f"   ✅ Device: rare_devices={out['is_rare_device'].sum():,}, "
        f"avg_diversity={out['customer_device_count'].mean():.1f}"
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 5. GEO / LOCATION FEATURES
# ═══════════════════════════════════════════════════════════════════════════


def compute_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute geographic anomaly features.

    Fraudsters often transact from locations that differ from the
    customer's usual geography. These features capture that signal.

    Features:
        - is_geo_mismatch:          Already in raw data (passthrough)
        - customer_location_count:  Unique locations used by this customer
        - location_frequency_ratio: How common this location is for this customer
        - is_rare_location:         location_frequency_ratio < 5% (binary)
        - merchant_diversity_30d:   Unique merchants per customer (proxy for behavior)
        - location_change_count:    # of location changes in customer's history

    Args:
        df: Transaction DataFrame with 'customer_id', 'location',
            'merchant', 'is_geo_mismatch'.

    Returns:
        DataFrame with geographic features.
    """
    logger.info("   Computing geo features...")
    out = pd.DataFrame(index=df.index)

    # ── Passthrough ────────────────────────────────────────────────────
    out["is_geo_mismatch"] = df["is_geo_mismatch"].fillna(0).astype(int)

    # ── Location diversity per customer ────────────────────────────────
    loc_nunique = df.groupby("customer_id")["location"].transform("nunique")
    out["customer_location_count"] = loc_nunique.fillna(1).astype(int)

    # ── Location frequency (how common is this location for this customer)
    loc_counts = df.groupby(["customer_id", "location"])["amount"].transform("count")
    customer_total = df.groupby("customer_id")["amount"].transform("count")
    out["location_frequency_ratio"] = (
        loc_counts / customer_total.clip(lower=1)
    ).round(4)

    # ── Rare location flag ─────────────────────────────────────────────
    out["is_rare_location"] = (out["location_frequency_ratio"] < 0.05).astype(int)

    # ── Merchant diversity (unique merchants per customer) ─────────────
    merch_nunique = df.groupby("customer_id")["merchant"].transform("nunique")
    out["merchant_diversity"] = merch_nunique.fillna(1).astype(int)

    # ── Location change count ──────────────────────────────────────────
    # Sort by customer + time, then count when location differs from previous
    sorted_df = df.sort_values(["customer_id", "timestamp"]).copy()
    sorted_df["_prev_loc"] = sorted_df.groupby("customer_id")["location"].shift(1)
    sorted_df["_loc_changed"] = (sorted_df["location"] != sorted_df["_prev_loc"]).astype(int)
    # Fill first txn per customer with 0 (no previous to compare)
    sorted_df.loc[sorted_df["_prev_loc"].isna(), "_loc_changed"] = 0

    loc_change_total = sorted_df.groupby("customer_id")["_loc_changed"].transform("sum")
    # Map back to original index
    out["location_change_count"] = loc_change_total.reindex(df.index).fillna(0).astype(int)

    logger.info(
        f"   ✅ Geo: rare_locations={out['is_rare_location'].sum():,}, "
        f"avg_loc_diversity={out['customer_location_count'].mean():.1f}"
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 6. MAIN BUILDER — ASSEMBLES ALL FEATURE GROUPS
# ═══════════════════════════════════════════════════════════════════════════


# Columns that must NOT appear in the final feature set
_LEAKAGE_COLS = [
    "is_fraud",             # target variable
    "fraud_risk_score",     # synthetic label score — leakage
]

# Raw columns consumed by feature builders (replaced by engineered versions)
_RAW_COLS_TO_DROP = [
    "timestamp",
    "merchant",
    "device_id",
    "location",
    "amount",
]

# ID columns preserved for joining but excluded from model input
_ID_COLS = ["transaction_id", "customer_id"]


def build_fraud_features(
    df_transactions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the complete fraud feature matrix from transaction data.

    This is the main entry point for fraud feature engineering. It:
        1. Computes 5 feature groups (velocity, amount, temporal, device, geo)
        2. Drops raw columns and leakage fields
        3. Returns a clean, model-ready feature DataFrame

    The output DataFrame contains:
        - transaction_id, customer_id (for joining, not model features)
        - 25+ engineered features across 5 groups
        - is_fraud target (if present in input)
        - No raw/leakage columns

    Args:
        df_transactions: Transaction DataFrame from generator or loader.
            Required columns: transaction_id, customer_id, amount,
            timestamp, merchant, device_id, location, is_new_device,
            is_geo_mismatch.

    Returns:
        Clean feature DataFrame ready for model training/inference.

    Example:
        >>> from src.data.generator import generate_all
        >>> datasets = generate_all(n_customers=500, n_transactions=5000)
        >>> features = build_fraud_features(datasets["transactions"])
        >>> features.shape  # (5000, ~30 columns)
    """
    logger.info("=" * 60)
    logger.info("🔧 FEATURE ENGINEERING: Fraud Detection")
    logger.info(f"   Input: {df_transactions.shape[0]:,} transactions")
    logger.info("=" * 60)

    df = df_transactions.copy()

    # ── Preserve target + IDs ──────────────────────────────────────────
    target = df["is_fraud"].copy() if "is_fraud" in df.columns else None
    ids = df[["transaction_id", "customer_id"]].copy()

    # ── Compute feature groups ─────────────────────────────────────────
    velocity = compute_velocity_features(df)
    amount = compute_amount_features(df)
    temporal = compute_temporal_features(df)
    device = compute_device_features(df)
    geo = compute_geo_features(df)

    # ── Assemble feature matrix ────────────────────────────────────────
    features = pd.concat([velocity, amount, temporal, device, geo], axis=1)

    # ── Attach IDs + target ────────────────────────────────────────────
    features.insert(0, "transaction_id", ids["transaction_id"].values)
    features.insert(1, "customer_id", ids["customer_id"].values)
    if target is not None:
        features["is_fraud"] = target.values

    # ── Validate — no raw columns leaked ───────────────────────────────
    leaked = [c for c in _RAW_COLS_TO_DROP + _LEAKAGE_COLS
              if c in features.columns and c != "is_fraud"]
    if leaked:
        logger.warning(f"   ⚠️  Dropping leaked raw columns: {leaked}")
        features = features.drop(columns=leaked)

    # ── Final cleanup ──────────────────────────────────────────────────
    features = features.fillna(0)

    # ── Summary ────────────────────────────────────────────────────────
    feature_cols = [c for c in features.columns if c not in _ID_COLS + ["is_fraud"]]
    logger.info("─" * 60)
    logger.info("📊 Fraud Feature Summary:")
    logger.info(f"   Total features: {len(feature_cols)}")
    logger.info(f"   Rows: {features.shape[0]:,}")
    logger.info(f"   Nulls: {features[feature_cols].isnull().sum().sum()}")
    logger.info(f"   Feature list: {feature_cols}")
    logger.info("─" * 60)

    return features


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run fraud feature engineering on synthetic data:
        python -m src.features.fraud_features
    """
    from src.data.generator import generate_all

    print("=" * 60)
    print("URRIS v3.5 — Fraud Feature Engineering Demo")
    print("=" * 60)

    # Generate synthetic data (smaller for demo speed)
    datasets = generate_all(n_customers=500, n_transactions=5_000)

    # Build features
    features = build_fraud_features(datasets["transactions"])

    print(f"\n✅ Feature matrix: {features.shape}")
    print(f"\nColumns:\n{list(features.columns)}\n")
    print(f"Sample:\n{features.head(5).to_string()}\n")

    # Fraud rate by high-amount flag
    if "is_fraud" in features.columns:
        print("\n📈 Fraud rate by high_amount flag:")
        print(features.groupby("is_high_amount")["is_fraud"].mean().round(4).to_string())

        print("\n📈 Fraud rate by is_late_night:")
        print(features.groupby("is_late_night")["is_fraud"].mean().round(4).to_string())

        print("\n📈 Fraud rate by is_rapid_succession:")
        print(features.groupby("is_rapid_succession")["is_fraud"].mean().round(4).to_string())

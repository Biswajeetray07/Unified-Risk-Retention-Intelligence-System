# ============================================================================
# URRIS v3.5 — Churn Feature Engineering
# ============================================================================
# Production-grade feature engineering for customer churn prediction.
#
# Feature Groups:
#   1. RFM        — Recency, Frequency, Monetary (classic CRM signals)
#   2. Engagement — Session depth, login trends, page-view intensity
#   3. Behavioral — Inactivity flags, support burden, churn risk proxies
#   4. Account    — Tenure buckets, contract encoding, charge ratios
#
# Design Principles:
#   - Pure functions: DataFrame in → DataFrame out
#   - No data leakage: all features are backward-looking
#   - Vectorized pandas ops: zero Python loops
#   - Safe missing-value handling at every step
#   - Composable: each helper can be used independently or via build_*
# ============================================================================

import numpy as np
import pandas as pd
from loguru import logger


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════

# Inactivity threshold (days since last login)
INACTIVITY_THRESHOLD_DAYS = 30

# Tenure bucket edges (days)
TENURE_BINS = [0, 90, 365, 730, 1095, float("inf")]
TENURE_LABELS = ["0-3mo", "3-12mo", "1-2yr", "2-3yr", "3yr+"]

# RFM scoring quantiles
RFM_QUANTILES = 5


# ═══════════════════════════════════════════════════════════════════════════
# 1. RFM FEATURES
# ═══════════════════════════════════════════════════════════════════════════


def compute_rfm(
    df: pd.DataFrame,
    recency_col: str = "last_login_days",
    frequency_col: str = "login_count_30d",
    monetary_col: str = "total_charges",
) -> pd.DataFrame:
    """
    Compute Recency-Frequency-Monetary features and percentile scores.

    RFM is a proven customer segmentation framework:
        - Recency:   Days since last login (lower = better)
        - Frequency: Login count in last 30 days (higher = better)
        - Monetary:  Total lifetime spend (higher = better)

    Scoring:
        Each dimension is scored 1–5 via quantile binning (5 = best).
        An overall rfm_score (3–15) is the sum of all three scores.

    Args:
        df: DataFrame with customer metrics.
        recency_col: Column for days since last activity.
        frequency_col: Column for activity count.
        monetary_col: Column for total spend.

    Returns:
        DataFrame with columns: rfm_recency, rfm_frequency, rfm_monetary,
        rfm_r_score, rfm_f_score, rfm_m_score, rfm_score.
    """
    logger.info("   Computing RFM features...")
    out = pd.DataFrame(index=df.index)

    # ── Raw RFM values (safe defaults for missing) ─────────────────────
    out["rfm_recency"] = df[recency_col].fillna(999).astype(float)
    out["rfm_frequency"] = df[frequency_col].fillna(0).astype(float)
    out["rfm_monetary"] = df[monetary_col].fillna(0).astype(float)

    # ── Quantile-based scoring (1-5) ───────────────────────────────────
    # Recency: LOWER is better → invert labels
    out["rfm_r_score"] = pd.qcut(
        out["rfm_recency"],
        q=RFM_QUANTILES,
        labels=list(range(RFM_QUANTILES, 0, -1)),
        duplicates="drop",
    ).astype(int)

    # Frequency: HIGHER is better
    out["rfm_f_score"] = pd.qcut(
        out["rfm_frequency"].rank(method="first"),
        q=RFM_QUANTILES,
        labels=list(range(1, RFM_QUANTILES + 1)),
        duplicates="drop",
    ).astype(int)

    # Monetary: HIGHER is better
    out["rfm_m_score"] = pd.qcut(
        out["rfm_monetary"].rank(method="first"),
        q=RFM_QUANTILES,
        labels=list(range(1, RFM_QUANTILES + 1)),
        duplicates="drop",
    ).astype(int)

    # ── Composite RFM score (3 = worst, 15 = best) ────────────────────
    out["rfm_score"] = out["rfm_r_score"] + out["rfm_f_score"] + out["rfm_m_score"]

    logger.info(
        f"   ✅ RFM scores: mean={out['rfm_score'].mean():.1f}, "
        f"min={out['rfm_score'].min()}, max={out['rfm_score'].max()}"
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 2. ENGAGEMENT FEATURES
# ═══════════════════════════════════════════════════════════════════════════


def compute_engagement_features(
    df: pd.DataFrame,
    login_col: str = "login_count_30d",
    session_col: str = "session_duration_mins",
    pages_col: str = "pages_viewed_30d",
    last_login_col: str = "last_login_days",
) -> pd.DataFrame:
    """
    Compute engagement and session-depth features.

    Features:
        - avg_session_depth:   pages_viewed / login_count (content per visit)
        - session_intensity:   session_duration / login_count (time per visit)
        - engagement_ratio:    login_count / (last_login_days + 1) (momentum)
        - login_recency_ratio: login_count / max(login_count) normalized
        - is_power_user:       top 10% of engagement_ratio

    All divisions use safe denominators (+ 1 or clamp) to avoid inf/NaN.

    Args:
        df: DataFrame with engagement metrics.
        login_col: Login count column.
        session_col: Session duration column.
        pages_col: Pages viewed column.
        last_login_col: Days since last login column.

    Returns:
        DataFrame with engagement features.
    """
    logger.info("   Computing engagement features...")
    out = pd.DataFrame(index=df.index)

    logins = df[login_col].fillna(0).astype(float)
    sessions = df[session_col].fillna(0).astype(float)
    pages = df[pages_col].fillna(0).astype(float) if pages_col in df.columns else pd.Series(0, index=df.index)
    last_login = df[last_login_col].fillna(999).astype(float)

    # ── Pages per visit (content depth per session) ────────────────────
    safe_logins = logins.clip(lower=1)  # avoid division by zero
    out["avg_session_depth"] = (pages / safe_logins).round(2)

    # ── Time per visit (session quality) ───────────────────────────────
    out["session_intensity"] = (sessions / safe_logins).round(2)

    # ── Engagement momentum (logins relative to recency) ───────────────
    out["engagement_ratio"] = (logins / (last_login + 1)).round(4)

    # ── Normalized login frequency ─────────────────────────────────────
    max_logins = logins.max()
    out["login_frequency_norm"] = (logins / max(max_logins, 1)).round(4)

    # ── Power user flag (top 10% engagement) ───────────────────────────
    threshold = out["engagement_ratio"].quantile(0.90)
    out["is_power_user"] = (out["engagement_ratio"] >= threshold).astype(int)

    # ── Session quality score (composite) ──────────────────────────────
    # Combines depth + intensity into a single engagement signal
    depth_norm = out["avg_session_depth"] / max(out["avg_session_depth"].max(), 1)
    intensity_norm = out["session_intensity"] / max(out["session_intensity"].max(), 1)
    out["session_quality_score"] = ((depth_norm + intensity_norm) / 2).round(4)

    logger.info(
        f"   ✅ Engagement: power_users={out['is_power_user'].sum()}, "
        f"avg_depth={out['avg_session_depth'].mean():.1f}"
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 3. BEHAVIORAL FEATURES
# ═══════════════════════════════════════════════════════════════════════════


def compute_behavioral_features(
    df: pd.DataFrame,
    last_login_col: str = "last_login_days",
    login_col: str = "login_count_30d",
    support_col: str = "support_tickets_90d",
    charges_col: str = "monthly_charges",
) -> pd.DataFrame:
    """
    Compute behavioral risk features for churn prediction.

    Features:
        - is_inactive:          last_login > threshold (binary flag)
        - inactivity_severity:  bucketed inactivity level (0–3)
        - support_burden:       support_tickets / login_count (frustration proxy)
        - charge_per_login:     monthly_charges / login_count (value perception)
        - is_high_value_at_risk: high spend + low engagement (retention target)

    Args:
        df: DataFrame with customer + behavior metrics.
        last_login_col: Days since last login.
        login_col: Login count column.
        support_col: Support ticket count column.
        charges_col: Monthly charges column.

    Returns:
        DataFrame with behavioral risk features.
    """
    logger.info("   Computing behavioral features...")
    out = pd.DataFrame(index=df.index)

    last_login = df[last_login_col].fillna(999).astype(float)
    logins = df[login_col].fillna(0).astype(float)
    charges = df[charges_col].fillna(0).astype(float)

    # ── Inactivity flag ────────────────────────────────────────────────
    out["is_inactive"] = (last_login > INACTIVITY_THRESHOLD_DAYS).astype(int)

    # ── Inactivity severity (0=active, 1=mild, 2=moderate, 3=severe) ──
    out["inactivity_severity"] = pd.cut(
        last_login,
        bins=[0, 7, 30, 90, float("inf")],
        labels=[0, 1, 2, 3],
        right=True,
        include_lowest=True,
    ).astype(int)

    # ── Support burden (tickets per login — frustration signal) ────────
    if support_col in df.columns:
        tickets = df[support_col].fillna(0).astype(float)
        safe_logins = logins.clip(lower=1)
        out["support_burden"] = (tickets / safe_logins).round(4)
        out["has_support_tickets"] = (tickets > 0).astype(int)
    else:
        out["support_burden"] = 0.0
        out["has_support_tickets"] = 0

    # ── Charge per login (perceived value) ─────────────────────────────
    safe_logins = logins.clip(lower=1)
    out["charge_per_login"] = (charges / safe_logins).round(2)

    # ── High-value-at-risk flag ────────────────────────────────────────
    # Customers with high spend but low engagement — prime retention targets
    high_spend = charges > charges.quantile(0.70)
    low_engagement = logins < logins.quantile(0.30)
    out["is_high_value_at_risk"] = (high_spend & low_engagement).astype(int)

    logger.info(
        f"   ✅ Behavioral: inactive={out['is_inactive'].sum()}, "
        f"high_value_at_risk={out['is_high_value_at_risk'].sum()}"
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 4. ACCOUNT FEATURES
# ═══════════════════════════════════════════════════════════════════════════


def compute_account_features(
    df: pd.DataFrame,
    tenure_col: str = "tenure_days",
    contract_col: str = "contract_type",
    monthly_col: str = "monthly_charges",
    total_col: str = "total_charges",
) -> pd.DataFrame:
    """
    Compute account-level features from contract and billing data.

    Features:
        - tenure_bucket:       Categorical tenure band (0-3mo, 3-12mo, etc.)
        - tenure_months:       Continuous tenure in months
        - contract_encoded:    Ordinal contract commitment (0=month, 1=1yr, 2=2yr)
        - charge_growth_ratio: total_charges / (tenure_months * monthly_charges)
        - is_new_customer:     tenure < 90 days
        - monthly_to_total:    monthly_charges / total_charges (billing regularity)

    Args:
        df: DataFrame with account/billing columns.
        tenure_col: Tenure in days column.
        contract_col: Contract type column.
        monthly_col: Monthly charges column.
        total_col: Total charges column.

    Returns:
        DataFrame with account features.
    """
    logger.info("   Computing account features...")
    out = pd.DataFrame(index=df.index)

    tenure = df[tenure_col].fillna(0).astype(float)
    monthly = df[monthly_col].fillna(0).astype(float)
    total = df[total_col].fillna(0).astype(float)

    # ── Tenure in months (continuous) ──────────────────────────────────
    out["tenure_months"] = (tenure / 30.0).round(1)

    # ── Tenure bucket (categorical) ────────────────────────────────────
    out["tenure_bucket"] = pd.cut(
        tenure,
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
        right=False,
        include_lowest=True,
    )
    # Ordinal encode: longer tenure = higher value
    tenure_map = {label: i for i, label in enumerate(TENURE_LABELS)}
    out["tenure_bucket_encoded"] = out["tenure_bucket"].map(tenure_map).fillna(0).astype(int)

    # ── Contract commitment level (ordinal) ────────────────────────────
    if contract_col in df.columns:
        contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
        out["contract_commitment"] = (
            df[contract_col].map(contract_map).fillna(0).astype(int)
        )
    else:
        out["contract_commitment"] = 0

    # ── Charge growth ratio ────────────────────────────────────────────
    # How actual total spend compares to expected (tenure × monthly)
    expected_total = out["tenure_months"].clip(lower=1) * monthly
    out["charge_growth_ratio"] = (total / expected_total.clip(lower=1)).round(4)

    # ── New customer flag ──────────────────────────────────────────────
    out["is_new_customer"] = (tenure < 90).astype(int)

    # ── Monthly-to-total ratio (billing regularity) ────────────────────
    out["monthly_to_total_ratio"] = (monthly / total.clip(lower=1)).round(6)

    # Drop the raw categorical column (keep only encoded version)
    out = out.drop(columns=["tenure_bucket"])

    logger.info(
        f"   ✅ Account: new_customers={out['is_new_customer'].sum()}, "
        f"avg_tenure={out['tenure_months'].mean():.1f}mo"
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 5. MAIN BUILDER — ASSEMBLES ALL FEATURE GROUPS
# ═══════════════════════════════════════════════════════════════════════════


# Columns that should NEVER appear in the final feature set
_LEAKAGE_COLS = [
    "churn",                # target variable
    "churn_risk_score",     # synthetic label score — data leakage
    "signup_date",          # raw date (not a feature)
]

# Raw columns that are consumed by feature builders but should not
# leak into the model as-is (they are replaced by engineered versions)
_RAW_COLS_TO_DROP = [
    "last_login_days",
    "login_count_30d",
    "session_duration_mins",
    "pages_viewed_30d",
    "support_tickets_90d",
    "monthly_charges",
    "total_charges",
    "tenure_days",
    "contract_type",
]


def build_churn_features(
    df_customers: pd.DataFrame,
    df_behavior: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the complete churn feature matrix from customer + behavior data.

    This is the main entry point for churn feature engineering. It:
        1. Merges customer and behavior tables
        2. Computes 4 feature groups (RFM, engagement, behavioral, account)
        3. Drops all raw columns and leakage fields
        4. Returns a clean, model-ready feature DataFrame

    The output DataFrame contains:
        - customer_id (for joining, not a model feature)
        - 20+ engineered features across 4 groups
        - churn target (if present in input)
        - No raw/leakage columns

    Args:
        df_customers: Customer DataFrame with columns: customer_id,
            tenure_days, contract_type, monthly_charges, total_charges.
        df_behavior: Behavior DataFrame with columns: customer_id,
            login_count_30d, session_duration_mins, last_login_days,
            support_tickets_90d, pages_viewed_30d.

    Returns:
        Clean feature DataFrame ready for model training/inference.

    Example:
        >>> from src.data.generator import generate_customers, generate_behavior
        >>> customers = generate_customers(n=1000)
        >>> behavior = generate_behavior(customers)
        >>> features = build_churn_features(customers, behavior)
        >>> features.shape  # (1000, ~25 columns)
    """
    logger.info("=" * 60)
    logger.info("🔧 FEATURE ENGINEERING: Churn")
    logger.info("=" * 60)

    # ── Step 1: Merge ──────────────────────────────────────────────────
    df = df_customers.merge(df_behavior, on="customer_id", how="inner")
    logger.info(f"   Merged: {df_customers.shape[0]:,} customers × {df_behavior.shape[0]:,} behavior → {df.shape[0]:,} rows")

    # ── Step 2: Preserve target + IDs ──────────────────────────────────
    target = df["churn"].copy() if "churn" in df.columns else None
    customer_ids = df["customer_id"].copy()

    # ── Step 3: Compute feature groups ─────────────────────────────────
    rfm = compute_rfm(df)
    engagement = compute_engagement_features(df)
    behavioral = compute_behavioral_features(df)
    account = compute_account_features(df)

    # ── Step 4: Assemble feature matrix ────────────────────────────────
    features = pd.concat([rfm, engagement, behavioral, account], axis=1)

    # ── Step 5: Attach IDs + target ────────────────────────────────────
    features.insert(0, "customer_id", customer_ids.values)
    if target is not None:
        features["churn"] = target.values

    # ── Step 6: Validate — no raw columns leaked ──────────────────────
    leaked = [c for c in _RAW_COLS_TO_DROP + _LEAKAGE_COLS if c in features.columns and c != "churn"]
    if leaked:
        logger.warning(f"   ⚠️  Dropping leaked raw columns: {leaked}")
        features = features.drop(columns=leaked)

    # ── Summary ────────────────────────────────────────────────────────
    feature_cols = [c for c in features.columns if c not in ("customer_id", "churn")]
    logger.info("─" * 60)
    logger.info(f"📊 Feature Engineering Summary:")
    logger.info(f"   Total features: {len(feature_cols)}")
    logger.info(f"   Rows: {features.shape[0]:,}")
    logger.info(f"   Nulls: {features[feature_cols].isnull().sum().sum()}")
    logger.info(f"   Feature list: {feature_cols}")
    logger.info("─" * 60)

    return features


# ═══════════════════════════════════════════════════════════════════════════
# 6. FEATURE SUMMARY UTILITY
# ═══════════════════════════════════════════════════════════════════════════


def describe_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a summary table of all engineered features.

    Returns a DataFrame with dtype, nulls, mean, std, min, max for
    every column. Useful for sanity-checking before model training.

    Args:
        df: Feature DataFrame from build_churn_features().

    Returns:
        Summary DataFrame with one row per feature.
    """
    exclude = ["customer_id", "churn"]
    feature_cols = [c for c in df.columns if c not in exclude]
    numeric = df[feature_cols].select_dtypes(include=["number"])

    summary = pd.DataFrame({
        "dtype": numeric.dtypes,
        "nulls": numeric.isnull().sum(),
        "mean": numeric.mean().round(4),
        "std": numeric.std().round(4),
        "min": numeric.min().round(4),
        "max": numeric.max().round(4),
    })
    return summary


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run churn feature engineering on synthetic data:
        python -m src.features.churn_features
    """
    from src.data.generator import generate_all

    print("=" * 60)
    print("URRIS v3.5 — Churn Feature Engineering Demo")
    print("=" * 60)

    # Generate synthetic data
    datasets = generate_all(n_customers=1_000, n_transactions=5_000)
    customers = datasets["customers"]

    # Split into customer + behavior for the function signature
    customer_cols = ["customer_id", "signup_date", "tenure_days",
                     "contract_type", "monthly_charges", "total_charges", "churn", "churn_risk_score"]
    behavior_cols = ["customer_id", "login_count_30d", "session_duration_mins",
                     "last_login_days", "support_tickets_90d", "pages_viewed_30d"]

    df_customers = customers[[c for c in customer_cols if c in customers.columns]]
    df_behavior = customers[[c for c in behavior_cols if c in customers.columns]]

    # Build features
    features = build_churn_features(df_customers, df_behavior)

    print(f"\n✅ Feature matrix: {features.shape}")
    print(f"\nColumns:\n{list(features.columns)}\n")
    print(f"Sample:\n{features.head(5).to_string()}\n")

    # Feature summary
    summary = describe_features(features)
    print(f"\n📊 Feature Summary:\n{summary.to_string()}\n")

    # Churn distribution by RFM score
    if "churn" in features.columns:
        churn_by_rfm = features.groupby("rfm_score")["churn"].mean().round(3)
        print(f"\n📈 Churn rate by RFM score:\n{churn_by_rfm.to_string()}")

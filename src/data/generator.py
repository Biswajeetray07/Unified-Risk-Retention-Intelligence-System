# ============================================================================
# URRIS v3.5 — Synthetic Data Generator
# ============================================================================
# Generates realistic synthetic datasets for simulation and batch scoring.
#
# Datasets:
#   1. customers    (10,000 rows)  — demographics + contract info
#   2. transactions (500,000 rows) — payment events with fraud signals
#   3. behavior     (10,000 rows)  — engagement/activity metrics per customer
#
# Label Strategy:
#   - Churn (~15%): driven by low engagement + high charges + short tenure
#   - Fraud (~0.5%): driven by amount deviation + new device + geo mismatch
#
# Design:
#   - Reproducible via configurable random seed
#   - Realistic distributions (lognormal amounts, Poisson logins, etc.)
#   - Correlated features → labels (not random assignment)
#   - Each generator returns a standalone DataFrame
# ============================================================================

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger


# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"


# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION — Tunable knobs for distributions
# ═══════════════════════════════════════════════════════════════════════════

DEFAULTS = {
    "n_customers": 10_000,
    "n_transactions": 500_000,
    "churn_rate": 0.15,          # ~15% churn
    "fraud_rate": 0.005,         # ~0.5% fraud
    "seed": 42,
}

# Realistic value pools
CONTRACT_TYPES = ["Month-to-month", "One year", "Two year"]
CONTRACT_WEIGHTS = [0.50, 0.30, 0.20]  # month-to-month most common

MERCHANTS = [
    "Amazon", "Walmart", "Target", "BestBuy", "Costco",
    "Starbucks", "McDonalds", "Uber", "Netflix", "Spotify",
    "Apple", "Google", "Shell", "Chevron", "HomeDepot",
    "Walgreens", "CVS", "Kroger", "Whole Foods", "Trader Joes",
]

LOCATIONS = [
    "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
    "Philadelphia", "San Antonio", "San Diego", "Dallas", "Austin",
    "Miami", "Atlanta", "Denver", "Seattle", "Boston",
    "Las Vegas", "Portland", "Detroit", "Minneapolis", "Tampa",
]

DEVICES = [
    "iPhone_14", "iPhone_15", "Samsung_S23", "Samsung_S24",
    "Pixel_7", "Pixel_8", "iPad_Pro", "MacBook",
    "Windows_PC", "Android_Tablet", "Chrome_OS",
]


# ═══════════════════════════════════════════════════════════════════════════
# 1. CUSTOMER GENERATOR
# ═══════════════════════════════════════════════════════════════════════════


def generate_customers(
    n: int = DEFAULTS["n_customers"],
    seed: int = DEFAULTS["seed"],
) -> pd.DataFrame:
    """
    Generate a synthetic customer dataset.

    Distribution logic:
        - tenure_days: exponential (many new, fewer long-term)
        - monthly_charges: bimodal (budget vs premium tiers)
        - contract_type: weighted toward month-to-month
        - signup_date: uniform over past 6 years

    Args:
        n: Number of customers to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: customer_id, signup_date, tenure_days,
        contract_type, monthly_charges, total_charges.
    """
    rng = np.random.default_rng(seed)
    logger.info(f"Generating {n:,} customers (seed={seed})")

    # ── Customer IDs ───────────────────────────────────────────────────
    customer_ids = [f"CUST_{i:06d}" for i in range(1, n + 1)]

    # ── Signup dates (uniform over past ~6 years, vectorized) ──────────
    start_date = pd.Timestamp("2019-01-01")
    end_date = pd.Timestamp("2024-12-31")
    date_range_days = (end_date - start_date).days
    random_days = rng.integers(0, date_range_days, size=n)
    signup_dates = start_date + pd.to_timedelta(random_days, unit="D")

    # ── Tenure (exponential — many recent, fewer long-term) ────────────
    tenure_days = rng.exponential(scale=400, size=n).astype(int)
    tenure_days = np.clip(tenure_days, 30, 2190)  # 1 month to 6 years

    # ── Contract type (weighted) ───────────────────────────────────────
    contract_type = rng.choice(CONTRACT_TYPES, size=n, p=CONTRACT_WEIGHTS)

    # ── Monthly charges (bimodal: budget $20-50 + premium $70-120) ─────
    is_premium = rng.random(size=n) > 0.55  # ~45% premium
    monthly_charges = np.where(
        is_premium,
        rng.normal(loc=85, scale=15, size=n),   # premium tier
        rng.normal(loc=35, scale=10, size=n),   # budget tier
    )
    monthly_charges = np.clip(monthly_charges, 18.0, 130.0).round(2)

    # ── Total charges (tenure × monthly + noise) ──────────────────────
    tenure_months = tenure_days / 30.0
    total_charges = (tenure_months * monthly_charges * rng.uniform(0.9, 1.1, size=n)).round(2)

    df = pd.DataFrame({
        "customer_id": customer_ids,
        "signup_date": signup_dates,
        "tenure_days": tenure_days,
        "contract_type": contract_type,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
    })

    logger.info(f"   ✅ Customers generated: {df.shape}")
    logger.info(f"   Tenure: mean={tenure_days.mean():.0f}d, median={np.median(tenure_days):.0f}d")
    logger.info(f"   Charges: ${monthly_charges.mean():.2f}/mo avg")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 2. TRANSACTION GENERATOR
# ═══════════════════════════════════════════════════════════════════════════


def generate_transactions(
    customers_df: pd.DataFrame,
    n: int = DEFAULTS["n_transactions"],
    seed: int = DEFAULTS["seed"],
) -> pd.DataFrame:
    """
    Generate a synthetic transaction dataset linked to customers.

    Distribution logic:
        - amount: lognormal (many small, few large)
        - timestamp: uniform over past 12 months
        - each customer gets a "home" location and "primary" device
        - ~5% of transactions use a non-primary device (new_device signal)
        - ~3% of transactions originate from a non-home location (geo mismatch)

    Args:
        customers_df: Customer DataFrame (needs customer_id column).
        n: Number of transactions to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: transaction_id, customer_id, amount,
        timestamp, merchant, device_id, location, is_new_device, is_geo_mismatch.
    """
    rng = np.random.default_rng(seed + 1)  # offset seed to avoid correlation
    logger.info(f"Generating {n:,} transactions (seed={seed})")

    customer_ids = customers_df["customer_id"].values

    # ── Assign each customer a home location + primary device ──────────
    n_customers = len(customer_ids)
    home_locations = rng.choice(LOCATIONS, size=n_customers)
    primary_devices = rng.choice(DEVICES, size=n_customers)

    customer_home = dict(zip(customer_ids, home_locations))
    customer_device = dict(zip(customer_ids, primary_devices))

    # ── Assign customers to transactions (power-law: some buy more) ────
    customer_activity = rng.exponential(scale=1.0, size=n_customers)
    customer_probs = customer_activity / customer_activity.sum()
    txn_customer_ids = rng.choice(customer_ids, size=n, p=customer_probs)

    # ── Transaction IDs ────────────────────────────────────────────────
    txn_ids = [f"TXN_{i:08d}" for i in range(1, n + 1)]

    # ── Amounts (lognormal — realistic spending) ───────────────────────
    amounts = rng.lognormal(mean=3.5, sigma=1.2, size=n)  # median ~$33
    amounts = np.clip(amounts, 0.50, 25_000.0).round(2)

    # ── Timestamps (past 12 months, vectorized) ────────────────────────
    end_ts = pd.Timestamp("2024-12-31")
    start_ts = end_ts - pd.Timedelta(days=365)
    ts_range = (end_ts - start_ts).total_seconds()
    random_seconds = rng.uniform(0, ts_range, size=n)
    timestamps = start_ts + pd.to_timedelta(random_seconds, unit="s")

    # ── Merchants ──────────────────────────────────────────────────────
    merchants = rng.choice(MERCHANTS, size=n)

    # ── Device (5% chance of a non-primary "new" device, vectorized) ───
    is_new_device = rng.random(size=n) < 0.05
    # Start with each customer's primary device
    primary_devs = np.array([customer_device[cid] for cid in txn_customer_ids])
    # For new-device rows, assign a random alternative device
    n_new = is_new_device.sum()
    if n_new > 0:
        alt_devices = rng.choice(DEVICES, size=n_new)
        # Re-pick if it collides with the primary (rare, one pass is enough)
        collisions = alt_devices == primary_devs[is_new_device]
        if collisions.any():
            alt_devices[collisions] = rng.choice(DEVICES, size=collisions.sum())
        primary_devs[is_new_device] = alt_devices
    devices = primary_devs

    # ── Location (3% chance of geo mismatch, vectorized) ───────────────
    is_geo_mismatch = rng.random(size=n) < 0.03
    home_locs = np.array([customer_home[cid] for cid in txn_customer_ids])
    n_mismatch = is_geo_mismatch.sum()
    if n_mismatch > 0:
        alt_locations = rng.choice(LOCATIONS, size=n_mismatch)
        collisions = alt_locations == home_locs[is_geo_mismatch]
        if collisions.any():
            alt_locations[collisions] = rng.choice(LOCATIONS, size=collisions.sum())
        home_locs[is_geo_mismatch] = alt_locations
    locations = home_locs

    df = pd.DataFrame({
        "transaction_id": txn_ids,
        "customer_id": txn_customer_ids,
        "amount": amounts,
        "timestamp": timestamps,
        "merchant": merchants,
        "device_id": devices,
        "location": locations,
        "is_new_device": is_new_device.astype(int),
        "is_geo_mismatch": is_geo_mismatch.astype(int),
    })

    logger.info(f"   ✅ Transactions generated: {df.shape}")
    logger.info(f"   Amount: median=${np.median(amounts):.2f}, max=${amounts.max():.2f}")
    logger.info(f"   New device: {is_new_device.sum():,} ({is_new_device.mean()*100:.1f}%)")
    logger.info(f"   Geo mismatch: {is_geo_mismatch.sum():,} ({is_geo_mismatch.mean()*100:.1f}%)")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 3. BEHAVIOR / EVENTS GENERATOR
# ═══════════════════════════════════════════════════════════════════════════


def generate_behavior(
    customers_df: pd.DataFrame,
    seed: int = DEFAULTS["seed"],
) -> pd.DataFrame:
    """
    Generate behavioral/engagement metrics per customer.

    Distribution logic:
        - login_count_30d: Poisson (avg=12, range 0-60)
        - session_duration_mins: gamma (right-skewed, avg ~15 min)
        - last_login_days: exponential (most recent, some churned)
        - support_tickets_90d: Poisson (low frequency)
        - pages_viewed_30d: correlated with login count

    Args:
        customers_df: Customer DataFrame (needs customer_id column).
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: customer_id, login_count_30d,
        session_duration_mins, last_login_days, support_tickets_90d,
        pages_viewed_30d.
    """
    rng = np.random.default_rng(seed + 2)
    n = len(customers_df)
    logger.info(f"Generating behavior data for {n:,} customers (seed={seed})")

    # ── Login frequency (Poisson, avg=12/month) ────────────────────────
    login_count = rng.poisson(lam=12, size=n)
    login_count = np.clip(login_count, 0, 60)

    # ── Session duration (gamma, right-skewed) ─────────────────────────
    session_duration = rng.gamma(shape=3, scale=5, size=n).round(1)
    session_duration = np.clip(session_duration, 0.5, 120.0)

    # ── Last login (exponential — most are recent) ─────────────────────
    last_login_days = rng.exponential(scale=15, size=n).astype(int)
    last_login_days = np.clip(last_login_days, 0, 180)

    # ── Support tickets (Poisson, low freq) ────────────────────────────
    support_tickets = rng.poisson(lam=1.5, size=n)

    # ── Pages viewed (correlated with logins + noise) ──────────────────
    pages_viewed = (login_count * rng.uniform(3, 8, size=n) + rng.normal(0, 5, size=n)).astype(int)
    pages_viewed = np.clip(pages_viewed, 0, 500)

    df = pd.DataFrame({
        "customer_id": customers_df["customer_id"].values,
        "login_count_30d": login_count,
        "session_duration_mins": session_duration,
        "last_login_days": last_login_days,
        "support_tickets_90d": support_tickets,
        "pages_viewed_30d": pages_viewed,
    })

    logger.info(f"   ✅ Behavior generated: {df.shape}")
    logger.info(f"   Logins: mean={login_count.mean():.1f}, inactive (0)={np.sum(login_count==0)}")
    logger.info(f"   Last login: mean={last_login_days.mean():.1f}d")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 4. CHURN LABEL GENERATOR
# ═══════════════════════════════════════════════════════════════════════════


def generate_churn_labels(
    customers_df: pd.DataFrame,
    behavior_df: pd.DataFrame,
    target_rate: float = DEFAULTS["churn_rate"],
    seed: int = DEFAULTS["seed"],
) -> pd.DataFrame:
    """
    Generate churn labels based on correlated risk factors.

    Churn signals (higher score = more likely to churn):
        - High last_login_days (inactive)
        - Low login_count_30d (disengaged)
        - Short tenure (new, not sticky)
        - Month-to-month contract (low commitment)
        - High monthly charges relative to engagement

    Args:
        customers_df: Customer DataFrame.
        behavior_df: Behavior DataFrame.
        target_rate: Desired churn rate (~0.15).
        seed: Random seed.

    Returns:
        DataFrame with customer_id and churn (0/1) columns.
    """
    rng = np.random.default_rng(seed + 3)
    logger.info(f"Generating churn labels (target rate={target_rate:.1%})")

    # Merge customer + behavior data
    merged = customers_df.merge(behavior_df, on="customer_id")

    # ── Compute churn risk score (0–1 scale) ───────────────────────────
    # Normalize contributing features to 0–1
    def _minmax(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-8)

    inactivity = _minmax(merged["last_login_days"].values.astype(float))
    disengagement = 1 - _minmax(merged["login_count_30d"].values.astype(float))
    short_tenure = 1 - _minmax(merged["tenure_days"].values.astype(float))
    high_charges = _minmax(merged["monthly_charges"].values.astype(float))
    month_contract = (merged["contract_type"] == "Month-to-month").astype(float).values

    # Weighted combination
    risk_score = (
        0.30 * inactivity
        + 0.25 * disengagement
        + 0.20 * short_tenure
        + 0.15 * month_contract
        + 0.10 * high_charges
    )

    # Add noise to prevent perfect separation
    risk_score += rng.normal(0, 0.08, size=len(risk_score))
    risk_score = np.clip(risk_score, 0, 1)

    # ── Threshold to hit target rate ───────────────────────────────────
    threshold = np.quantile(risk_score, 1 - target_rate)
    churn = (risk_score >= threshold).astype(int)

    actual_rate = churn.mean()
    logger.info(f"   ✅ Churn labels: {churn.sum():,}/{len(churn):,} ({actual_rate:.1%})")

    return pd.DataFrame({
        "customer_id": merged["customer_id"].values,
        "churn": churn,
        "churn_risk_score": risk_score.round(4),
    })


# ═══════════════════════════════════════════════════════════════════════════
# 5. FRAUD LABEL GENERATOR
# ═══════════════════════════════════════════════════════════════════════════


def generate_fraud_labels(
    transactions_df: pd.DataFrame,
    target_rate: float = DEFAULTS["fraud_rate"],
    seed: int = DEFAULTS["seed"],
) -> pd.DataFrame:
    """
    Generate fraud labels based on correlated anomaly signals.

    Fraud signals (higher score = more likely fraudulent):
        - High amount deviation from customer median
        - New/unfamiliar device (is_new_device)
        - Geographic mismatch (is_geo_mismatch)
        - Late-night transactions (12am–5am)

    Args:
        transactions_df: Transaction DataFrame.
        target_rate: Desired fraud rate (~0.005).
        seed: Random seed.

    Returns:
        DataFrame with transaction_id and is_fraud (0/1) columns.
    """
    rng = np.random.default_rng(seed + 4)
    logger.info(f"Generating fraud labels (target rate={target_rate:.2%})")

    df = transactions_df.copy()

    # ── Signal 1: Amount deviation from per-customer median ────────────
    customer_median_amt = df.groupby("customer_id")["amount"].transform("median")
    amount_deviation = (df["amount"] / (customer_median_amt + 1e-8)).values
    amount_deviation = np.clip(amount_deviation, 0, 50)

    def _minmax(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-8)

    amount_signal = _minmax(amount_deviation)

    # ── Signal 2: New device ───────────────────────────────────────────
    device_signal = df["is_new_device"].values.astype(float)

    # ── Signal 3: Geo mismatch ─────────────────────────────────────────
    geo_signal = df["is_geo_mismatch"].values.astype(float)

    # ── Signal 4: Late-night transaction (12am–5am) ────────────────────
    hours = pd.to_datetime(df["timestamp"]).dt.hour
    late_night = ((hours >= 0) & (hours < 5)).astype(float).values

    # ── Weighted fraud risk score ──────────────────────────────────────
    fraud_score = (
        0.40 * amount_signal
        + 0.25 * device_signal
        + 0.20 * geo_signal
        + 0.15 * late_night
    )

    # Add noise
    fraud_score += rng.normal(0, 0.03, size=len(fraud_score))
    fraud_score = np.clip(fraud_score, 0, 1)

    # ── Threshold to hit target rate ───────────────────────────────────
    threshold = np.quantile(fraud_score, 1 - target_rate)
    is_fraud = (fraud_score >= threshold).astype(int)

    actual_rate = is_fraud.mean()
    logger.info(f"   ✅ Fraud labels: {is_fraud.sum():,}/{len(is_fraud):,} ({actual_rate:.2%})")

    return pd.DataFrame({
        "transaction_id": df["transaction_id"].values,
        "is_fraud": is_fraud,
        "fraud_risk_score": fraud_score.round(6),
    })


# ═══════════════════════════════════════════════════════════════════════════
# 6. FULL DATASET ASSEMBLY
# ═══════════════════════════════════════════════════════════════════════════


def generate_all(
    n_customers: int = DEFAULTS["n_customers"],
    n_transactions: int = DEFAULTS["n_transactions"],
    churn_rate: float = DEFAULTS["churn_rate"],
    fraud_rate: float = DEFAULTS["fraud_rate"],
    seed: int = DEFAULTS["seed"],
) -> dict[str, pd.DataFrame]:
    """
    Generate all synthetic datasets and merge labels.

    Returns a dictionary with four DataFrames:
        - 'customers': customer info + behavior + churn label
        - 'transactions': transactions + fraud label
        - 'behavior': raw behavior metrics (standalone)
        - 'churn_labels': customer_id, churn, churn_risk_score
        - 'fraud_labels': transaction_id, is_fraud, fraud_risk_score

    Args:
        n_customers: Number of customers.
        n_transactions: Number of transactions.
        churn_rate: Target churn rate.
        fraud_rate: Target fraud rate.
        seed: Random seed.

    Returns:
        Dict of named DataFrames.
    """
    logger.info("=" * 60)
    logger.info("🧠 URRIS v3.5 — Synthetic Data Generation")
    logger.info("=" * 60)

    # Step 1: Generate base tables
    customers = generate_customers(n=n_customers, seed=seed)
    transactions = generate_transactions(customers, n=n_transactions, seed=seed)
    behavior = generate_behavior(customers, seed=seed)

    # Step 2: Generate labels
    churn_labels = generate_churn_labels(customers, behavior, target_rate=churn_rate, seed=seed)
    fraud_labels = generate_fraud_labels(transactions, target_rate=fraud_rate, seed=seed)

    # Step 3: Merge labels into main tables
    customers_full = customers.merge(behavior, on="customer_id").merge(
        churn_labels, on="customer_id"
    )
    transactions_full = transactions.merge(fraud_labels, on="transaction_id")

    logger.info("─" * 60)
    logger.info("📊 Generation Summary:")
    logger.info(f"   Customers:    {customers_full.shape} | Churn: {churn_labels['churn'].mean():.1%}")
    logger.info(f"   Transactions: {transactions_full.shape} | Fraud: {fraud_labels['is_fraud'].mean():.2%}")
    logger.info("─" * 60)

    return {
        "customers": customers_full,
        "transactions": transactions_full,
        "behavior": behavior,
        "churn_labels": churn_labels,
        "fraud_labels": fraud_labels,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 7. SAVE TO CSV / POSTGRESQL
# ═══════════════════════════════════════════════════════════════════════════


def save_to_csv(
    datasets: dict[str, pd.DataFrame],
    output_dir: Optional[str] = None,
) -> dict[str, Path]:
    """
    Save all generated datasets to CSV files.

    Args:
        datasets: Dict of {name: DataFrame} from generate_all().
        output_dir: Output directory. Defaults to data/raw/.

    Returns:
        Dict of {name: filepath} for saved files.
    """
    out_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = {}
    for name, df in datasets.items():
        filepath = out_dir / f"synthetic_{name}.csv"
        df.to_csv(filepath, index=False)
        saved[name] = filepath
        logger.info(f"💾 Saved: {filepath.name} ({df.shape[0]:,} rows)")

    logger.info(f"✅ All datasets saved to: {out_dir}")
    return saved


def save_to_postgres(
    datasets: dict[str, pd.DataFrame],
    if_exists: str = "replace",
) -> None:
    """
    Save generated datasets to PostgreSQL (requires running database).

    Uses the SQLAlchemy engine from src.utils.database. Each DataFrame
    is written to a table named 'synthetic_{key}'.

    Args:
        datasets: Dict of {name: DataFrame} from generate_all().
        if_exists: How to handle existing tables ('replace', 'append', 'fail').
    """
    try:
        from src.utils.database import engine

        logger.info("🐘 Saving to PostgreSQL...")

        for name, df in datasets.items():
            table_name = f"synthetic_{name}"
            df.to_sql(table_name, engine, if_exists=if_exists, index=False)
            logger.info(f"   📋 Table '{table_name}': {df.shape[0]:,} rows")

        logger.info("✅ All datasets saved to PostgreSQL")

    except Exception as e:
        logger.warning(f"⚠️  PostgreSQL save failed: {e}")
        logger.warning("   Ensure Docker is running: make docker-up")


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Generate and save all synthetic datasets:
        python -m src.data.generator
    """
    print("=" * 60)
    print("URRIS v3.5 — Synthetic Data Generator")
    print("=" * 60)

    # Generate
    datasets = generate_all()

    # Print summaries
    for name, df in datasets.items():
        print(f"\n📋 {name}: {df.shape}")
        print(f"   Columns: {list(df.columns)}")
        print(f"   Sample:\n{df.head(3).to_string(index=False)}\n")

    # Save to CSV
    saved_paths = save_to_csv(datasets)
    print("\n💾 Saved files:")
    for name, path in saved_paths.items():
        print(f"   {name}: {path}")

    # Optional: Save to PostgreSQL
    # save_to_postgres(datasets)

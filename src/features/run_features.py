# ============================================================================
# URRIS v3.5 — Feature Engineering Runner
# ============================================================================
# End-to-end orchestrator that connects all Phase 1–2 components:
#
#   Data Source → Loader → Cleaning → Preprocessing → Feature Engineering
#   → Validation → Save to /data/processed/
#
# Supports two data modes:
#   1. Synthetic (default): uses generator.py to create data on the fly
#   2. CSV: loads from data/raw/ via loader.py + cleaning.py
#   3. Kaggle: loads real Kaggle datasets from data/external/
#
# Usage:
#   python -m src.features.run_features                    # both pipelines
#   python -m src.features.run_features --pipeline churn   # churn only
#   python -m src.features.run_features --pipeline fraud   # fraud only
#   python -m src.features.run_features --source csv       # use CSV files
#   python -m src.features.run_features --source kaggle    # use Kaggle data
#   python -m src.features.run_features --n-customers 5000 # custom scale
# ============================================================================

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from loguru import logger

# ── Force UTF-8 output on Windows ─────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PIPELINE_DIR = PROJECT_ROOT / "data" / "pipelines"


# ═══════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════


def load_synthetic(n_customers: int, n_transactions: int, seed: int) -> dict:
    """
    Generate synthetic data using the generator module.

    Args:
        n_customers: Number of customers to generate.
        n_transactions: Number of transactions to generate.
        seed: Random seed for reproducibility.

    Returns:
        Dict with 'customers' and 'transactions' DataFrames.
    """
    from src.data.generator import generate_all

    logger.info(f"📦 Generating synthetic data: {n_customers:,} customers, {n_transactions:,} transactions")
    datasets = generate_all(
        n_customers=n_customers,
        n_transactions=n_transactions,
        seed=seed,
    )
    return {
        "customers": datasets["customers"],
        "transactions": datasets["transactions"],
    }


def load_csv() -> dict:
    """
    Load data from CSV files using the loader module.

    Expects files in data/raw/:
        - synthetic_customers.csv (or churn.csv)
        - synthetic_transactions.csv (or fraud.csv)

    Returns:
        Dict with 'customers' and 'transactions' DataFrames.
    """
    from src.data.loader import load_churn_data, load_fraud_data

    # Try synthetic first, then Kaggle naming convention
    churn_paths = [
        RAW_DIR / "synthetic_customers.csv",
        RAW_DIR / "churn.csv",
    ]
    fraud_paths = [
        RAW_DIR / "synthetic_transactions.csv",
        RAW_DIR / "fraud.csv",
    ]

    customers = None
    for path in churn_paths:
        if path.exists():
            customers = load_churn_data(str(path))
            logger.info(f"   Loaded customers from: {path.name}")
            break

    transactions = None
    for path in fraud_paths:
        if path.exists():
            transactions = load_fraud_data(str(path))
            logger.info(f"   Loaded transactions from: {path.name}")
            break

    if customers is None:
        logger.error(f"❌ No customer CSV found in {RAW_DIR}. Expected: {[p.name for p in churn_paths]}")
        sys.exit(1)
    if transactions is None:
        logger.error(f"❌ No transaction CSV found in {RAW_DIR}. Expected: {[p.name for p in fraud_paths]}")
        sys.exit(1)

    return {"customers": customers, "transactions": transactions}


def load_kaggle() -> dict:
    """
    Load real-world Kaggle datasets from data/external/.

    Loads:
        - Telco_customer_churn.xlsx → customer churn data
        - creditcard.csv → credit card fraud data

    Both datasets are normalized into the URRIS schema by the loader
    functions, so they work seamlessly with the feature pipelines.

    Returns:
        Dict with 'customers' and 'transactions' DataFrames.
    """
    from src.data.loader import load_kaggle_churn, load_kaggle_fraud

    logger.info("📦 Loading Kaggle datasets from data/external/")
    customers = load_kaggle_churn()
    transactions = load_kaggle_fraud()

    logger.info(f"   Customers: {customers.shape} (churn rate: {customers['churn'].mean():.2%})")
    logger.info(f"   Transactions: {transactions.shape} (fraud rate: {transactions['is_fraud'].mean():.4%})")

    return {"customers": customers, "transactions": transactions}


# ═══════════════════════════════════════════════════════════════════════════
# 2. CLEANING (only for CSV mode — synthetic data is already clean)
# ═══════════════════════════════════════════════════════════════════════════


def clean_data(data: dict, source: str) -> dict:
    """
    Apply cleaning transformations if loading from CSV.

    Synthetic data from the generator is already clean by construction.
    CSV data (Kaggle or external) needs null handling, encoding, etc.

    Args:
        data: Dict with 'customers' and 'transactions' DataFrames.
        source: 'synthetic' or 'csv'.

    Returns:
        Dict with cleaned DataFrames.
    """
    if source in ("synthetic", "kaggle"):
        logger.info(f"🧹 Skipping cleaning ({source} data is pre-clean)")
        return data

    from src.data.cleaning import clean_churn_data, clean_fraud_data

    logger.info("🧹 Cleaning CSV data...")
    data["customers"] = clean_churn_data(data["customers"])
    data["transactions"] = clean_fraud_data(data["transactions"])
    logger.info("   ✅ Cleaning complete")
    return data


# ═══════════════════════════════════════════════════════════════════════════
# 3. PIPELINE EXECUTION (Feature Engineering + Scaling)
# ═══════════════════════════════════════════════════════════════════════════


def run_churn_pipeline(customers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Execute the full churn pipeline: features → scale → validate → rank.

    Args:
        customers: Cleaned customer DataFrame.

    Returns:
        Tuple of (processed_features, importance_ranking).
    """
    from src.features.pipeline import build_pipeline, save_pipeline
    from src.features.validation import validate_and_rank

    logger.info("=" * 60)
    logger.info("🟢 CHURN PIPELINE — START")
    logger.info("=" * 60)

    # Step 1: Build & fit pipeline
    pipe = build_pipeline("churn")
    processed = pipe.fit_transform(customers)

    # Step 2: Save fitted pipeline for inference
    save_pipeline(pipe, "churn_full")

    # Step 3: Validate + feature importance
    clean, importance, report = validate_and_rank(processed, "churn")

    logger.info(report.summary())

    logger.info("🟢 CHURN PIPELINE — DONE")
    return clean, importance


def run_fraud_pipeline(transactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Execute the full fraud pipeline: features → scale → validate → rank.

    Args:
        transactions: Cleaned transaction DataFrame.

    Returns:
        Tuple of (processed_features, importance_ranking).
    """
    from src.features.pipeline import build_pipeline, save_pipeline
    from src.features.validation import validate_and_rank

    logger.info("=" * 60)
    logger.info("🔴 FRAUD PIPELINE — START")
    logger.info("=" * 60)

    # Step 1: Build & fit pipeline (RobustScaler for outlier-heavy amounts)
    pipe = build_pipeline("fraud", scaler="robust")
    processed = pipe.fit_transform(transactions)

    # Step 2: Save fitted pipeline for inference
    save_pipeline(pipe, "fraud_full")

    # Step 3: Validate + feature importance
    clean, importance, report = validate_and_rank(processed, "fraud")

    logger.info(report.summary())

    logger.info("🔴 FRAUD PIPELINE — DONE")
    return clean, importance


# ═══════════════════════════════════════════════════════════════════════════
# 4. SAVE OUTPUTS
# ═══════════════════════════════════════════════════════════════════════════


def save_outputs(
    churn_features: pd.DataFrame = None,
    churn_importance: pd.DataFrame = None,
    fraud_features: pd.DataFrame = None,
    fraud_importance: pd.DataFrame = None,
) -> None:
    """
    Save processed features and importance rankings to data/processed/.

    Files created:
        - churn_features.csv       (model-ready feature matrix)
        - churn_importance.csv     (feature ranking from LightGBM)
        - fraud_features.csv       (model-ready feature matrix)
        - fraud_importance.csv     (feature ranking from LightGBM)

    Args:
        churn_features: Processed churn DataFrame.
        churn_importance: Churn feature importance DataFrame.
        fraud_features: Processed fraud DataFrame.
        fraud_importance: Fraud feature importance DataFrame.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("💾 SAVING OUTPUTS")
    logger.info("=" * 60)

    if churn_features is not None:
        path = PROCESSED_DIR / "churn_features.csv"
        churn_features.to_csv(path, index=False)
        logger.info(f"   ✅ {path.name}: {churn_features.shape}")

    if churn_importance is not None:
        path = PROCESSED_DIR / "churn_importance.csv"
        churn_importance.to_csv(path, index=False)
        logger.info(f"   ✅ {path.name}: {churn_importance.shape}")

    if fraud_features is not None:
        path = PROCESSED_DIR / "fraud_features.csv"
        fraud_features.to_csv(path, index=False)
        logger.info(f"   ✅ {path.name}: {fraud_features.shape}")

    if fraud_importance is not None:
        path = PROCESSED_DIR / "fraud_importance.csv"
        fraud_importance.to_csv(path, index=False)
        logger.info(f"   ✅ {path.name}: {fraud_importance.shape}")

    logger.info(f"   📂 All outputs saved to: {PROCESSED_DIR}")


# ═══════════════════════════════════════════════════════════════════════════
# 5. SUMMARY PRINTER
# ═══════════════════════════════════════════════════════════════════════════


def print_summary(
    churn_features: pd.DataFrame = None,
    churn_importance: pd.DataFrame = None,
    fraud_features: pd.DataFrame = None,
    fraud_importance: pd.DataFrame = None,
    elapsed: float = 0,
) -> None:
    """Print a human-readable summary of all pipeline outputs."""
    print("\n" + "═" * 60)
    print("📊 URRIS v3.5 — Feature Engineering Summary")
    print("═" * 60)

    if churn_features is not None:
        feature_cols = [c for c in churn_features.columns if c not in ("customer_id", "churn")]
        print(f"\n🟢 CHURN")
        print(f"   Rows:     {churn_features.shape[0]:,}")
        print(f"   Features: {len(feature_cols)}")
        print(f"   Target:   churn (rate={churn_features['churn'].mean():.2%})")
        if churn_importance is not None:
            top3 = churn_importance.head(3)["feature"].tolist()
            print(f"   Top 3:    {top3}")
        print(f"\n   Sample (first 3 rows):")
        print(f"   {churn_features.head(3).to_string()}")

    if fraud_features is not None:
        feature_cols = [c for c in fraud_features.columns
                        if c not in ("transaction_id", "customer_id", "is_fraud")]
        print(f"\n🔴 FRAUD")
        print(f"   Rows:     {fraud_features.shape[0]:,}")
        print(f"   Features: {len(feature_cols)}")
        print(f"   Target:   is_fraud (rate={fraud_features['is_fraud'].mean():.4%})")
        if fraud_importance is not None:
            top3 = fraud_importance.head(3)["feature"].tolist()
            print(f"   Top 3:    {top3}")
        print(f"\n   Sample (first 3 rows):")
        print(f"   {fraud_features.head(3).to_string()}")

    print(f"\n⏱️  Total time: {elapsed:.1f}s")

    print("\n📂 Saved files:")
    print(f"   data/processed/churn_features.csv")
    print(f"   data/processed/churn_importance.csv")
    print(f"   data/processed/fraud_features.csv")
    print(f"   data/processed/fraud_importance.csv")
    print(f"   data/pipelines/churn_full.joblib")
    print(f"   data/pipelines/fraud_full.joblib")
    print("═" * 60)


# ═══════════════════════════════════════════════════════════════════════════
# 6. MAIN ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════


def run(
    pipeline: str = "both",
    source: str = "synthetic",
    n_customers: int = 10_000,
    n_transactions: int = 500_000,
    seed: int = 42,
) -> None:
    """
    Run the full feature engineering pipeline end-to-end.

    This is the main entry point. It:
        1. Loads data (synthetic or CSV)
        2. Cleans data (CSV only)
        3. Runs churn and/or fraud pipelines
        4. Validates features + computes importance
        5. Saves outputs to data/processed/
        6. Prints a summary

    Args:
        pipeline: Which pipeline to run — "churn", "fraud", or "both".
        source: Data source — "synthetic" or "csv".
        n_customers: Number of synthetic customers (ignored for csv).
        n_transactions: Number of synthetic transactions (ignored for csv).
        seed: Random seed for reproducibility.
    """
    start = time.time()

    print("═" * 60)
    print("🧠 URRIS v3.5 — Feature Engineering Runner")
    print(f"   Pipeline: {pipeline} | Source: {source} | Seed: {seed}")
    print("═" * 60)

    # ── Step 1: Load data ──────────────────────────────────────────────
    if source == "synthetic":
        data = load_synthetic(n_customers, n_transactions, seed)
    elif source == "csv":
        data = load_csv()
    elif source == "kaggle":
        data = load_kaggle()
    else:
        logger.error(f"❌ Unknown source: {source}. Use 'synthetic', 'csv', or 'kaggle'.")
        sys.exit(1)

    # ── Step 2: Clean data ─────────────────────────────────────────────
    data = clean_data(data, source)

    # ── Step 3: Run pipelines ──────────────────────────────────────────
    churn_features, churn_importance = None, None
    fraud_features, fraud_importance = None, None

    if pipeline in ("churn", "both"):
        churn_features, churn_importance = run_churn_pipeline(data["customers"])

    if pipeline in ("fraud", "both"):
        fraud_features, fraud_importance = run_fraud_pipeline(data["transactions"])

    # ── Step 4: Save outputs ───────────────────────────────────────────
    save_outputs(churn_features, churn_importance, fraud_features, fraud_importance)

    # ── Step 5: Print summary ──────────────────────────────────────────
    elapsed = time.time() - start
    print_summary(churn_features, churn_importance, fraud_features, fraud_importance, elapsed)

    logger.info(f"✅ Feature engineering complete in {elapsed:.1f}s")


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="URRIS v3.5 — Feature Engineering Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.features.run_features                       # full run (both pipelines)
  python -m src.features.run_features --pipeline churn      # churn only
  python -m src.features.run_features --pipeline fraud      # fraud only
  python -m src.features.run_features --source csv          # use CSV files
  python -m src.features.run_features --source kaggle       # use real Kaggle data
  python -m src.features.run_features --n-customers 5000    # custom scale
        """,
    )
    parser.add_argument(
        "--pipeline", choices=["churn", "fraud", "both"], default="both",
        help="Which pipeline to run (default: both)",
    )
    parser.add_argument(
        "--source", choices=["synthetic", "csv", "kaggle"], default="synthetic",
        help="Data source: 'synthetic', 'csv', or 'kaggle' (default: synthetic)",
    )
    parser.add_argument(
        "--n-customers", type=int, default=10_000,
        help="Number of synthetic customers (default: 10000)",
    )
    parser.add_argument(
        "--n-transactions", type=int, default=500_000,
        help="Number of synthetic transactions (default: 500000)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )

    args = parser.parse_args()

    run(
        pipeline=args.pipeline,
        source=args.source,
        n_customers=args.n_customers,
        n_transactions=args.n_transactions,
        seed=args.seed,
    )

# ============================================================================
# URRIS v3.5 — Batch Scoring Pipeline
# ============================================================================
# Offline batch jobs for scoring all customers (churn) and recent
# transactions (fraud), storing results to SQLite tables, and routing
# high-risk entities to action queues.
#
# Pipeline per job:
#   1. Load data (generated or from CSV)
#   2. Build features (reuse training pipeline)
#   3. Score with trained model
#   4. Apply decision engine
#   5. Store predictions + route to queues
#
# CLI:
#   python -m src.batch.batch_scoring                     # both jobs
#   python -m src.batch.batch_scoring --job churn         # churn only
#   python -m src.batch.batch_scoring --job fraud         # fraud only
#   python -m src.batch.batch_scoring --schedule          # run on interval
# ============================================================================

import sys
import json
import time
import sqlite3
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

# ── Force UTF-8 on Windows ────────────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
BATCH_DB = DATA_DIR / "batch_results.db"


# ═══════════════════════════════════════════════════════════════════════════
# DATABASE LAYER
# ═══════════════════════════════════════════════════════════════════════════


class BatchStore:
    """
    SQLite store for batch scoring results and action queues.

    Tables:
        churn_predictions  — scored customers
        fraud_predictions  — scored transactions
        retention_queue    — high-churn customers needing action
        fraud_queue        — high-fraud transactions needing review
        batch_runs         — execution metadata
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = str(db_path or BATCH_DB)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _init_tables(self) -> None:
        """Create all batch tables."""
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS churn_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    customer_id TEXT NOT NULL,
                    probability REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    action TEXT NOT NULL,
                    priority INTEGER,
                    scored_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fraud_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    transaction_id TEXT,
                    customer_id TEXT,
                    amount REAL,
                    probability REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    action TEXT NOT NULL,
                    priority INTEGER,
                    scored_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS retention_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    customer_id TEXT NOT NULL,
                    probability REAL NOT NULL,
                    action TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    reason TEXT,
                    status TEXT DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fraud_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    transaction_id TEXT,
                    customer_id TEXT,
                    amount REAL,
                    probability REAL NOT NULL,
                    action TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    reason TEXT,
                    status TEXT DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS batch_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL UNIQUE,
                    job_type TEXT NOT NULL,
                    records_scored INTEGER,
                    high_risk_count INTEGER,
                    queue_count INTEGER,
                    duration_seconds REAL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_churn_batch ON churn_predictions(batch_id);
                CREATE INDEX IF NOT EXISTS idx_fraud_batch ON fraud_predictions(batch_id);
                CREATE INDEX IF NOT EXISTS idx_ret_queue ON retention_queue(status, priority);
                CREATE INDEX IF NOT EXISTS idx_fraud_queue ON fraud_queue(status, priority);
            """)

    def insert_churn_predictions(self, batch_id: str, records: list[dict]) -> int:
        """Bulk insert churn predictions. Returns row count."""
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """INSERT INTO churn_predictions
                   (batch_id, customer_id, probability, risk_level, action, priority, scored_at)
                   VALUES (:batch_id, :customer_id, :probability, :risk_level, :action, :priority, :scored_at)""",
                records,
            )
        return len(records)

    def insert_fraud_predictions(self, batch_id: str, records: list[dict]) -> int:
        """Bulk insert fraud predictions. Returns row count."""
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """INSERT INTO fraud_predictions
                   (batch_id, transaction_id, customer_id, amount, probability,
                    risk_level, action, priority, scored_at)
                   VALUES (:batch_id, :transaction_id, :customer_id, :amount,
                    :probability, :risk_level, :action, :priority, :scored_at)""",
                records,
            )
        return len(records)

    def insert_retention_queue(self, batch_id: str, items: list[dict]) -> int:
        """Push high-churn customers to the retention queue."""
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """INSERT INTO retention_queue
                   (batch_id, customer_id, probability, action, priority, reason, created_at)
                   VALUES (:batch_id, :customer_id, :probability, :action, :priority, :reason, :created_at)""",
                items,
            )
        return len(items)

    def insert_fraud_queue(self, batch_id: str, items: list[dict]) -> int:
        """Push high-fraud transactions to the fraud queue."""
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """INSERT INTO fraud_queue
                   (batch_id, transaction_id, customer_id, amount, probability,
                    action, priority, reason, created_at)
                   VALUES (:batch_id, :transaction_id, :customer_id, :amount,
                    :probability, :action, :priority, :reason, :created_at)""",
                items,
            )
        return len(items)

    def log_batch_run(self, run: dict) -> None:
        """Log batch execution metadata."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO batch_runs
                   (batch_id, job_type, records_scored, high_risk_count,
                    queue_count, duration_seconds, started_at, completed_at)
                   VALUES (:batch_id, :job_type, :records_scored, :high_risk_count,
                    :queue_count, :duration_seconds, :started_at, :completed_at)""",
                run,
            )

    def get_queue(self, queue: str, status: str = "pending", limit: int = 50) -> list[dict]:
        """Retrieve items from a queue."""
        table = "retention_queue" if queue == "retention" else "fraud_queue"
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT * FROM {table} WHERE status = ? ORDER BY priority, probability DESC LIMIT ?",
                (status, limit),
            ).fetchall()
            return [dict(r) for r in rows]


# ═══════════════════════════════════════════════════════════════════════════
# CHURN BATCH JOB
# ═══════════════════════════════════════════════════════════════════════════


def run_churn_batch(
    store: Optional[BatchStore] = None,
    n_customers: int = 5_000,
    seed: int = 42,
) -> dict:
    """
    Batch-score all customers for churn risk.

    Steps:
        1. Generate/load customer data
        2. Build churn features via the training pipeline
        3. Score each customer with the trained model
        4. Apply decision engine to each score
        5. Store all predictions
        6. Route high-risk customers to retention_queue

    Args:
        store: BatchStore instance (creates default if None).
        n_customers: Number of customers to score.
        seed: Random seed for data generation.

    Returns:
        Summary dict with counts and timing.
    """
    from src.data.generator import generate_all
    from src.features.pipeline import build_pipeline, extract_features_and_target
    from src.api.dependencies import get_model_manager
    from src.decisioning.policy_engine import decide_churn_action

    store = store or BatchStore()
    batch_id = f"churn_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    now = datetime.now(timezone.utc).isoformat()
    start = time.time()

    logger.info("=" * 55)
    logger.info(f"  BATCH JOB: Churn Scoring [{batch_id}]")
    logger.info("=" * 55)

    # ── Step 1: Load data ──────────────────────────────────────────────
    logger.info("  Loading customer data...")
    datasets = generate_all(n_customers=n_customers, n_transactions=1000, seed=seed)

    # ── Step 2: Build features ─────────────────────────────────────────
    logger.info("  Building churn features...")
    pipe = build_pipeline("churn")
    processed = pipe.fit_transform(datasets["customers"])
    X, y = extract_features_and_target(processed, "churn")
    logger.info(f"  Features: {X.shape}")

    # ── Step 3: Score ──────────────────────────────────────────────────
    logger.info("  Scoring with trained model...")
    manager = get_model_manager()
    model = manager.get_model("churn")
    probas = model.predict_proba(X)[:, 1]
    logger.info(f"  Scored {len(probas):,} customers")

    # ── Step 4: Decide + store ─────────────────────────────────────────
    logger.info("  Applying decision engine...")
    customer_ids = (
        processed["customer_id"].tolist()
        if "customer_id" in processed.columns
        else [f"cust_{i:05d}" for i in range(len(probas))]
    )

    # Assign customer value based on total charges
    values = processed.get("rfm_monetary", pd.Series([0] * len(probas)))
    value_labels = pd.cut(
        values, bins=[-1, 500, 2000, float("inf")], labels=["low", "medium", "high"]
    ).astype(str).tolist()

    predictions = []
    queue_items = []

    for i, (cid, proba, value) in enumerate(zip(customer_ids, probas, value_labels)):
        decision = decide_churn_action(float(proba), value)

        predictions.append({
            "batch_id": batch_id,
            "customer_id": str(cid),
            "probability": round(float(proba), 6),
            "risk_level": decision.risk_level,
            "action": decision.action,
            "priority": decision.priority,
            "scored_at": now,
        })

        # Route high-risk to retention queue
        if decision.risk_level in ("critical", "high"):
            queue_items.append({
                "batch_id": batch_id,
                "customer_id": str(cid),
                "probability": round(float(proba), 6),
                "action": decision.action,
                "priority": decision.priority,
                "reason": decision.reason,
                "created_at": now,
            })

    # ── Step 5: Persist ────────────────────────────────────────────────
    logger.info("  Writing to database...")
    store.insert_churn_predictions(batch_id, predictions)
    queue_count = 0
    if queue_items:
        queue_count = store.insert_retention_queue(batch_id, queue_items)

    elapsed = time.time() - start

    # ── Step 6: Log run metadata ───────────────────────────────────────
    summary = {
        "batch_id": batch_id,
        "job_type": "churn",
        "records_scored": len(predictions),
        "high_risk_count": sum(1 for p in predictions if p["risk_level"] in ("critical", "high")),
        "queue_count": queue_count,
        "duration_seconds": round(elapsed, 2),
        "started_at": now,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    store.log_batch_run(summary)

    logger.info(f"  Scored:     {summary['records_scored']:,} customers")
    logger.info(f"  High risk:  {summary['high_risk_count']:,}")
    logger.info(f"  Queued:     {summary['queue_count']:,} for retention")
    logger.info(f"  Duration:   {elapsed:.2f}s")
    logger.info("=" * 55)

    return summary


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD BATCH JOB
# ═══════════════════════════════════════════════════════════════════════════


def run_fraud_batch(
    store: Optional[BatchStore] = None,
    n_transactions: int = 50_000,
    seed: int = 42,
) -> dict:
    """
    Batch-score recent transactions for fraud.

    Steps:
        1. Generate/load transaction data
        2. Build fraud features via the training pipeline
        3. Score each transaction
        4. Apply decision engine (with amount-based escalation)
        5. Store all predictions
        6. Route high-risk to fraud_queue

    Args:
        store: BatchStore instance.
        n_transactions: Number of transactions to score.
        seed: Random seed.

    Returns:
        Summary dict.
    """
    from src.data.generator import generate_all
    from src.features.pipeline import build_pipeline, extract_features_and_target
    from src.api.dependencies import get_model_manager
    from src.decisioning.policy_engine import decide_fraud_action

    store = store or BatchStore()
    batch_id = f"fraud_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    now = datetime.now(timezone.utc).isoformat()
    start = time.time()

    logger.info("=" * 55)
    logger.info(f"  BATCH JOB: Fraud Scoring [{batch_id}]")
    logger.info("=" * 55)

    # ── Step 1: Load data ──────────────────────────────────────────────
    logger.info("  Loading transaction data...")
    datasets = generate_all(n_customers=1000, n_transactions=n_transactions, seed=seed)
    txn_df = datasets["transactions"]

    # ── Step 2: Build features ─────────────────────────────────────────
    logger.info("  Building fraud features...")
    pipe = build_pipeline("fraud", scaler="robust")
    processed = pipe.fit_transform(txn_df)
    X, y = extract_features_and_target(processed, "fraud")
    logger.info(f"  Features: {X.shape}")

    # ── Step 3: Score ──────────────────────────────────────────────────
    logger.info("  Scoring with trained model...")
    manager = get_model_manager()
    model = manager.get_model("fraud")
    probas = model.predict_proba(X)[:, 1]
    logger.info(f"  Scored {len(probas):,} transactions")

    # ── Step 4: Decide + store ─────────────────────────────────────────
    logger.info("  Applying decision engine...")
    txn_ids = (
        processed["transaction_id"].tolist()
        if "transaction_id" in processed.columns
        else [f"txn_{i:06d}" for i in range(len(probas))]
    )
    cust_ids = (
        processed["customer_id"].tolist()
        if "customer_id" in processed.columns
        else ["unknown"] * len(probas)
    )
    amounts = (
        txn_df["amount"].tolist()
        if "amount" in txn_df.columns
        else [0.0] * len(probas)
    )

    predictions = []
    queue_items = []

    for i, (tid, cid, amt, proba) in enumerate(zip(txn_ids, cust_ids, amounts, probas)):
        decision = decide_fraud_action(float(proba), amount=float(amt))

        predictions.append({
            "batch_id": batch_id,
            "transaction_id": str(tid),
            "customer_id": str(cid),
            "amount": round(float(amt), 2),
            "probability": round(float(proba), 6),
            "risk_level": decision.risk_level,
            "action": decision.action,
            "priority": decision.priority,
            "scored_at": now,
        })

        # Route to fraud queue
        if decision.risk_level in ("critical", "high"):
            queue_items.append({
                "batch_id": batch_id,
                "transaction_id": str(tid),
                "customer_id": str(cid),
                "amount": round(float(amt), 2),
                "probability": round(float(proba), 6),
                "action": decision.action,
                "priority": decision.priority,
                "reason": decision.reason,
                "created_at": now,
            })

    # ── Step 5: Persist ────────────────────────────────────────────────
    logger.info("  Writing to database...")
    store.insert_fraud_predictions(batch_id, predictions)
    queue_count = 0
    if queue_items:
        queue_count = store.insert_fraud_queue(batch_id, queue_items)

    elapsed = time.time() - start

    summary = {
        "batch_id": batch_id,
        "job_type": "fraud",
        "records_scored": len(predictions),
        "high_risk_count": sum(1 for p in predictions if p["risk_level"] in ("critical", "high")),
        "queue_count": queue_count,
        "duration_seconds": round(elapsed, 2),
        "started_at": now,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    store.log_batch_run(summary)

    logger.info(f"  Scored:     {summary['records_scored']:,} transactions")
    logger.info(f"  High risk:  {summary['high_risk_count']:,}")
    logger.info(f"  Queued:     {summary['queue_count']:,} for fraud review")
    logger.info(f"  Duration:   {elapsed:.2f}s")
    logger.info("=" * 55)

    return summary


# ═══════════════════════════════════════════════════════════════════════════
# BATCH SUMMARY
# ═══════════════════════════════════════════════════════════════════════════


def print_batch_summary(results: list[dict]) -> None:
    """Print a summary of all batch runs."""
    print(f"\n{'='*55}")
    print(f"  URRIS v3.5 — Batch Scoring Summary")
    print(f"{'='*55}")

    total_scored = 0
    total_queued = 0
    total_time = 0

    for r in results:
        total_scored += r["records_scored"]
        total_queued += r["queue_count"]
        total_time += r["duration_seconds"]

        print(f"\n  {r['job_type'].upper()} [{r['batch_id']}]")
        print(f"    Scored:     {r['records_scored']:>8,}")
        print(f"    High risk:  {r['high_risk_count']:>8,} "
              f"({r['high_risk_count']/max(r['records_scored'],1)*100:.1f}%)")
        print(f"    Queued:     {r['queue_count']:>8,}")
        print(f"    Duration:   {r['duration_seconds']:>8.2f}s")

    print(f"\n  TOTALS:")
    print(f"    Records:    {total_scored:>8,}")
    print(f"    Queued:     {total_queued:>8,}")
    print(f"    Duration:   {total_time:>8.2f}s")
    print(f"{'='*55}\n")


# ═══════════════════════════════════════════════════════════════════════════
# SCHEDULER STUB
# ═══════════════════════════════════════════════════════════════════════════


def start_scheduler(interval_minutes: int = 60) -> None:
    """
    Start a simple periodic scheduler for batch jobs.

    Uses APScheduler if available, falls back to a basic sleep loop.
    In production, replace with Airflow / Celery / cron.

    Args:
        interval_minutes: Minutes between batch runs.
    """
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.interval import IntervalTrigger

        scheduler = BlockingScheduler()

        def _run_all():
            store = BatchStore()
            results = []
            results.append(run_churn_batch(store=store, n_customers=5000))
            results.append(run_fraud_batch(store=store, n_transactions=50000))
            print_batch_summary(results)

        scheduler.add_job(
            _run_all,
            IntervalTrigger(minutes=interval_minutes),
            id="batch_scoring",
            name="URRIS Batch Scoring",
        )

        logger.info(f"  Scheduler started (every {interval_minutes} min)")
        logger.info("  Press Ctrl+C to stop")
        scheduler.start()

    except ImportError:
        logger.warning("  APScheduler not installed. Using simple loop.")
        logger.info(f"  Running every {interval_minutes} minutes (Ctrl+C to stop)")

        import signal

        running = True

        def _stop(sig, frame):
            nonlocal running
            running = False
            logger.info("  Scheduler stopped.")

        signal.signal(signal.SIGINT, _stop)

        while running:
            store = BatchStore()
            results = []
            results.append(run_churn_batch(store=store, n_customers=5000))
            results.append(run_fraud_batch(store=store, n_transactions=50000))
            print_batch_summary(results)

            if running:
                logger.info(f"  Next run in {interval_minutes} minutes...")
                time.sleep(interval_minutes * 60)


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="URRIS v3.5 — Batch Scoring Pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--job", choices=["churn", "fraud", "both"], default="both",
        help="Which batch job to run (default: both)",
    )
    parser.add_argument(
        "--n-customers", type=int, default=5_000,
        help="Number of customers to score (default: 5000)",
    )
    parser.add_argument(
        "--n-transactions", type=int, default=50_000,
        help="Number of transactions to score (default: 50000)",
    )
    parser.add_argument(
        "--schedule", action="store_true",
        help="Run on a repeating schedule",
    )
    parser.add_argument(
        "--interval", type=int, default=60,
        help="Schedule interval in minutes (default: 60)",
    )

    args = parser.parse_args()

    if args.schedule:
        start_scheduler(interval_minutes=args.interval)
    else:
        store = BatchStore()
        results = []

        if args.job in ("churn", "both"):
            results.append(run_churn_batch(
                store=store, n_customers=args.n_customers,
            ))

        if args.job in ("fraud", "both"):
            results.append(run_fraud_batch(
                store=store, n_transactions=args.n_transactions,
            ))

        print_batch_summary(results)

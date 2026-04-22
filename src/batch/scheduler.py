# ============================================================================
# URRIS v3.5 — Lightweight Job Scheduler (APScheduler)
# ============================================================================
# Schedules recurring MLOps tasks without heavy Airflow:
#
#   Daily:
#     - Drift report (churn + fraud)
#     - Batch scoring
#
#   Weekly:
#     - Automated retraining (trigger=auto)
#
# CLI:
#   python -m src.batch.scheduler                # start scheduler
#   python -m src.batch.scheduler --once drift   # run drift once and exit
#   python -m src.batch.scheduler --once retrain # run retrain once and exit
#   python -m src.batch.scheduler --once batch   # run batch once and exit
# ============================================================================

import sys
import signal
import argparse
import traceback
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── Configure loguru for scheduler ─────────────────────────────────────────
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger.add(
    str(LOG_DIR / "scheduler_{time:YYYY-MM-DD}.log"),
    rotation="1 day", retention="30 days",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {message}",
    level="INFO",
)


# ═══════════════════════════════════════════════════════════════════════════
# JOB DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════


def job_drift_report():
    """Daily: Run drift detection for both churn and fraud models."""
    logger.info("=" * 55)
    logger.info("  [SCHEDULER] Drift Report — STARTED")
    logger.info("=" * 55)

    try:
        from src.monitoring.drift import run_drift_check

        for model_type in ["churn", "fraud"]:
            logger.info(f"  Running drift check: {model_type}...")
            result = run_drift_check(
                model_type=model_type,
                n_reference=2000,
                n_current=500,
            )
            alert = result.get("alert", {})
            level = alert.get("level", "unknown")
            logger.info(f"  {model_type.upper()} drift: {level} "
                        f"(share: {result.get('drift_share', 0):.2%})")

            if level == "critical":
                logger.error(f"  🚨 CRITICAL DRIFT: {model_type} — {alert.get('message')}")

        logger.info("  [SCHEDULER] Drift Report — COMPLETED")

    except Exception as e:
        logger.error(f"  [SCHEDULER] Drift Report — FAILED: {e}")
        logger.error(traceback.format_exc())


def job_batch_scoring():
    """Daily: Run batch scoring for churn and fraud."""
    logger.info("=" * 55)
    logger.info("  [SCHEDULER] Batch Scoring — STARTED")
    logger.info("=" * 55)

    try:
        from src.batch.batch_scoring import run_churn_batch, run_fraud_batch

        logger.info("  Running churn batch...")
        churn_result = run_churn_batch()
        logger.info(f"  Churn: {churn_result.get('records_scored', 0)} scored, "
                     f"{churn_result.get('high_risk', 0)} high risk")

        logger.info("  Running fraud batch...")
        fraud_result = run_fraud_batch()
        logger.info(f"  Fraud: {fraud_result.get('records_scored', 0)} scored, "
                     f"{fraud_result.get('high_risk', 0)} high risk")

        logger.info("  [SCHEDULER] Batch Scoring — COMPLETED")

    except Exception as e:
        logger.error(f"  [SCHEDULER] Batch Scoring — FAILED: {e}")
        logger.error(traceback.format_exc())


def job_retrain():
    """Weekly: Run automated retraining with trigger evaluation."""
    logger.info("=" * 55)
    logger.info("  [SCHEDULER] Retraining — STARTED")
    logger.info("=" * 55)

    try:
        from src.models.retrain import run_retrain

        for task in ["churn", "fraud"]:
            logger.info(f"  Retraining {task}...")
            result = run_retrain(
                task=task,
                trigger="auto",
                skip_tuning=True,  # Faster for scheduled runs
            )
            status = result.get("status", "unknown")
            logger.info(f"  {task.upper()}: {status}")

            if status == "promoted":
                logger.info(f"  ✅ New {task} model deployed!")
            elif status == "skipped":
                logger.info(f"  ⏭️  No retraining needed for {task}")

        logger.info("  [SCHEDULER] Retraining — COMPLETED")

    except Exception as e:
        logger.error(f"  [SCHEDULER] Retraining — FAILED: {e}")
        logger.error(traceback.format_exc())


# ═══════════════════════════════════════════════════════════════════════════
# SCHEDULER SETUP
# ═══════════════════════════════════════════════════════════════════════════


def create_scheduler():
    """
    Create and configure the APScheduler instance.

    Schedule:
        - Drift report:   daily at 02:00 UTC
        - Batch scoring:  daily at 03:00 UTC
        - Retraining:     weekly on Sunday at 04:00 UTC
    """
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED

    scheduler = BlockingScheduler(timezone="UTC")

    # ── Daily: Drift Report ────────────────────────────────────────────
    scheduler.add_job(
        job_drift_report,
        trigger="cron",
        hour=2, minute=0,
        id="drift_report",
        name="Daily Drift Report",
        misfire_grace_time=3600,
        coalesce=True,
        max_instances=1,
    )

    # ── Daily: Batch Scoring ───────────────────────────────────────────
    scheduler.add_job(
        job_batch_scoring,
        trigger="cron",
        hour=3, minute=0,
        id="batch_scoring",
        name="Daily Batch Scoring",
        misfire_grace_time=3600,
        coalesce=True,
        max_instances=1,
    )

    # ── Weekly: Retraining (Sunday 04:00 UTC) ──────────────────────────
    scheduler.add_job(
        job_retrain,
        trigger="cron",
        day_of_week="sun",
        hour=4, minute=0,
        id="weekly_retrain",
        name="Weekly Retraining",
        misfire_grace_time=7200,
        coalesce=True,
        max_instances=1,
    )

    # ── Event listeners ────────────────────────────────────────────────
    def on_job_executed(event):
        logger.info(f"  [SCHEDULER] Job {event.job_id} completed successfully")

    def on_job_error(event):
        logger.error(f"  [SCHEDULER] Job {event.job_id} FAILED: {event.exception}")
        logger.error(f"  Traceback: {event.traceback}")

    scheduler.add_listener(on_job_executed, EVENT_JOB_EXECUTED)
    scheduler.add_listener(on_job_error, EVENT_JOB_ERROR)

    return scheduler


def list_jobs(scheduler) -> list[dict]:
    """List all scheduled jobs with their next run times."""
    jobs = []
    for job in scheduler.get_jobs():
        jobs.append({
            "id": job.id,
            "name": job.name,
            "next_run": str(job.next_run_time) if job.next_run_time else "paused",
            "trigger": str(job.trigger),
        })
    return jobs


# ═══════════════════════════════════════════════════════════════════════════
# ONE-SHOT RUNNER
# ═══════════════════════════════════════════════════════════════════════════


def run_once(job_name: str) -> None:
    """Run a single job immediately and exit."""
    jobs = {
        "drift": job_drift_report,
        "batch": job_batch_scoring,
        "retrain": job_retrain,
    }

    if job_name not in jobs:
        logger.error(f"Unknown job: {job_name}. Options: {list(jobs.keys())}")
        return

    logger.info(f"  Running {job_name} once...")
    jobs[job_name]()
    logger.info(f"  Done.")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="URRIS v3.5 — Job Scheduler",
    )
    parser.add_argument(
        "--once", choices=["drift", "batch", "retrain"],
        help="Run a single job once and exit",
    )

    args = parser.parse_args()

    if args.once:
        run_once(args.once)
    else:
        print("=" * 55)
        print("  URRIS v3.5 — Scheduler")
        print("  Press Ctrl+C to stop")
        print("=" * 55)

        scheduler = create_scheduler()

        # Print scheduled jobs
        for job_info in list_jobs(scheduler):
            print(f"  {job_info['name']:<25} next: {job_info['next_run']}")

        print("=" * 55)

        # Graceful shutdown
        def shutdown(signum, frame):
            logger.info("  [SCHEDULER] Shutting down...")
            scheduler.shutdown(wait=False)

        signal.signal(signal.SIGINT, shutdown)
        signal.signal(signal.SIGTERM, shutdown)

        scheduler.start()

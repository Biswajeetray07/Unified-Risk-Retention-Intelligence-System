# ============================================================================
# src/batch/ — Batch Processing Layer
# ============================================================================
# Responsibilities:
#   - Offline batch scoring for churn and fraud
#   - Action queue routing (retention_queue, fraud_queue)
#   - Execution tracking (batch_runs table)
#   - Scheduler integration (APScheduler stub)
# ============================================================================

from src.batch.batch_scoring import (
    BatchStore,
    run_churn_batch,
    run_fraud_batch,
    print_batch_summary,
    start_scheduler,
)

__all__ = [
    "BatchStore",
    "run_churn_batch",
    "run_fraud_batch",
    "print_batch_summary",
    "start_scheduler",
]

# ============================================================================
# URRIS v3.5 — Automated Retraining System
# ============================================================================
# Trigger-based retraining with promotion gating:
#
#   Triggers:
#     1. Scheduled (weekly / configurable)
#     2. Drift detected (from monitoring.drift)
#     3. Performance drop (from monitoring.performance)
#
#   Pipeline:
#     Load new data → Preprocess → Features → Train → Evaluate →
#     Compare vs current → Promote if better → Log to MLflow
#
#   Promotion Rule:
#     New model replaces current if AUC improves OR business profit improves.
#
# CLI:
#   python -m src.models.retrain                          # auto-detect trigger
#   python -m src.models.retrain --trigger scheduled
#   python -m src.models.retrain --trigger drift
#   python -m src.models.retrain --trigger performance
#   python -m src.models.retrain --task churn --skip-tuning
# ============================================================================

import sys
import json
import time
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from loguru import logger

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "data" / "models"
RETRAIN_LOG = PROJECT_ROOT / "data" / "retrain_log.json"


# ═══════════════════════════════════════════════════════════════════════════
# TRIGGER EVALUATION
# ═══════════════════════════════════════════════════════════════════════════


def evaluate_triggers(
    model_type: str = "churn",
    drift_threshold: float = 0.3,
    auc_drop_threshold: float = 0.05,
    perf_db_path: Optional[str] = None,
) -> dict:
    """
    Evaluate all retraining triggers and return which fired.

    Args:
        model_type: "churn" or "fraud".
        drift_threshold: Drift share above which retraining is triggered.
        auc_drop_threshold: AUC drop below baseline to trigger retraining.
        perf_db_path: Override performance DB path.

    Returns:
        Dict with trigger status and reasons.
    """
    triggers = {
        "should_retrain": False,
        "reasons": [],
        "trigger_type": None,
        "details": {},
    }

    # ── Check drift ────────────────────────────────────────────────────
    try:
        from src.monitoring.drift import run_drift_check

        drift_result = run_drift_check(
            model_type=model_type, n_reference=2000, n_current=500, seed=42
        )
        drift_alert = drift_result.get("alert", {})

        if drift_alert.get("level") == "critical":
            triggers["should_retrain"] = True
            triggers["reasons"].append(
                f"Drift detected: {drift_result.get('drift_share', 0):.0%} features drifted"
            )
            triggers["trigger_type"] = "drift"
            triggers["details"]["drift"] = {
                "level": drift_alert["level"],
                "drift_share": drift_result.get("drift_share", 0),
                "drifted_features": drift_result.get("drifted_features", []),
            }
    except Exception as e:
        logger.warning(f"  Drift check skipped: {e}")

    # ── Check performance degradation ──────────────────────────────────
    try:
        from src.monitoring.performance import get_rolling_metrics, BASELINES

        rolling = get_rolling_metrics(
            model_type=model_type, window=7, db_path=perf_db_path
        )

        if rolling.get("n_evaluations", 0) > 0:
            avg_auc = rolling.get("avg_auc", 0)
            baseline_auc = BASELINES.get(model_type, {}).get("auc", 0)

            if baseline_auc - avg_auc > auc_drop_threshold:
                triggers["should_retrain"] = True
                triggers["reasons"].append(
                    f"Performance drop: AUC {avg_auc:.4f} vs baseline {baseline_auc:.4f} "
                    f"(delta: {avg_auc - baseline_auc:+.4f})"
                )
                triggers["trigger_type"] = triggers["trigger_type"] or "performance"
                triggers["details"]["performance"] = {
                    "avg_auc": avg_auc,
                    "baseline_auc": baseline_auc,
                    "n_degraded": rolling.get("n_degraded", 0),
                    "trend": rolling.get("trend", "unknown"),
                }
    except Exception as e:
        logger.warning(f"  Performance check skipped: {e}")

    return triggers


# ═══════════════════════════════════════════════════════════════════════════
# CURRENT MODEL LOADER
# ═══════════════════════════════════════════════════════════════════════════


def load_current_model(model_type: str) -> Optional[object]:
    """Load the currently deployed model from disk."""
    model_path = MODEL_DIR / f"best_{model_type}.joblib"
    if model_path.exists():
        model = joblib.load(model_path)
        logger.info(f"  Loaded current {model_type} model: {model_path}")
        return model
    logger.info(f"  No current {model_type} model found — first training.")
    return None


def evaluate_model(model, X_test, y_test, model_type: str) -> dict:
    """Evaluate a model and return metrics + business profit."""
    from src.models.evaluate import full_evaluate
    return full_evaluate(model, X_test, y_test, f"retrain_{model_type}", model_type)


# ═══════════════════════════════════════════════════════════════════════════
# PROMOTION LOGIC
# ═══════════════════════════════════════════════════════════════════════════


def should_promote(
    new_metrics: dict,
    current_metrics: Optional[dict],
    min_auc_improvement: float = 0.0,
) -> dict:
    """
    Decide whether the new model should replace the current one.

    Promotion criteria (OR logic):
      1. AUC improves (or matches) vs current
      2. Business profit improves vs current
      3. No current model exists (first deployment)

    Args:
        new_metrics: Evaluation dict for the candidate model.
        current_metrics: Evaluation dict for the current model (None if first).
        min_auc_improvement: Minimum AUC improvement required (default: 0).

    Returns:
        Dict with promote decision, reason, and metric comparison.
    """
    # First deployment — always promote
    if current_metrics is None:
        return {
            "promote": True,
            "reason": "No existing model. First deployment.",
            "comparison": None,
        }

    new_auc = new_metrics.get("auc_roc", 0)
    cur_auc = current_metrics.get("auc_roc", 0)
    auc_delta = new_auc - cur_auc

    new_profit = new_metrics.get("net_profit_optimized",
                                 new_metrics.get("net_profit_default", 0))
    cur_profit = current_metrics.get("net_profit_optimized",
                                     current_metrics.get("net_profit_default", 0))
    profit_delta = new_profit - cur_profit

    comparison = {
        "new_auc": round(new_auc, 6),
        "current_auc": round(cur_auc, 6),
        "auc_delta": round(auc_delta, 6),
        "new_profit": round(new_profit, 2),
        "current_profit": round(cur_profit, 2),
        "profit_delta": round(profit_delta, 2),
    }

    # Check promotion criteria
    auc_improved = auc_delta >= min_auc_improvement
    profit_improved = profit_delta > 0

    if auc_improved:
        return {
            "promote": True,
            "reason": f"AUC improved: {cur_auc:.4f} → {new_auc:.4f} (+{auc_delta:.4f})",
            "comparison": comparison,
        }
    elif profit_improved:
        return {
            "promote": True,
            "reason": f"Profit improved: ${cur_profit:,.0f} → ${new_profit:,.0f} "
                      f"(+${profit_delta:,.0f})",
            "comparison": comparison,
        }
    else:
        return {
            "promote": False,
            "reason": f"No improvement. AUC: {auc_delta:+.4f}, Profit: ${profit_delta:+,.0f}",
            "comparison": comparison,
        }


# ═══════════════════════════════════════════════════════════════════════════
# RETRAIN LOG
# ═══════════════════════════════════════════════════════════════════════════


def log_retrain(entry: dict) -> None:
    """Append a retrain event to the JSON log."""
    RETRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)

    log = []
    if RETRAIN_LOG.exists():
        try:
            log = json.loads(RETRAIN_LOG.read_text())
        except (json.JSONDecodeError, OSError):
            log = []

    log.append(entry)
    RETRAIN_LOG.write_text(json.dumps(log, indent=2, default=str))
    logger.info(f"  Retrain log updated: {RETRAIN_LOG}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN: RETRAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════


def run_retrain(
    task: str = "churn",
    trigger: str = "scheduled",
    skip_tuning: bool = False,
    force: bool = False,
    n_customers: int = 5000,
    n_transactions: int = 50000,
    seed: int = None,
) -> dict:
    """
    Execute a full retraining pipeline with promotion gating.

    Args:
        task: "churn" or "fraud".
        trigger: "scheduled", "drift", "performance", or "manual".
        skip_tuning: Skip Optuna hyperparameter search.
        force: Force retraining even if no trigger fires.
        n_customers: Synthetic customer count.
        n_transactions: Synthetic transaction count.
        seed: Random seed (defaults to time-based for fresh data).

    Returns:
        Dict with retrain results, promotion decision, and metrics.
    """
    start_time = time.time()
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    seed = seed or int(time.time()) % 100000

    logger.info("=" * 60)
    logger.info(f"  URRIS v3.5 — RETRAINING [{task.upper()}]")
    logger.info(f"  Trigger: {trigger} | Seed: {seed}")
    logger.info(f"  Time: {timestamp}")
    logger.info("=" * 60)

    # ── Step 1: Check triggers ─────────────────────────────────────────
    if trigger == "auto":
        trigger_result = evaluate_triggers(model_type=task)
        if not trigger_result["should_retrain"] and not force:
            logger.info("  ✅ No retraining needed. All triggers clear.")
            return {
                "status": "skipped",
                "reason": "No triggers fired.",
                "triggers": trigger_result,
            }
        trigger = trigger_result.get("trigger_type") or "auto"
        reasons = trigger_result.get("reasons", [])
        logger.info(f"  🔄 Retraining triggered: {reasons}")
    else:
        reasons = [f"Manual trigger: {trigger}"]

    # ── Step 2: Load current model for comparison ──────────────────────
    current_model = load_current_model(task)

    # ── Step 3: Run training pipeline ──────────────────────────────────
    logger.info("  Running training pipeline...")

    from src.models.run_training import (
        step_load_data, step_build_features, step_train_baselines,
        step_train_advanced, step_tune_models, step_evaluate_all,
        step_log_mlflow, DEFAULT_CONFIG,
    )

    config = {
        **DEFAULT_CONFIG,
        "n_customers": n_customers,
        "n_transactions": n_transactions,
        "seed": seed,
        "n_trials_churn": 15,  # Fewer trials for retrain
        "n_trials_fraud": 15,
        "log_mlflow": True,
        "save_models": False,  # We handle saving via promotion
    }

    datasets = step_load_data(config)
    features = step_build_features(datasets)

    tasks_list = [task]
    baseline_results = step_train_baselines(features, tasks_list)
    advanced_results = step_train_advanced(features, tasks_list)

    tuned_results = {}
    if not skip_tuning:
        tuned_results = step_tune_models(features, tasks_list, config)

    all_results = {**baseline_results, **advanced_results, **tuned_results}
    evaluations = step_evaluate_all(all_results, tasks_list)

    # ── Step 4: Find new best model ────────────────────────────────────
    from src.models.evaluate import select_best_model

    best_name, best_eval = select_best_model(evaluations, "net_profit_optimized")
    new_model = all_results[best_name]["model"]
    new_splits = all_results[best_name]["splits"]

    logger.info(f"  New best: {best_name} (AUC: {best_eval['auc_roc']:.4f})")

    # ── Step 5: Evaluate current model on same test set ────────────────
    current_eval = None
    if current_model is not None:
        try:
            current_eval = evaluate_model(
                current_model, new_splits["X_test"], new_splits["y_test"], task
            )
            logger.info(f"  Current model AUC: {current_eval.get('auc_roc', 0):.4f}")
        except Exception as e:
            logger.warning(f"  Could not evaluate current model: {e}")
            current_eval = None

    # ── Step 6: Promotion decision ─────────────────────────────────────
    promotion = should_promote(best_eval, current_eval)

    if promotion["promote"]:
        logger.info(f"  ✅ PROMOTED: {promotion['reason']}")

        # Save the new model
        from src.models.train import save_model
        save_model(new_model, f"best_{task}")

        # Log to MLflow
        try:
            run_ids = step_log_mlflow(
                {best_name: all_results[best_name]},
                {best_name: best_eval},
                tasks_list,
            )
        except Exception:
            run_ids = {}

        status = "promoted"
    else:
        logger.info(f"  ❌ NOT PROMOTED: {promotion['reason']}")
        run_ids = {}
        status = "rejected"

    elapsed = time.time() - start_time

    # ── Step 7: Log retrain event ──────────────────────────────────────
    log_entry = {
        "timestamp": timestamp,
        "task": task,
        "trigger": trigger,
        "reasons": reasons,
        "status": status,
        "new_model": best_name,
        "new_auc": best_eval.get("auc_roc", 0),
        "new_profit": best_eval.get("net_profit_optimized", 0),
        "current_auc": current_eval.get("auc_roc", 0) if current_eval else None,
        "promotion_reason": promotion["reason"],
        "comparison": promotion.get("comparison"),
        "duration_seconds": round(elapsed, 2),
        "seed": seed,
    }
    log_retrain(log_entry)

    logger.info("=" * 60)
    logger.info(f"  Retrain complete in {elapsed:.1f}s — Status: {status.upper()}")
    logger.info("=" * 60)

    return {
        "status": status,
        "task": task,
        "trigger": trigger,
        "reasons": reasons,
        "new_model": best_name,
        "new_metrics": best_eval,
        "current_metrics": current_eval,
        "promotion": promotion,
        "duration": round(elapsed, 2),
        "run_ids": run_ids,
    }


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="URRIS v3.5 — Automated Retraining",
    )
    parser.add_argument(
        "--task", choices=["churn", "fraud"], default="churn",
        help="Model to retrain (default: churn)",
    )
    parser.add_argument(
        "--trigger", choices=["auto", "scheduled", "drift", "performance", "manual"],
        default="auto",
        help="Trigger type (default: auto-detect)",
    )
    parser.add_argument(
        "--skip-tuning", action="store_true",
        help="Skip Optuna tuning (faster)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force retraining even if no trigger fires",
    )

    args = parser.parse_args()
    run_retrain(
        task=args.task,
        trigger=args.trigger,
        skip_tuning=args.skip_tuning,
        force=args.force,
    )

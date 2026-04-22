# ============================================================================
# URRIS v3.5 — Model Performance Tracking
# ============================================================================
# Tracks live model performance over time:
#   - Computes AUC, precision, recall, F1 from predictions + actuals
#   - Rolling 7-day and 30-day aggregated metrics
#   - Persists to SQLite model_performance_log table
#   - Compares current performance against Kaggle baseline
#
# Usage:
#   from src.monitoring.performance import (
#       track_performance, get_rolling_metrics, compare_to_baseline
#   )
#   result = track_performance(predictions_df, actuals_df, model_type="churn")
#   rolling = get_rolling_metrics(model_type="churn", window=7)
#   delta = compare_to_baseline(result)
# ============================================================================

import sqlite3
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = PROJECT_ROOT / "data" / "performance.db"

# ── Kaggle baseline metrics (from training evaluation) ─────────────────────
BASELINES = {
    "churn": {
        "auc": 0.891, "precision": 0.823, "recall": 0.786,
        "f1": 0.804, "accuracy": 0.856,
    },
    "fraud": {
        "auc": 0.963, "precision": 0.912, "recall": 0.874,
        "f1": 0.893, "accuracy": 0.978,
    },
}


# ═══════════════════════════════════════════════════════════════════════════
# DATABASE
# ═══════════════════════════════════════════════════════════════════════════


class PerformanceStore:
    """SQLite store for model_performance_log table."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = str(db_path or DEFAULT_DB)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_table()

    def _init_table(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS model_performance_log (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_type  TEXT    NOT NULL,
                    eval_date   TEXT    NOT NULL,
                    n_samples   INTEGER NOT NULL,
                    auc         REAL,
                    precision_  REAL,
                    recall      REAL,
                    f1          REAL,
                    accuracy    REAL,
                    threshold   REAL    DEFAULT 0.5,
                    baseline_auc    REAL,
                    auc_delta       REAL,
                    degraded    INTEGER DEFAULT 0,
                    created_at  TEXT    DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def insert(self, record: dict):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO model_performance_log
                (model_type, eval_date, n_samples, auc, precision_, recall,
                 f1, accuracy, threshold, baseline_auc, auc_delta, degraded)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record["model_type"], record["eval_date"], record["n_samples"],
                record["auc"], record["precision"], record["recall"],
                record["f1"], record["accuracy"], record.get("threshold", 0.5),
                record.get("baseline_auc"), record.get("auc_delta"),
                int(record.get("degraded", False)),
            ))

    def query(self, model_type: str, days: int = 30) -> pd.DataFrame:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(
                "SELECT * FROM model_performance_log "
                "WHERE model_type = ? AND eval_date >= ? "
                "ORDER BY eval_date DESC",
                conn, params=(model_type, cutoff),
            )
        return df

    def query_all(self, model_type: str) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(
                "SELECT * FROM model_performance_log "
                "WHERE model_type = ? ORDER BY eval_date DESC",
                conn, params=(model_type,),
            )
        return df


# ═══════════════════════════════════════════════════════════════════════════
# CORE: TRACK PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════


def track_performance(
    predictions_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    model_type: str = "churn",
    threshold: float = 0.5,
    db_path: Optional[str] = None,
    eval_date: Optional[str] = None,
) -> dict:
    """
    Compute performance metrics and persist to the tracking database.

    Args:
        predictions_df: DataFrame with columns [id, probability].
        actuals_df: DataFrame with columns [id, actual] (0/1).
        model_type: "churn" or "fraud".
        threshold: Classification threshold for binary metrics.
        db_path: Override database path.
        eval_date: Override evaluation date (ISO format).

    Returns:
        Dict with all computed metrics, baseline comparison, and storage status.
    """
    eval_date = eval_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    logger.info(f"  Tracking {model_type} performance [{eval_date}]...")

    # ── Merge predictions with actuals ─────────────────────────────────
    id_col = _find_id_col(predictions_df, actuals_df)

    merged = predictions_df.merge(actuals_df, on=id_col, how="inner")

    if merged.empty:
        logger.warning("  No matching records between predictions and actuals.")
        return {"error": "no_matching_records", "n_samples": 0}

    y_true = merged["actual"].values
    y_prob = merged["probability"].values
    y_pred = (y_prob >= threshold).astype(int)

    n_samples = len(merged)
    n_positive = int(y_true.sum())

    logger.info(f"  Samples: {n_samples:,}  |  Positives: {n_positive:,}")

    # ── Compute metrics ────────────────────────────────────────────────
    metrics = _compute_metrics(y_true, y_prob, y_pred)

    # ── Baseline comparison ────────────────────────────────────────────
    baseline = BASELINES.get(model_type, {})
    baseline_auc = baseline.get("auc", 0)
    auc_delta = metrics["auc"] - baseline_auc
    degraded = auc_delta < -0.05  # 5% degradation threshold

    result = {
        "model_type": model_type,
        "eval_date": eval_date,
        "n_samples": n_samples,
        "n_positive": n_positive,
        "threshold": threshold,
        **metrics,
        "baseline_auc": baseline_auc,
        "auc_delta": round(auc_delta, 6),
        "degraded": degraded,
    }

    # ── Persist ────────────────────────────────────────────────────────
    store = PerformanceStore(db_path)
    store.insert(result)
    logger.info(f"  AUC: {metrics['auc']:.4f}  (baseline: {baseline_auc:.4f}, "
                f"delta: {auc_delta:+.4f})")

    if degraded:
        logger.warning(f"  ⚠️  Model degradation detected! AUC dropped {abs(auc_delta):.4f} "
                       f"below baseline.")

    return result


def _find_id_col(pred_df: pd.DataFrame, actual_df: pd.DataFrame) -> str:
    """Find common ID column between prediction and actual DataFrames."""
    for col in ["customer_id", "transaction_id", "id"]:
        if col in pred_df.columns and col in actual_df.columns:
            return col
    # Fallback: use index
    return pred_df.columns[0]


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                     y_pred: np.ndarray) -> dict:
    """Compute standard classification metrics."""
    unique_classes = np.unique(y_true)

    # AUC requires both classes present
    if len(unique_classes) < 2:
        auc = 0.0
        logger.warning("  Only one class present — AUC set to 0.")
    else:
        auc = roc_auc_score(y_true, y_prob)

    return {
        "auc": round(float(auc), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
    }


# ═══════════════════════════════════════════════════════════════════════════
# ROLLING METRICS
# ═══════════════════════════════════════════════════════════════════════════


def get_rolling_metrics(
    model_type: str = "churn",
    window: int = 7,
    db_path: Optional[str] = None,
) -> dict:
    """
    Compute rolling aggregated metrics over a time window.

    Args:
        model_type: "churn" or "fraud".
        window: Number of days to look back (7 or 30).
        db_path: Override database path.

    Returns:
        Dict with rolling averages and trend direction.
    """
    store = PerformanceStore(db_path)
    df = store.query(model_type, days=window)

    if df.empty:
        return {
            "model_type": model_type,
            "window_days": window,
            "n_evaluations": 0,
            "status": "no_data",
        }

    metrics_cols = ["auc", "precision_", "recall", "f1", "accuracy"]
    avgs = {}
    for col in metrics_cols:
        if col in df.columns:
            key = col.rstrip("_")  # precision_ → precision
            avgs[f"avg_{key}"] = round(float(df[col].mean()), 6)
            avgs[f"min_{key}"] = round(float(df[col].min()), 6)
            avgs[f"max_{key}"] = round(float(df[col].max()), 6)

    # Trend detection: is AUC improving or degrading?
    if "auc" in df.columns and len(df) >= 2:
        recent = df["auc"].iloc[:len(df)//2].mean()
        older = df["auc"].iloc[len(df)//2:].mean()
        trend = "improving" if recent > older else "degrading" if recent < older else "stable"
    else:
        trend = "insufficient_data"

    n_degraded = int(df["degraded"].sum()) if "degraded" in df.columns else 0

    return {
        "model_type": model_type,
        "window_days": window,
        "n_evaluations": len(df),
        "n_degraded": n_degraded,
        "trend": trend,
        "total_samples": int(df["n_samples"].sum()),
        **avgs,
    }


# ═══════════════════════════════════════════════════════════════════════════
# BASELINE COMPARISON
# ═══════════════════════════════════════════════════════════════════════════


def compare_to_baseline(
    current_metrics: dict,
    model_type: Optional[str] = None,
) -> dict:
    """
    Compare current metrics against Kaggle baseline.

    Args:
        current_metrics: Dict with auc, precision, recall, f1, accuracy.
        model_type: Override model type (defaults to current_metrics["model_type"]).

    Returns:
        Dict with per-metric deltas and overall health assessment.
    """
    mt = model_type or current_metrics.get("model_type", "churn")
    baseline = BASELINES.get(mt, {})

    deltas = {}
    for metric in ["auc", "precision", "recall", "f1", "accuracy"]:
        cur = current_metrics.get(metric, 0)
        base = baseline.get(metric, 0)
        delta = cur - base
        deltas[metric] = {
            "current": round(cur, 6),
            "baseline": round(base, 6),
            "delta": round(delta, 6),
            "pct_change": round(delta / max(base, 1e-8) * 100, 2),
            "status": "ok" if delta >= -0.02 else "warning" if delta >= -0.05 else "critical",
        }

    # Overall health
    statuses = [d["status"] for d in deltas.values()]
    if "critical" in statuses:
        health = "critical"
        recommendation = "Immediate retraining required. Multiple metrics below baseline."
    elif "warning" in statuses:
        health = "warning"
        recommendation = "Monitor closely. Some metrics showing degradation."
    else:
        health = "healthy"
        recommendation = "Model performing at or above baseline. No action needed."

    return {
        "model_type": mt,
        "health": health,
        "recommendation": recommendation,
        "metrics": deltas,
    }


# ═══════════════════════════════════════════════════════════════════════════
# TREND DATA (for dashboard)
# ═══════════════════════════════════════════════════════════════════════════


def get_trend_data(
    model_type: str = "churn",
    days: int = 30,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Retrieve performance trend data for dashboard plotting.

    Args:
        model_type: "churn" or "fraud".
        days: Number of days to look back.
        db_path: Override database path.

    Returns:
        DataFrame with eval_date, auc, precision, recall, f1, baseline columns.
    """
    store = PerformanceStore(db_path)
    df = store.query(model_type, days=days)

    if df.empty:
        return pd.DataFrame()

    baseline = BASELINES.get(model_type, {})
    df["baseline_auc_line"] = baseline.get("auc", 0)

    cols = ["eval_date", "auc", "precision_", "recall", "f1",
            "accuracy", "n_samples", "baseline_auc_line", "degraded"]
    return df[[c for c in cols if c in df.columns]]

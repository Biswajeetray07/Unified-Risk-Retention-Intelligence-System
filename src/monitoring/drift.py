# ============================================================================
# URRIS v3.5 — Data & Model Drift Detection (Evidently)
# ============================================================================
# Generates drift reports comparing a reference (training) distribution
# against current (production) data for both churn and fraud pipelines.
#
# Outputs:
#   reports/<model_type>_drift_<timestamp>.html   — visual report
#   reports/<model_type>_drift_<timestamp>.json   — machine-readable summary
#
# Usage:
#   from src.monitoring.drift import generate_drift_report, check_drift
#   result = generate_drift_report(ref_df, curr_df, model_type="churn")
#   alert  = check_drift(result, psi_threshold=0.2)
#
#   CLI:
#     python -m src.monitoring.drift --model churn
# ============================================================================

import json
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_DIR = PROJECT_ROOT / "data"


# ═══════════════════════════════════════════════════════════════════════════
# DRIFT REPORT GENERATION
# ═══════════════════════════════════════════════════════════════════════════


def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    model_type: str = "churn",
    output_dir: Optional[str] = None,
    save_html: bool = True,
    save_json: bool = True,
) -> dict:
    """
    Generate a comprehensive data drift report using Evidently.

    Runs two preset analyses:
      1. DataDriftPreset  — detects distribution shifts per feature (PSI, K-S)
      2. DataQualityPreset — detects missing value changes, new categories, etc.

    Args:
        reference_df: Training / baseline data (features only).
        current_df: Current / production data (same columns).
        model_type: "churn" or "fraud" — used for file naming.
        output_dir: Override report output directory.
        save_html: Whether to save the HTML report.
        save_json: Whether to save the JSON summary.

    Returns:
        Dict with keys:
          - dataset_drift: bool (overall drift detected)
          - drift_share: float (fraction of drifted features)
          - n_drifted_features: int
          - n_features: int
          - drifted_features: list[str]
          - feature_details: dict[str, dict] (per-feature stats)
          - quality_issues: dict (missing value / type changes)
          - html_path: str | None
          - json_path: str | None
          - timestamp: str
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_dir) if output_dir else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 55)
    logger.info(f"  DRIFT REPORT: {model_type.upper()} [{timestamp}]")
    logger.info("=" * 55)

    # ── Align columns ──────────────────────────────────────────────────
    common_cols = sorted(
        set(reference_df.columns) & set(current_df.columns)
    )
    if not common_cols:
        raise ValueError(
            f"No common columns between reference ({list(reference_df.columns)[:5]}...) "
            f"and current ({list(current_df.columns)[:5]}...)"
        )

    ref = reference_df[common_cols].copy()
    cur = current_df[common_cols].copy()

    logger.info(f"  Reference: {ref.shape[0]:,} rows × {ref.shape[1]} features")
    logger.info(f"  Current:   {cur.shape[0]:,} rows × {cur.shape[1]} features")

    # ── Build Evidently report ─────────────────────────────────────────
    logger.info("  Running Evidently analysis...")

    report = Report(metrics=[
        DataDriftPreset(),
        DataQualityPreset(),
    ])
    report.run(reference_data=ref, current_data=cur)

    # ── Extract results ────────────────────────────────────────────────
    report_dict = report.as_dict()
    metrics = report_dict.get("metrics", [])

    # Parse drift results from the DataDriftPreset metric
    drift_result = _extract_drift_metrics(metrics)
    quality_result = _extract_quality_metrics(metrics)

    # ── Save outputs ───────────────────────────────────────────────────
    html_path = None
    json_path = None

    if save_html:
        html_path = str(out_dir / f"{model_type}_drift_{timestamp}.html")
        report.save_html(html_path)
        logger.info(f"  HTML report: {html_path}")

    summary = {
        "model_type": model_type,
        "timestamp": timestamp,
        "reference_rows": ref.shape[0],
        "current_rows": cur.shape[0],
        "n_features": len(common_cols),
        **drift_result,
        "quality_issues": quality_result,
        "html_path": html_path,
        "json_path": None,
    }

    if save_json:
        json_path = str(out_dir / f"{model_type}_drift_{timestamp}.json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        summary["json_path"] = json_path
        logger.info(f"  JSON summary: {json_path}")

    # ── Log summary ────────────────────────────────────────────────────
    logger.info(f"  Dataset drift: {drift_result['dataset_drift']}")
    logger.info(f"  Drifted:       {drift_result['n_drifted_features']}/{len(common_cols)} features")
    logger.info(f"  Drift share:   {drift_result['drift_share']:.2%}")

    if drift_result["drifted_features"]:
        logger.warning(f"  ⚠️  Drifted features: {drift_result['drifted_features']}")

    logger.info("=" * 55)

    return summary


# ═══════════════════════════════════════════════════════════════════════════
# METRIC EXTRACTION HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _extract_drift_metrics(metrics: list) -> dict:
    """
    Extract drift metrics from Evidently report dict.

    Handles both Evidently v0.4.x metric structure.
    """
    dataset_drift = False
    drift_share = 0.0
    n_drifted = 0
    n_features = 0
    drifted_features = []
    feature_details = {}

    for metric in metrics:
        result = metric.get("result", {})

        # DatasetDriftMetric (part of DataDriftPreset)
        if "drift_share" in result:
            dataset_drift = result.get("dataset_drift", False)
            drift_share = result.get("drift_share", 0.0)
            n_drifted = result.get("number_of_drifted_columns", 0)
            n_features = result.get("number_of_columns", 0)

        # DataDriftTable (per-feature details)
        if "drift_by_columns" in result:
            for col_name, col_data in result["drift_by_columns"].items():
                is_drifted = col_data.get("drift_detected", col_data.get("column_drifted", False))
                stat_test = col_data.get("stattest_name", "unknown")
                drift_score = col_data.get("drift_score", 0.0)

                feature_details[col_name] = {
                    "drifted": is_drifted,
                    "stattest": stat_test,
                    "drift_score": round(drift_score, 6),
                    "threshold": col_data.get("stattest_threshold", 0.05),
                }

                if is_drifted:
                    drifted_features.append(col_name)

    return {
        "dataset_drift": dataset_drift,
        "drift_share": round(drift_share, 4),
        "n_drifted_features": n_drifted,
        "drifted_features": sorted(set(drifted_features)),
        "feature_details": feature_details,
    }


def _extract_quality_metrics(metrics: list) -> dict:
    """
    Extract data quality metrics from Evidently report dict.

    Captures missing values, new categories, type mismatches.
    """
    quality = {
        "missing_value_changes": {},
        "issues_detected": False,
    }

    for metric in metrics:
        result = metric.get("result", {})

        # DataQualityPreset results
        if "current" in result and "reference" in result:
            cur_stats = result.get("current", {})
            ref_stats = result.get("reference", {})

            cur_missing = cur_stats.get("number_of_missing_values", 0)
            ref_missing = ref_stats.get("number_of_missing_values", 0)

            if cur_missing != ref_missing:
                quality["missing_value_changes"]["total"] = {
                    "reference": ref_missing,
                    "current": cur_missing,
                    "delta": cur_missing - ref_missing,
                }
                quality["issues_detected"] = True

        # Column-level quality (if available)
        if "column_name" in result:
            col = result["column_name"]
            cur_missing = result.get("current", {}).get("number_of_missing_values", 0)
            ref_missing = result.get("reference", {}).get("number_of_missing_values", 0)

            if cur_missing > ref_missing:
                quality["missing_value_changes"][col] = {
                    "reference": ref_missing,
                    "current": cur_missing,
                    "delta": cur_missing - ref_missing,
                }
                quality["issues_detected"] = True

    return quality


# ═══════════════════════════════════════════════════════════════════════════
# DRIFT ALERTING
# ═══════════════════════════════════════════════════════════════════════════


def check_drift(
    drift_result: dict,
    drift_share_threshold: float = 0.3,
    feature_score_threshold: float = 0.1,
) -> dict:
    """
    Evaluate drift results against thresholds and generate alerts.

    Args:
        drift_result: Output from generate_drift_report().
        drift_share_threshold: Alert if this fraction of features drifted.
        feature_score_threshold: Flag individual features above this p-value.

    Returns:
        Dict with alert level, message, and flagged features.
    """
    drift_share = drift_result.get("drift_share", 0)
    drifted = drift_result.get("drifted_features", [])
    quality = drift_result.get("quality_issues", {})

    # Determine alert level
    if drift_share >= drift_share_threshold:
        level = "critical"
        message = (
            f"CRITICAL: {drift_share:.0%} of features drifted "
            f"(threshold: {drift_share_threshold:.0%}). "
            f"Retraining recommended."
        )
    elif drift_share > 0:
        level = "warning"
        message = (
            f"WARNING: {len(drifted)} feature(s) drifted: {drifted}. "
            f"Monitor closely."
        )
    else:
        level = "ok"
        message = "No significant drift detected."

    # Flag quality issues
    if quality.get("issues_detected"):
        level = max(level, "warning", key=["ok", "warning", "critical"].index)
        message += " Data quality issues detected (missing values changed)."

    # Flag individual high-drift features
    flagged = []
    for feat, detail in drift_result.get("feature_details", {}).items():
        if detail.get("drift_score", 0) < feature_score_threshold:
            flagged.append({
                "feature": feat,
                "drift_score": detail["drift_score"],
                "stattest": detail.get("stattest", "unknown"),
            })

    alert = {
        "level": level,
        "message": message,
        "drift_share": drift_share,
        "drifted_features": drifted,
        "flagged_features": flagged,
        "quality_issues": quality.get("issues_detected", False),
        "recommendation": _get_recommendation(level),
    }

    if level == "critical":
        logger.error(f"  🚨 {message}")
    elif level == "warning":
        logger.warning(f"  ⚠️  {message}")
    else:
        logger.info(f"  ✅ {message}")

    return alert


def _get_recommendation(level: str) -> str:
    """Return actionable recommendation based on alert level."""
    recs = {
        "critical": (
            "Immediate retraining required. Feature distributions have shifted "
            "significantly. Check upstream data pipelines for changes."
        ),
        "warning": (
            "Monitor over next 24-48h. If drift persists, schedule retraining. "
            "Investigate flagged features for root cause."
        ),
        "ok": (
            "No action needed. Continue routine monitoring."
        ),
    }
    return recs.get(level, "Unknown alert level.")


# ═══════════════════════════════════════════════════════════════════════════
# CONVENIENCE: RUN FOR CHURN OR FRAUD
# ═══════════════════════════════════════════════════════════════════════════


def run_drift_check(
    model_type: str = "churn",
    n_reference: int = 5000,
    n_current: int = 1000,
    seed: int = 42,
) -> dict:
    """
    End-to-end drift check: generate data, build features, run report.

    In production, reference_df would come from the training dataset
    and current_df from recent production predictions. Here we simulate
    both from the generator with different seeds to show the workflow.

    Args:
        model_type: "churn" or "fraud".
        n_reference: Number of reference (training) samples.
        n_current: Number of current (production) samples.
        seed: Random seed for reference data.

    Returns:
        Combined dict with drift report + alert.
    """
    from src.data.generator import generate_all
    from src.features.pipeline import build_pipeline, extract_features_and_target

    logger.info(f"  Generating reference data (seed={seed})...")
    ref_data = generate_all(
        n_customers=n_reference, n_transactions=n_reference * 10, seed=seed
    )

    logger.info(f"  Generating current data (seed={seed + 100})...")
    cur_data = generate_all(
        n_customers=n_current, n_transactions=n_current * 10, seed=seed + 100
    )

    # Pick the right dataset
    key = "customers" if model_type == "churn" else "transactions"
    scaler = "standard" if model_type == "churn" else "robust"

    ref_pipe = build_pipeline(model_type, scaler=scaler)
    ref_processed = ref_pipe.fit_transform(ref_data[key])
    ref_X, _ = extract_features_and_target(ref_processed, model_type)

    cur_pipe = build_pipeline(model_type, scaler=scaler)
    cur_processed = cur_pipe.fit_transform(cur_data[key])
    cur_X, _ = extract_features_and_target(cur_processed, model_type)

    # Run drift report
    drift_result = generate_drift_report(
        reference_df=ref_X,
        current_df=cur_X,
        model_type=model_type,
    )

    # Check alerts
    alert = check_drift(drift_result)

    return {**drift_result, "alert": alert}


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="URRIS v3.5 — Drift Detection",
    )
    parser.add_argument(
        "--model", choices=["churn", "fraud", "both"], default="both",
        help="Which model to check (default: both)",
    )
    parser.add_argument(
        "--n-ref", type=int, default=5000,
        help="Reference sample size (default: 5000)",
    )
    parser.add_argument(
        "--n-cur", type=int, default=1000,
        help="Current sample size (default: 1000)",
    )

    args = parser.parse_args()
    models = ["churn", "fraud"] if args.model == "both" else [args.model]

    for m in models:
        result = run_drift_check(
            model_type=m, n_reference=args.n_ref, n_current=args.n_cur,
        )
        print(f"\n{'='*55}")
        print(f"  {m.upper()} DRIFT CHECK")
        print(f"  Level:   {result['alert']['level'].upper()}")
        print(f"  Message: {result['alert']['message']}")
        print(f"  Drifted: {result['n_drifted_features']} features")
        print(f"{'='*55}")

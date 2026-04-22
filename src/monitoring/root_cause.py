# ============================================================================
# URRIS v3.5 — Drift Root Cause Analysis
# ============================================================================
# Lightweight, interpretable drift diagnostics:
#   - PSI (Population Stability Index) per feature
#   - K-S statistic per feature
#   - Mean/std shift quantification
#   - Optional segment-level breakdown
#
# Usage:
#   from src.monitoring.root_cause import analyze_drift, segment_analysis
#   report = analyze_drift(ref_df, cur_df)
#   segments = segment_analysis(ref_df, cur_df, segment_col="contract_type")
# ============================================================================

import numpy as np
import pandas as pd
from loguru import logger
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════
# PSI COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """
    Compute Population Stability Index between two distributions.

    PSI interpretation:
        < 0.10  → no significant shift
        0.10–0.25 → moderate shift (monitor)
        > 0.25  → significant shift (investigate / retrain)

    Args:
        reference: Reference (training) values.
        current: Current (production) values.
        n_bins: Number of histogram bins.
        eps: Small constant to avoid log(0).

    Returns:
        PSI score (float).
    """
    # Build bins from reference distribution
    breakpoints = np.linspace(
        min(reference.min(), current.min()) - eps,
        max(reference.max(), current.max()) + eps,
        n_bins + 1,
    )

    ref_counts = np.histogram(reference, bins=breakpoints)[0].astype(float)
    cur_counts = np.histogram(current, bins=breakpoints)[0].astype(float)

    # Normalize to proportions
    ref_pct = ref_counts / max(ref_counts.sum(), 1) + eps
    cur_pct = cur_counts / max(cur_counts.sum(), 1) + eps

    # PSI formula: sum((cur - ref) * ln(cur / ref))
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(psi, 6)


def compute_ks(reference: np.ndarray, current: np.ndarray) -> float:
    """
    Compute Kolmogorov-Smirnov statistic between two distributions.

    Returns the maximum absolute difference between CDFs (0–1).
    Larger values indicate greater distributional difference.
    """
    from scipy.stats import ks_2samp
    stat, _ = ks_2samp(reference, current)
    return round(float(stat), 6)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    top_n: int = 10,
    psi_bins: int = 10,
) -> dict:
    """
    Analyze drift between reference and current data, returning
    per-feature PSI, K-S statistic, and distributional shift metrics.

    Args:
        reference_df: Training / baseline features.
        current_df: Current / production features.
        top_n: Number of top drifting features to highlight.
        psi_bins: Number of bins for PSI computation.

    Returns:
        Dict with:
          - features: list[dict] sorted by PSI descending
          - top_drifted: list[dict] (top N by PSI)
          - summary: overall stats
    """
    common = sorted(set(reference_df.columns) & set(current_df.columns))
    numeric_cols = [
        c for c in common
        if pd.api.types.is_numeric_dtype(reference_df[c])
        and pd.api.types.is_numeric_dtype(current_df[c])
    ]

    logger.info(f"  Analyzing {len(numeric_cols)} numeric features...")

    results = []
    for col in numeric_cols:
        ref_vals = reference_df[col].dropna().values
        cur_vals = current_df[col].dropna().values

        if len(ref_vals) < 2 or len(cur_vals) < 2:
            continue

        psi = compute_psi(ref_vals, cur_vals, n_bins=psi_bins)
        ks = compute_ks(ref_vals, cur_vals)

        ref_mean = float(np.mean(ref_vals))
        cur_mean = float(np.mean(cur_vals))
        ref_std = float(np.std(ref_vals))
        cur_std = float(np.std(cur_vals))

        # Normalized mean shift (in units of reference std)
        mean_shift = (
            abs(cur_mean - ref_mean) / max(ref_std, 1e-8)
        )

        # Severity classification
        if psi > 0.25:
            severity = "high"
        elif psi > 0.10:
            severity = "medium"
        else:
            severity = "low"

        results.append({
            "feature": col,
            "psi": round(psi, 6),
            "ks_statistic": ks,
            "severity": severity,
            "ref_mean": round(ref_mean, 4),
            "cur_mean": round(cur_mean, 4),
            "mean_shift": round(mean_shift, 4),
            "ref_std": round(ref_std, 4),
            "cur_std": round(cur_std, 4),
            "ref_missing": int(reference_df[col].isna().sum()),
            "cur_missing": int(current_df[col].isna().sum()),
        })

    # Sort by PSI descending
    results.sort(key=lambda x: x["psi"], reverse=True)
    top = results[:top_n]

    # Summary
    psi_values = [r["psi"] for r in results]
    high_count = sum(1 for r in results if r["severity"] == "high")
    med_count = sum(1 for r in results if r["severity"] == "medium")

    summary = {
        "total_features": len(results),
        "high_drift": high_count,
        "medium_drift": med_count,
        "low_drift": len(results) - high_count - med_count,
        "max_psi": round(max(psi_values), 6) if psi_values else 0,
        "mean_psi": round(np.mean(psi_values), 6) if psi_values else 0,
        "needs_retraining": high_count > 0,
    }

    logger.info(f"  High drift:   {high_count} features (PSI > 0.25)")
    logger.info(f"  Medium drift: {med_count} features (PSI 0.10–0.25)")
    logger.info(f"  Max PSI:      {summary['max_psi']}")

    if top:
        logger.info(f"  Top drifted:  {[t['feature'] for t in top[:3]]}")

    return {
        "features": results,
        "top_drifted": top,
        "summary": summary,
    }


# ═══════════════════════════════════════════════════════════════════════════
# SEGMENT ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════


def segment_analysis(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    segment_col: str,
    target_features: Optional[list[str]] = None,
    psi_bins: int = 10,
) -> dict:
    """
    Compare drift across user segments to identify which cohorts
    are driving overall drift.

    Args:
        reference_df: Reference data (must contain segment_col).
        current_df: Current data (must contain segment_col).
        segment_col: Column to segment by (e.g. "contract_type").
        target_features: Features to analyze (defaults to all numeric).
        psi_bins: Bins for PSI computation.

    Returns:
        Dict with per-segment drift breakdown.
    """
    if segment_col not in reference_df.columns or segment_col not in current_df.columns:
        return {"error": f"Segment column '{segment_col}' not found in both datasets."}

    ref_segments = reference_df[segment_col].unique()
    cur_segments = current_df[segment_col].unique()
    all_segments = sorted(set(ref_segments) | set(cur_segments))

    # Determine target features
    if target_features is None:
        common = sorted(set(reference_df.columns) & set(current_df.columns))
        target_features = [
            c for c in common
            if c != segment_col
            and pd.api.types.is_numeric_dtype(reference_df[c])
            and pd.api.types.is_numeric_dtype(current_df[c])
        ]

    logger.info(f"  Segment analysis: {len(all_segments)} segments × "
                f"{len(target_features)} features")

    segment_results = {}

    for seg in all_segments:
        ref_seg = reference_df[reference_df[segment_col] == seg]
        cur_seg = current_df[current_df[segment_col] == seg]

        if len(ref_seg) < 5 or len(cur_seg) < 5:
            segment_results[str(seg)] = {
                "status": "insufficient_data",
                "ref_count": len(ref_seg),
                "cur_count": len(cur_seg),
            }
            continue

        seg_drift = []
        for feat in target_features:
            ref_vals = ref_seg[feat].dropna().values
            cur_vals = cur_seg[feat].dropna().values

            if len(ref_vals) < 2 or len(cur_vals) < 2:
                continue

            psi = compute_psi(ref_vals, cur_vals, n_bins=psi_bins)
            seg_drift.append({"feature": feat, "psi": psi})

        seg_drift.sort(key=lambda x: x["psi"], reverse=True)
        avg_psi = np.mean([d["psi"] for d in seg_drift]) if seg_drift else 0

        segment_results[str(seg)] = {
            "status": "analyzed",
            "ref_count": len(ref_seg),
            "cur_count": len(cur_seg),
            "avg_psi": round(float(avg_psi), 6),
            "max_psi": round(max(d["psi"] for d in seg_drift), 6) if seg_drift else 0,
            "n_high_drift": sum(1 for d in seg_drift if d["psi"] > 0.25),
            "top_features": seg_drift[:5],
        }

    # Rank segments by average PSI
    ranked = sorted(
        [(seg, data) for seg, data in segment_results.items()
         if data.get("status") == "analyzed"],
        key=lambda x: x[1]["avg_psi"],
        reverse=True,
    )

    return {
        "segment_col": segment_col,
        "n_segments": len(all_segments),
        "segments": segment_results,
        "most_drifted_segment": ranked[0][0] if ranked else None,
        "segment_ranking": [
            {"segment": seg, "avg_psi": data["avg_psi"]}
            for seg, data in ranked
        ],
    }


# ═══════════════════════════════════════════════════════════════════════════
# PRETTY PRINT
# ═══════════════════════════════════════════════════════════════════════════


def print_drift_report(analysis: dict) -> None:
    """Print a formatted drift root cause report."""
    summary = analysis["summary"]
    top = analysis["top_drifted"]

    print(f"\n{'='*60}")
    print(f"  DRIFT ROOT CAUSE ANALYSIS")
    print(f"{'='*60}")
    print(f"  Features analyzed: {summary['total_features']}")
    print(f"  High drift:        {summary['high_drift']} (PSI > 0.25)")
    print(f"  Medium drift:      {summary['medium_drift']} (PSI 0.10–0.25)")
    print(f"  Max PSI:           {summary['max_psi']:.4f}")
    print(f"  Retraining needed: {'YES' if summary['needs_retraining'] else 'No'}")

    if top:
        print(f"\n  {'Feature':<30} {'PSI':>8} {'K-S':>8} {'Severity':>10} {'Mean Shift':>12}")
        print(f"  {'-'*70}")
        for t in top:
            print(f"  {t['feature']:<30} {t['psi']:>8.4f} {t['ks_statistic']:>8.4f} "
                  f"{t['severity']:>10} {t['mean_shift']:>12.4f}")

    print(f"{'='*60}\n")

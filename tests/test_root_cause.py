# ============================================================================
# URRIS v3.5 — Tests for Drift Root Cause Analysis
# ============================================================================

import pytest
import numpy as np
import pandas as pd

from src.monitoring.root_cause import (
    compute_psi,
    compute_ks,
    analyze_drift,
    segment_analysis,
)


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def ref_df():
    np.random.seed(42)
    return pd.DataFrame({
        "f1": np.random.normal(0, 1, 500),
        "f2": np.random.normal(5, 2, 500),
        "f3": np.random.uniform(0, 10, 500),
        "segment": np.random.choice(["A", "B", "C"], 500),
    })

@pytest.fixture
def cur_same(ref_df):
    np.random.seed(99)
    return pd.DataFrame({
        "f1": np.random.normal(0, 1, 300),
        "f2": np.random.normal(5, 2, 300),
        "f3": np.random.uniform(0, 10, 300),
        "segment": np.random.choice(["A", "B", "C"], 300),
    })

@pytest.fixture
def cur_shifted():
    np.random.seed(99)
    return pd.DataFrame({
        "f1": np.random.normal(5, 1, 300),     # mean shifted
        "f2": np.random.normal(5, 8, 300),      # variance shifted
        "f3": np.random.uniform(8, 20, 300),     # range shifted
        "segment": np.random.choice(["A", "B", "C"], 300),
    })


# ═══════════════════════════════════════════════════════════════════════════
# PSI TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestComputePSI:

    def test_identical_returns_near_zero(self):
        data = np.random.normal(0, 1, 1000)
        psi = compute_psi(data, data)
        assert psi < 0.01

    def test_same_distribution_low(self):
        np.random.seed(1)
        ref = np.random.normal(0, 1, 1000)
        cur = np.random.normal(0, 1, 800)
        psi = compute_psi(ref, cur)
        assert psi < 0.10

    def test_shifted_distribution_high(self):
        np.random.seed(1)
        ref = np.random.normal(0, 1, 1000)
        cur = np.random.normal(5, 1, 800)
        psi = compute_psi(ref, cur)
        assert psi > 0.25

    def test_returns_float(self):
        psi = compute_psi(np.array([1, 2, 3, 4]), np.array([1, 2, 3, 4]))
        assert isinstance(psi, float)


# ═══════════════════════════════════════════════════════════════════════════
# K-S TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestComputeKS:

    def test_same_distribution_low(self):
        np.random.seed(1)
        ks = compute_ks(np.random.normal(0, 1, 500), np.random.normal(0, 1, 500))
        assert ks < 0.15

    def test_shifted_distribution_high(self):
        np.random.seed(1)
        ks = compute_ks(np.random.normal(0, 1, 500), np.random.normal(5, 1, 500))
        assert ks > 0.5

    def test_returns_float(self):
        ks = compute_ks(np.array([1, 2, 3]), np.array([4, 5, 6]))
        assert isinstance(ks, float)


# ═══════════════════════════════════════════════════════════════════════════
# ANALYZE DRIFT TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestAnalyzeDrift:

    def test_returns_required_keys(self, ref_df, cur_same):
        result = analyze_drift(ref_df, cur_same)
        assert "features" in result
        assert "top_drifted" in result
        assert "summary" in result

    def test_features_sorted_by_psi(self, ref_df, cur_same):
        result = analyze_drift(ref_df, cur_same)
        psis = [f["psi"] for f in result["features"]]
        assert psis == sorted(psis, reverse=True)

    def test_low_drift_on_same_distribution(self, ref_df, cur_same):
        result = analyze_drift(ref_df, cur_same)
        assert result["summary"]["high_drift"] == 0

    def test_high_drift_on_shifted(self, ref_df, cur_shifted):
        result = analyze_drift(ref_df, cur_shifted)
        assert result["summary"]["high_drift"] > 0
        assert result["summary"]["needs_retraining"] is True

    def test_top_n_limits(self, ref_df, cur_same):
        result = analyze_drift(ref_df, cur_same, top_n=2)
        assert len(result["top_drifted"]) <= 2

    def test_feature_details_complete(self, ref_df, cur_shifted):
        result = analyze_drift(ref_df, cur_shifted)
        for feat in result["features"]:
            assert "feature" in feat
            assert "psi" in feat
            assert "ks_statistic" in feat
            assert "severity" in feat
            assert "mean_shift" in feat

    def test_summary_counts_correct(self, ref_df, cur_same):
        result = analyze_drift(ref_df, cur_same)
        s = result["summary"]
        assert s["high_drift"] + s["medium_drift"] + s["low_drift"] == s["total_features"]


# ═══════════════════════════════════════════════════════════════════════════
# SEGMENT ANALYSIS TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestSegmentAnalysis:

    def test_returns_segments(self, ref_df, cur_same):
        result = segment_analysis(ref_df, cur_same, segment_col="segment")
        assert "segments" in result
        assert result["n_segments"] > 0

    def test_missing_column_returns_error(self, ref_df, cur_same):
        result = segment_analysis(ref_df, cur_same, segment_col="nonexistent")
        assert "error" in result

    def test_segment_ranking(self, ref_df, cur_shifted):
        result = segment_analysis(ref_df, cur_shifted, segment_col="segment")
        assert "segment_ranking" in result
        assert len(result["segment_ranking"]) > 0

    def test_most_drifted_segment(self, ref_df, cur_shifted):
        result = segment_analysis(ref_df, cur_shifted, segment_col="segment")
        assert result["most_drifted_segment"] is not None

    def test_target_features_filter(self, ref_df, cur_same):
        result = segment_analysis(
            ref_df, cur_same, segment_col="segment",
            target_features=["f1"],
        )
        for seg, data in result["segments"].items():
            if data.get("status") == "analyzed" and data.get("top_features"):
                assert all(f["feature"] == "f1" for f in data["top_features"])

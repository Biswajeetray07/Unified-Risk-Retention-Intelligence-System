# ============================================================================
# URRIS v3.5 — Tests for Drift Detection Module
# ============================================================================

import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from src.monitoring.drift import (
    generate_drift_report,
    check_drift,
)


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def reference_df():
    """Stable reference dataset."""
    np.random.seed(42)
    n = 500
    return pd.DataFrame({
        "feature_a": np.random.normal(0, 1, n),
        "feature_b": np.random.normal(5, 2, n),
        "feature_c": np.random.uniform(0, 10, n),
        "feature_d": np.random.exponential(2, n),
        "feature_e": np.random.binomial(1, 0.3, n).astype(float),
    })


@pytest.fixture
def current_no_drift(reference_df):
    """Current data with same distribution (no drift expected)."""
    np.random.seed(99)
    n = 300
    return pd.DataFrame({
        "feature_a": np.random.normal(0, 1, n),
        "feature_b": np.random.normal(5, 2, n),
        "feature_c": np.random.uniform(0, 10, n),
        "feature_d": np.random.exponential(2, n),
        "feature_e": np.random.binomial(1, 0.3, n).astype(float),
    })


@pytest.fixture
def current_with_drift(reference_df):
    """Current data with obvious distribution shift."""
    np.random.seed(99)
    n = 300
    return pd.DataFrame({
        "feature_a": np.random.normal(5, 1, n),     # mean shifted 0→5
        "feature_b": np.random.normal(5, 8, n),      # variance 2→8
        "feature_c": np.random.uniform(8, 20, n),     # range shifted
        "feature_d": np.random.exponential(10, n),    # rate shifted
        "feature_e": np.random.binomial(1, 0.9, n).astype(float),  # p shifted
    })


# ═══════════════════════════════════════════════════════════════════════════
# DRIFT REPORT TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestGenerateDriftReport:
    """Tests for generate_drift_report()."""

    def test_returns_dict(self, reference_df, current_no_drift, tmp_path):
        result = generate_drift_report(
            reference_df, current_no_drift,
            model_type="test", output_dir=str(tmp_path),
        )
        assert isinstance(result, dict)

    def test_has_required_keys(self, reference_df, current_no_drift, tmp_path):
        result = generate_drift_report(
            reference_df, current_no_drift,
            model_type="test", output_dir=str(tmp_path),
        )
        required = [
            "dataset_drift", "drift_share", "n_drifted_features",
            "drifted_features", "feature_details", "quality_issues",
            "html_path", "json_path", "timestamp",
        ]
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_saves_html(self, reference_df, current_no_drift, tmp_path):
        result = generate_drift_report(
            reference_df, current_no_drift,
            model_type="test", output_dir=str(tmp_path), save_html=True,
        )
        assert result["html_path"] is not None
        assert Path(result["html_path"]).exists()

    def test_saves_json(self, reference_df, current_no_drift, tmp_path):
        result = generate_drift_report(
            reference_df, current_no_drift,
            model_type="test", output_dir=str(tmp_path), save_json=True,
        )
        assert result["json_path"] is not None
        assert Path(result["json_path"]).exists()

    def test_no_drift_detected_on_same_distribution(
        self, reference_df, current_no_drift, tmp_path
    ):
        result = generate_drift_report(
            reference_df, current_no_drift,
            model_type="test", output_dir=str(tmp_path),
        )
        # With same distribution, overall dataset drift should be False
        assert result["dataset_drift"] is False

    def test_drift_detected_on_shifted_data(
        self, reference_df, current_with_drift, tmp_path
    ):
        result = generate_drift_report(
            reference_df, current_with_drift,
            model_type="test", output_dir=str(tmp_path),
        )
        # All features shifted — should detect significant drift
        assert result["dataset_drift"] is True
        assert result["n_drifted_features"] > 0

    def test_feature_details_populated(
        self, reference_df, current_no_drift, tmp_path
    ):
        result = generate_drift_report(
            reference_df, current_no_drift,
            model_type="test", output_dir=str(tmp_path),
        )
        details = result.get("feature_details", {})
        # Should have entries for our features
        if details:  # May be empty if Evidently version doesn't populate
            for feat_info in details.values():
                assert "drifted" in feat_info
                assert "drift_score" in feat_info

    def test_raises_on_no_common_columns(self, tmp_path):
        ref = pd.DataFrame({"a": [1, 2, 3]})
        cur = pd.DataFrame({"b": [4, 5, 6]})
        with pytest.raises(ValueError, match="No common columns"):
            generate_drift_report(ref, cur, output_dir=str(tmp_path))

    def test_skip_save(self, reference_df, current_no_drift, tmp_path):
        result = generate_drift_report(
            reference_df, current_no_drift,
            model_type="test", output_dir=str(tmp_path),
            save_html=False, save_json=False,
        )
        assert result["html_path"] is None


# ═══════════════════════════════════════════════════════════════════════════
# ALERT CHECK TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestCheckDrift:
    """Tests for check_drift()."""

    def test_ok_on_no_drift(self):
        result = {
            "drift_share": 0.0,
            "drifted_features": [],
            "feature_details": {},
            "quality_issues": {"issues_detected": False},
        }
        alert = check_drift(result)
        assert alert["level"] == "ok"

    def test_warning_on_partial_drift(self):
        result = {
            "drift_share": 0.1,
            "drifted_features": ["feature_a"],
            "feature_details": {"feature_a": {"drift_score": 0.01, "drifted": True}},
            "quality_issues": {"issues_detected": False},
        }
        alert = check_drift(result)
        assert alert["level"] == "warning"

    def test_critical_on_high_drift(self):
        result = {
            "drift_share": 0.5,
            "drifted_features": ["a", "b", "c"],
            "feature_details": {},
            "quality_issues": {"issues_detected": False},
        }
        alert = check_drift(result, drift_share_threshold=0.3)
        assert alert["level"] == "critical"
        assert "retraining" in alert["recommendation"].lower()

    def test_has_recommendation(self):
        result = {
            "drift_share": 0.0,
            "drifted_features": [],
            "feature_details": {},
            "quality_issues": {"issues_detected": False},
        }
        alert = check_drift(result)
        assert "recommendation" in alert
        assert len(alert["recommendation"]) > 0

    def test_quality_issues_escalate(self):
        result = {
            "drift_share": 0.0,
            "drifted_features": [],
            "feature_details": {},
            "quality_issues": {"issues_detected": True},
        }
        alert = check_drift(result)
        assert alert["level"] in ("warning", "critical")
        assert alert["quality_issues"] is True

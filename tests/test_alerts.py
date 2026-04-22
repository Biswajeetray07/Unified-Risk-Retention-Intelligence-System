# ============================================================================
# URRIS v3.5 — Tests for Alert System
# ============================================================================

import json
import pytest
from pathlib import Path

from src.monitoring.alerts import AlertManager, Severity


@pytest.fixture
def alert_mgr(tmp_path):
    return AlertManager(alert_log_path=str(tmp_path / "test_alerts.json"))


# ═══════════════════════════════════════════════════════════════════════════
# ALERT DISPATCH TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestAlertDispatch:

    def test_drift_detected(self, alert_mgr):
        result = alert_mgr.drift_detected("churn", drift_share=0.45, features=["tenure"])
        assert result["event"] == "drift_detected"
        assert result["severity"] == Severity.CRITICAL
        assert "churn" in result["message"]

    def test_drift_warning_level(self, alert_mgr):
        result = alert_mgr.drift_detected("fraud", drift_share=0.15)
        assert result["severity"] == Severity.WARNING

    def test_retraining_triggered(self, alert_mgr):
        result = alert_mgr.retraining_triggered(
            "churn", trigger="drift", reason="High PSI"
        )
        assert result["event"] == "retraining_triggered"
        assert result["severity"] == Severity.INFO

    def test_model_promoted(self, alert_mgr):
        result = alert_mgr.model_promoted("churn", old_auc=0.85, new_auc=0.90, reason="AUC up")
        assert result["event"] == "model_promoted"
        assert "0.8500" in result["message"]

    def test_model_failure(self, alert_mgr):
        result = alert_mgr.model_failure("fraud", error="OOM")
        assert result["event"] == "model_failure"
        assert result["severity"] == Severity.CRITICAL

    def test_performance_degradation(self, alert_mgr):
        result = alert_mgr.performance_degradation("churn", current_auc=0.70, baseline_auc=0.89)
        assert result["event"] == "performance_degradation"
        assert result["severity"] == Severity.CRITICAL

    def test_batch_anomaly(self, alert_mgr):
        result = alert_mgr.batch_anomaly("fraud", metric="fraud_rate", value=0.15, threshold=0.05)
        assert result["event"] == "batch_anomaly"


# ═══════════════════════════════════════════════════════════════════════════
# PERSISTENCE TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestAlertPersistence:

    def test_persists_to_file(self, alert_mgr):
        alert_mgr.drift_detected("churn", drift_share=0.5)
        assert alert_mgr.alert_log_path.exists()

    def test_appends_multiple(self, alert_mgr):
        alert_mgr.drift_detected("churn", drift_share=0.5)
        alert_mgr.model_failure("fraud", error="timeout")
        data = json.loads(alert_mgr.alert_log_path.read_text())
        assert len(data) == 2

    def test_get_recent_alerts(self, alert_mgr):
        for i in range(5):
            alert_mgr.drift_detected("churn", drift_share=0.1 * i)
        recent = alert_mgr.get_recent_alerts(n=3)
        assert len(recent) == 3

    def test_filter_by_severity(self, alert_mgr):
        alert_mgr.drift_detected("churn", drift_share=0.5)   # critical
        alert_mgr.retraining_triggered("churn", "manual", "test")  # info
        critical = alert_mgr.get_recent_alerts(severity=Severity.CRITICAL)
        assert len(critical) == 1
        assert critical[0]["severity"] == Severity.CRITICAL

    def test_empty_returns_empty(self, alert_mgr):
        assert alert_mgr.get_recent_alerts() == []


# ═══════════════════════════════════════════════════════════════════════════
# STUB TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestStubs:

    def test_slack_stub(self, alert_mgr):
        alert_mgr.slack_webhook = "https://hooks.slack.com/test"
        result = alert_mgr.drift_detected("churn", drift_share=0.5)
        assert result is not None  # Should not crash

    def test_email_stub(self, alert_mgr):
        alert_mgr.email_config = {"smtp_host": "smtp.test.com"}
        result = alert_mgr.model_failure("fraud", error="test")
        assert result is not None  # Should not crash

# ============================================================================
# URRIS v3.5 — Structured Logging & Alerting
# ============================================================================
# Centralized alert system for ML operations:
#   - Drift detection alerts
#   - Retraining triggers
#   - Model failures / degradation
#   - Batch scoring anomalies
#
# Alert channels:
#   - Console/log (always)
#   - Email (stub — configure SMTP)
#   - Slack webhook (stub — configure URL)
#
# Usage:
#   from src.monitoring.alerts import AlertManager
#   alerts = AlertManager()
#   alerts.drift_detected("churn", drift_share=0.45, features=["tenure"])
#   alerts.retraining_triggered("fraud", trigger="drift", reason="...")
#   alerts.model_failure("churn", error="OOM during prediction")
# ============================================================================

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALERT_LOG = PROJECT_ROOT / "data" / "alerts.json"


# ═══════════════════════════════════════════════════════════════════════════
# ALERT SEVERITY
# ═══════════════════════════════════════════════════════════════════════════

class Severity:
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


# ═══════════════════════════════════════════════════════════════════════════
# ALERT MANAGER
# ═══════════════════════════════════════════════════════════════════════════


class AlertManager:
    """
    Centralized alert dispatcher for URRIS MLOps events.

    All alerts are:
      1. Logged via loguru (always)
      2. Persisted to alerts.json (always)
      3. Optionally sent to email / Slack (if configured)
    """

    def __init__(
        self,
        slack_webhook: Optional[str] = None,
        email_config: Optional[dict] = None,
        alert_log_path: Optional[str] = None,
    ):
        self.slack_webhook = slack_webhook
        self.email_config = email_config
        self.alert_log_path = Path(alert_log_path) if alert_log_path else ALERT_LOG
        self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)

    # ── High-level alert methods ───────────────────────────────────────

    def drift_detected(
        self,
        model_type: str,
        drift_share: float,
        features: list[str] = None,
        level: str = None,
    ) -> dict:
        """Alert: Data drift detected in production data."""
        if level is None:
            level = Severity.CRITICAL if drift_share > 0.3 else Severity.WARNING

        return self._dispatch(
            event="drift_detected",
            severity=level,
            model_type=model_type,
            message=(
                f"Data drift detected in {model_type} model: "
                f"{drift_share:.0%} features drifted. "
                f"Affected: {features or 'N/A'}"
            ),
            details={
                "drift_share": drift_share,
                "drifted_features": features or [],
            },
        )

    def retraining_triggered(
        self,
        model_type: str,
        trigger: str,
        reason: str,
        status: str = "started",
    ) -> dict:
        """Alert: Retraining pipeline triggered."""
        return self._dispatch(
            event="retraining_triggered",
            severity=Severity.INFO,
            model_type=model_type,
            message=(
                f"Retraining {status} for {model_type} model. "
                f"Trigger: {trigger}. Reason: {reason}"
            ),
            details={
                "trigger": trigger,
                "reason": reason,
                "status": status,
            },
        )

    def model_promoted(
        self,
        model_type: str,
        old_auc: float,
        new_auc: float,
        reason: str,
    ) -> dict:
        """Alert: New model promoted to production."""
        return self._dispatch(
            event="model_promoted",
            severity=Severity.INFO,
            model_type=model_type,
            message=(
                f"New {model_type} model promoted! "
                f"AUC: {old_auc:.4f} → {new_auc:.4f} (+{new_auc - old_auc:.4f}). "
                f"Reason: {reason}"
            ),
            details={
                "old_auc": old_auc,
                "new_auc": new_auc,
                "improvement": round(new_auc - old_auc, 6),
            },
        )

    def model_failure(
        self,
        model_type: str,
        error: str,
        context: Optional[dict] = None,
    ) -> dict:
        """Alert: Model failure during prediction or scoring."""
        return self._dispatch(
            event="model_failure",
            severity=Severity.CRITICAL,
            model_type=model_type,
            message=f"Model failure in {model_type}: {error}",
            details={
                "error": error,
                "context": context or {},
            },
        )

    def performance_degradation(
        self,
        model_type: str,
        current_auc: float,
        baseline_auc: float,
    ) -> dict:
        """Alert: Model performance dropped below baseline."""
        delta = current_auc - baseline_auc
        return self._dispatch(
            event="performance_degradation",
            severity=Severity.WARNING if delta > -0.1 else Severity.CRITICAL,
            model_type=model_type,
            message=(
                f"Performance drop in {model_type}: "
                f"AUC {current_auc:.4f} vs baseline {baseline_auc:.4f} "
                f"(delta: {delta:+.4f})"
            ),
            details={
                "current_auc": current_auc,
                "baseline_auc": baseline_auc,
                "delta": round(delta, 6),
            },
        )

    def batch_anomaly(
        self,
        model_type: str,
        metric: str,
        value: float,
        threshold: float,
    ) -> dict:
        """Alert: Batch scoring produced anomalous results."""
        return self._dispatch(
            event="batch_anomaly",
            severity=Severity.WARNING,
            model_type=model_type,
            message=(
                f"Batch anomaly in {model_type}: "
                f"{metric}={value:.4f} exceeds threshold {threshold:.4f}"
            ),
            details={
                "metric": metric,
                "value": value,
                "threshold": threshold,
            },
        )

    # ── Core dispatcher ────────────────────────────────────────────────

    def _dispatch(
        self,
        event: str,
        severity: str,
        model_type: str,
        message: str,
        details: dict,
    ) -> dict:
        """Dispatch alert to all configured channels."""
        timestamp = datetime.now(timezone.utc).isoformat()

        alert = {
            "timestamp": timestamp,
            "event": event,
            "severity": severity,
            "model_type": model_type,
            "message": message,
            "details": details,
        }

        # Channel 1: Loguru (always)
        self._log(alert)

        # Channel 2: Persist to JSON (always)
        self._persist(alert)

        # Channel 3: Slack (if configured)
        if self.slack_webhook:
            self._send_slack(alert)

        # Channel 4: Email (if configured)
        if self.email_config:
            self._send_email(alert)

        return alert

    def _log(self, alert: dict) -> None:
        """Log alert via loguru at appropriate level."""
        msg = f"[{alert['event'].upper()}] {alert['message']}"

        if alert["severity"] == Severity.CRITICAL:
            logger.error(f"  🚨 {msg}")
        elif alert["severity"] == Severity.WARNING:
            logger.warning(f"  ⚠️  {msg}")
        else:
            logger.info(f"  ℹ️  {msg}")

    def _persist(self, alert: dict) -> None:
        """Append alert to JSON log file."""
        alerts = []
        if self.alert_log_path.exists():
            try:
                alerts = json.loads(self.alert_log_path.read_text())
            except (json.JSONDecodeError, OSError):
                alerts = []

        alerts.append(alert)

        # Keep last 1000 alerts
        if len(alerts) > 1000:
            alerts = alerts[-1000:]

        self.alert_log_path.write_text(json.dumps(alerts, indent=2, default=str))

    # ── Stub: Slack ────────────────────────────────────────────────────

    def _send_slack(self, alert: dict) -> bool:
        """
        Send alert to Slack webhook (stub).

        To enable:
            alerts = AlertManager(slack_webhook="https://hooks.slack.com/...")

        Production implementation would use:
            import requests
            requests.post(self.slack_webhook, json={
                "text": f"*{alert['severity'].upper()}*: {alert['message']}",
                "blocks": [...]
            })
        """
        logger.debug(f"  [SLACK STUB] Would send: {alert['message'][:100]}")
        return True

    # ── Stub: Email ────────────────────────────────────────────────────

    def _send_email(self, alert: dict) -> bool:
        """
        Send alert via email (stub).

        To enable:
            alerts = AlertManager(email_config={
                "smtp_host": "smtp.gmail.com",
                "smtp_port": 587,
                "from": "urris@company.com",
                "to": ["team@company.com"],
                "password": "app-password",
            })

        Production implementation would use smtplib.
        """
        logger.debug(f"  [EMAIL STUB] Would send: {alert['message'][:100]}")
        return True

    # ── Query alerts ───────────────────────────────────────────────────

    def get_recent_alerts(
        self, n: int = 20, severity: Optional[str] = None,
    ) -> list[dict]:
        """Retrieve recent alerts, optionally filtered by severity."""
        if not self.alert_log_path.exists():
            return []

        try:
            alerts = json.loads(self.alert_log_path.read_text())
        except (json.JSONDecodeError, OSError):
            return []

        if severity:
            alerts = [a for a in alerts if a.get("severity") == severity]

        return alerts[-n:]

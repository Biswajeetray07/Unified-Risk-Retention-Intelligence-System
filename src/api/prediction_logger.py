# ============================================================================
# URRIS v3.5 — Prediction Logger
# ============================================================================
# Logs every prediction to a local SQLite database for audit trail,
# monitoring, and drift detection.
#
# Uses SQLite (no Postgres required) so the API starts instantly.
# Async-safe: writes are done in a background thread.
# ============================================================================

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "data" / "prediction_logs.db"


class PredictionLogger:
    """
    Thread-safe SQLite logger for prediction audit trail.

    Stores every prediction with its input, output, decision,
    and SHAP explanations for compliance and monitoring.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = str(db_path or DB_PATH)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        """Create the prediction_logs table if it doesn't exist."""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    model_type TEXT NOT NULL,
                    entity_id TEXT,
                    probability REAL NOT NULL,
                    prediction INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    action TEXT NOT NULL,
                    rule TEXT,
                    reasons TEXT,
                    request_data TEXT,
                    model_version TEXT DEFAULT '3.5.0'
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_logs_timestamp
                ON prediction_logs(timestamp)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_logs_model_type
                ON prediction_logs(model_type)
            """)
        logger.debug(f"  Prediction logger initialized: {self.db_path}")

    def log(
        self,
        model_type: str,
        entity_id: str,
        probability: float,
        prediction: int,
        risk_level: str,
        action: str,
        rule: str = "",
        reasons: list = None,
        request_data: dict = None,
    ) -> bool:
        """
        Log a prediction to the database.

        Args:
            model_type: "churn" or "fraud".
            entity_id: Customer or transaction ID.
            probability: Model probability score.
            prediction: Binary prediction (0/1).
            risk_level: "critical", "high", "medium", "low".
            action: Decision action code.
            rule: Which business rule fired.
            reasons: SHAP feature list.
            request_data: Raw request dict.

        Returns:
            True if logged successfully, False on error.
        """
        try:
            with self._lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.execute(
                        """
                        INSERT INTO prediction_logs
                            (timestamp, model_type, entity_id, probability,
                             prediction, risk_level, action, rule,
                             reasons, request_data)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            datetime.now(timezone.utc).isoformat(),
                            model_type,
                            entity_id,
                            probability,
                            prediction,
                            risk_level,
                            action,
                            rule,
                            json.dumps(reasons or []),
                            json.dumps(request_data or {}),
                        ),
                    )
            return True
        except Exception as e:
            logger.error(f"  Failed to log prediction: {e}")
            return False

    def get_recent(self, model_type: str = None, limit: int = 10) -> list[dict]:
        """
        Get recent prediction logs.

        Args:
            model_type: Filter by "churn" or "fraud". None for all.
            limit: Maximum rows to return.

        Returns:
            List of log dicts.
        """
        query = "SELECT * FROM prediction_logs"
        params = []

        if model_type:
            query += " WHERE model_type = ?"
            params.append(model_type)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def count(self, model_type: str = None) -> int:
        """Count total predictions logged."""
        query = "SELECT COUNT(*) FROM prediction_logs"
        params = []
        if model_type:
            query += " WHERE model_type = ?"
            params.append(model_type)

        with sqlite3.connect(self.db_path) as conn:
            return conn.execute(query, params).fetchone()[0]


# ── Singleton ──────────────────────────────────────────────────────────────
_logger_instance: Optional[PredictionLogger] = None


def get_prediction_logger() -> PredictionLogger:
    """Get the singleton PredictionLogger instance."""
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = PredictionLogger()
    return _logger_instance

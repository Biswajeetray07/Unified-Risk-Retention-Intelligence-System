# ============================================================================
# URRIS v3.5 — Tests for Batch Scoring Pipeline
# ============================================================================
# Tests the BatchStore, churn/fraud batch jobs, and queue routing
# using a temporary SQLite DB and mocked models.
# ============================================================================

import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from pathlib import Path

from src.batch.batch_scoring import BatchStore, run_churn_batch, run_fraud_batch


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def store(tmp_path):
    """Create a BatchStore with a temp database."""
    return BatchStore(db_path=str(tmp_path / "test_batch.db"))


@pytest.fixture
def mock_manager():
    """Mock ModelManager with fake churn and fraud models."""
    from src.api.dependencies import ModelManager

    manager = ModelManager()

    churn_mock = MagicMock()
    churn_mock.predict_proba.return_value = np.column_stack([
        np.random.uniform(0, 1, 500),
        np.random.uniform(0, 1, 500),
    ])
    churn_mock.n_features_in_ = 25

    fraud_mock = MagicMock()
    fraud_mock.predict_proba.return_value = np.column_stack([
        np.random.uniform(0, 1, 1000),
        np.random.uniform(0, 1, 1000),
    ])
    fraud_mock.n_features_in_ = 30

    manager.models = {"churn": churn_mock, "fraud": fraud_mock}
    manager.ready = True
    return manager


# ═══════════════════════════════════════════════════════════════════════════
# BATCH STORE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestBatchStore:
    """Tests for the BatchStore database layer."""

    def test_creates_tables(self, store):
        """Tables should exist after init."""
        import sqlite3
        with sqlite3.connect(store.db_path) as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            names = [t[0] for t in tables]
            assert "churn_predictions" in names
            assert "fraud_predictions" in names
            assert "retention_queue" in names
            assert "fraud_queue" in names
            assert "batch_runs" in names

    def test_insert_churn_predictions(self, store):
        records = [{
            "batch_id": "test_01", "customer_id": "cust_1",
            "probability": 0.75, "risk_level": "high",
            "action": "engagement_email", "priority": 3,
            "scored_at": "2026-01-01T00:00:00Z",
        }]
        count = store.insert_churn_predictions("test_01", records)
        assert count == 1

    def test_insert_fraud_predictions(self, store):
        records = [{
            "batch_id": "test_02", "transaction_id": "txn_1",
            "customer_id": "cust_1", "amount": 500.0,
            "probability": 0.95, "risk_level": "critical",
            "action": "block_transaction", "priority": 1,
            "scored_at": "2026-01-01T00:00:00Z",
        }]
        count = store.insert_fraud_predictions("test_02", records)
        assert count == 1

    def test_insert_retention_queue(self, store):
        items = [{
            "batch_id": "test_01", "customer_id": "cust_1",
            "probability": 0.85, "action": "offer_discount",
            "priority": 1, "reason": "High risk",
            "created_at": "2026-01-01T00:00:00Z",
        }]
        count = store.insert_retention_queue("test_01", items)
        assert count == 1

    def test_insert_fraud_queue(self, store):
        items = [{
            "batch_id": "test_02", "transaction_id": "txn_1",
            "customer_id": "cust_1", "amount": 5000.0,
            "probability": 0.92, "action": "block_transaction",
            "priority": 1, "reason": "Critical fraud",
            "created_at": "2026-01-01T00:00:00Z",
        }]
        count = store.insert_fraud_queue("test_02", items)
        assert count == 1

    def test_get_queue(self, store):
        items = [
            {
                "batch_id": "test_01", "customer_id": "cust_1",
                "probability": 0.85, "action": "offer_discount",
                "priority": 1, "reason": "Critical",
                "created_at": "2026-01-01T00:00:00Z",
            },
            {
                "batch_id": "test_01", "customer_id": "cust_2",
                "probability": 0.65, "action": "engagement_email",
                "priority": 3, "reason": "High",
                "created_at": "2026-01-01T00:00:00Z",
            },
        ]
        store.insert_retention_queue("test_01", items)
        result = store.get_queue("retention")
        assert len(result) == 2
        # Sorted by priority
        assert result[0]["priority"] <= result[1]["priority"]

    def test_log_batch_run(self, store):
        run = {
            "batch_id": "test_01", "job_type": "churn",
            "records_scored": 100, "high_risk_count": 15,
            "queue_count": 15, "duration_seconds": 3.5,
            "started_at": "2026-01-01T00:00:00Z",
            "completed_at": "2026-01-01T00:00:03Z",
        }
        store.log_batch_run(run)
        # Should not raise


# ═══════════════════════════════════════════════════════════════════════════
# CHURN BATCH JOB TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestChurnBatch:
    """Tests for run_churn_batch()."""

    def test_returns_summary(self, store, mock_manager):
        with patch("src.api.dependencies.get_model_manager", return_value=mock_manager):
            result = run_churn_batch(store=store, n_customers=500, seed=42)

        assert isinstance(result, dict)
        assert "batch_id" in result
        assert result["job_type"] == "churn"

    def test_scores_all_records(self, store, mock_manager):
        with patch("src.api.dependencies.get_model_manager", return_value=mock_manager):
            result = run_churn_batch(store=store, n_customers=500, seed=42)

        assert result["records_scored"] > 0

    def test_has_timing(self, store, mock_manager):
        with patch("src.api.dependencies.get_model_manager", return_value=mock_manager):
            result = run_churn_batch(store=store, n_customers=500, seed=42)

        assert result["duration_seconds"] > 0

    def test_routes_to_queue(self, store, mock_manager):
        # Force some high scores
        high_probas = np.column_stack([
            np.full(500, 0.1),
            np.full(500, 0.9),
        ])
        mock_manager.models["churn"].predict_proba.return_value = high_probas

        with patch("src.api.dependencies.get_model_manager", return_value=mock_manager):
            result = run_churn_batch(store=store, n_customers=500, seed=42)

        assert result["queue_count"] > 0
        queue = store.get_queue("retention")
        assert len(queue) > 0


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD BATCH JOB TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFraudBatch:
    """Tests for run_fraud_batch()."""

    def test_returns_summary(self, store, mock_manager):
        with patch("src.api.dependencies.get_model_manager", return_value=mock_manager):
            result = run_fraud_batch(store=store, n_transactions=1000, seed=42)

        assert isinstance(result, dict)
        assert result["job_type"] == "fraud"

    def test_scores_all_records(self, store, mock_manager):
        with patch("src.api.dependencies.get_model_manager", return_value=mock_manager):
            result = run_fraud_batch(store=store, n_transactions=1000, seed=42)

        assert result["records_scored"] > 0

    def test_has_timing(self, store, mock_manager):
        with patch("src.api.dependencies.get_model_manager", return_value=mock_manager):
            result = run_fraud_batch(store=store, n_transactions=1000, seed=42)

        assert result["duration_seconds"] > 0

    def test_routes_to_fraud_queue(self, store, mock_manager):
        high_probas = np.column_stack([
            np.full(1000, 0.05),
            np.full(1000, 0.95),
        ])
        mock_manager.models["fraud"].predict_proba.return_value = high_probas

        with patch("src.api.dependencies.get_model_manager", return_value=mock_manager):
            result = run_fraud_batch(store=store, n_transactions=1000, seed=42)

        assert result["queue_count"] > 0
        queue = store.get_queue("fraud")
        assert len(queue) > 0


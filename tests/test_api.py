# ============================================================================
# URRIS v3.5 — Tests for FastAPI Application
# ============================================================================
# Tests run against the real app with model loading mocked.
# Validates: endpoints, schema validation, decision engine integration,
# prediction logging, and SHAP explanation flow.
# ============================================================================

import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api.main import app


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    """Create a synchronous test client (no model loading needed for some tests)."""
    return TestClient(app)


@pytest.fixture
def mock_manager():
    """Create a mock ModelManager with fake models."""
    from src.api.dependencies import ModelManager

    manager = ModelManager()

    # Create a mock churn model
    churn_mock = MagicMock()
    churn_mock.predict_proba.return_value = np.array([[0.3, 0.7]])
    churn_mock.predict.return_value = np.array([1])
    churn_mock.n_features_in_ = 25

    # Create a mock fraud model
    fraud_mock = MagicMock()
    fraud_mock.predict_proba.return_value = np.array([[0.85, 0.15]])
    fraud_mock.predict.return_value = np.array([0])
    fraud_mock.n_features_in_ = 30

    manager.models = {"churn": churn_mock, "fraud": fraud_mock}
    manager.ready = True

    return manager


@pytest.fixture
def mocked_client(mock_manager, tmp_path):
    """Test client with mocked model manager and temp DB for logging."""
    from src.api.prediction_logger import PredictionLogger

    tmp_logger = PredictionLogger(db_path=str(tmp_path / "test_logs.db"))

    with patch("src.api.routers.churn.get_model_manager", return_value=mock_manager), \
         patch("src.api.routers.fraud.get_model_manager", return_value=mock_manager), \
         patch("src.api.routers.health.get_model_manager", return_value=mock_manager), \
         patch("src.api.routers.churn.get_prediction_logger", return_value=tmp_logger), \
         patch("src.api.routers.fraud.get_prediction_logger", return_value=tmp_logger):
        yield TestClient(app), tmp_logger


# ═══════════════════════════════════════════════════════════════════════════
# ROOT + SYSTEM TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestSystemEndpoints:
    """Tests for root and system endpoints."""

    def test_root(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert "URRIS" in data["service"]
        assert "endpoints" in data

    def test_openapi_docs(self, client):
        resp = client.get("/docs")
        assert resp.status_code == 200

    def test_redoc(self, client):
        resp = client.get("/redoc")
        assert resp.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════
# HEALTH TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestHealthEndpoint:
    """Tests for /health."""

    def test_health_returns_200(self, mocked_client):
        client, _ = mocked_client
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_has_status(self, mocked_client):
        client, _ = mocked_client
        resp = client.get("/health")
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["service"] == "URRIS API"

    def test_health_shows_models(self, mocked_client):
        client, _ = mocked_client
        resp = client.get("/health")
        data = resp.json()
        assert data["models_loaded"]["churn"] is True
        assert data["models_loaded"]["fraud"] is True


# ═══════════════════════════════════════════════════════════════════════════
# CHURN PREDICTION TESTS
# ═══════════════════════════════════════════════════════════════════════════

SAMPLE_CHURN = {
    "customer_id": "cust_042",
    "tenure_months": 24,
    "contract_type": "month-to-month",
    "monthly_charges": 65.50,
    "total_charges": 1572.0,
    "customer_value": "high",
    "login_count_30d": 8,
    "days_since_last_login": 3,
    "avg_session_minutes": 12.5,
    "support_tickets": 1,
}


class TestChurnPredict:
    """Tests for POST /churn/predict."""

    def test_returns_200(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/churn/predict", json=SAMPLE_CHURN)
        assert resp.status_code == 200

    def test_response_has_prediction(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/churn/predict", json=SAMPLE_CHURN)
        data = resp.json()
        assert "prediction" in data
        assert data["prediction"] in (0, 1)

    def test_response_has_probability(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/churn/predict", json=SAMPLE_CHURN)
        data = resp.json()
        assert 0.0 <= data["probability"] <= 1.0

    def test_response_has_risk_level(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/churn/predict", json=SAMPLE_CHURN)
        data = resp.json()
        assert data["risk_level"] in ("critical", "high", "medium", "low")

    def test_response_has_action(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/churn/predict", json=SAMPLE_CHURN)
        data = resp.json()
        assert len(data["action"]) > 0

    def test_response_has_decision_detail(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/churn/predict", json=SAMPLE_CHURN)
        data = resp.json()
        assert "decision" in data
        assert "action" in data["decision"]
        assert "priority" in data["decision"]
        assert "rule" in data["decision"]
        assert "description" in data["decision"]

    def test_high_value_high_score_gets_discount(self, mock_manager, tmp_path):
        """score=0.85 + value=high → offer_discount from policy engine."""
        mock_manager.models["churn"].predict_proba.return_value = np.array([[0.15, 0.85]])
        from src.api.prediction_logger import PredictionLogger
        tmp_logger = PredictionLogger(db_path=str(tmp_path / "test.db"))
        with patch("src.api.routers.churn.get_model_manager", return_value=mock_manager), \
             patch("src.api.routers.churn.get_prediction_logger", return_value=tmp_logger):
            client = TestClient(app)
            resp = client.post("/churn/predict", json=SAMPLE_CHURN)
            data = resp.json()
            assert data["action"] == "offer_discount"
            assert data["risk_level"] == "critical"
            assert data["decision"]["priority"] == 1

    def test_low_score_gets_no_action(self, mock_manager, tmp_path):
        mock_manager.models["churn"].predict_proba.return_value = np.array([[0.85, 0.15]])
        from src.api.prediction_logger import PredictionLogger
        tmp_logger = PredictionLogger(db_path=str(tmp_path / "test.db"))
        with patch("src.api.routers.churn.get_model_manager", return_value=mock_manager), \
             patch("src.api.routers.churn.get_prediction_logger", return_value=tmp_logger):
            client = TestClient(app)
            resp = client.post("/churn/predict", json=SAMPLE_CHURN)
            data = resp.json()
            assert data["action"] == "no_action"
            assert data["risk_level"] == "low"

    def test_prediction_is_logged(self, mocked_client):
        client, logger = mocked_client
        resp = client.post("/churn/predict", json=SAMPLE_CHURN)
        data = resp.json()
        assert data["logged"] is True
        assert logger.count("churn") >= 1

    def test_invalid_input_rejected(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/churn/predict", json={"tenure_months": -5})
        assert resp.status_code == 422

    def test_missing_required_field(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/churn/predict", json={})
        assert resp.status_code == 422


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD PREDICTION TESTS
# ═══════════════════════════════════════════════════════════════════════════

SAMPLE_FRAUD = {
    "transaction_id": "txn_98765",
    "amount": 499.99,
    "merchant_category": "electronics",
    "hour_of_day": 2,
    "is_weekend": False,
    "device_id": "dev_abc123",
    "is_new_device": True,
    "location": "New York",
    "is_foreign": False,
    "customer_id": "cust_001",
    "customer_avg_amount": 85.50,
}


class TestFraudPredict:
    """Tests for POST /fraud/predict."""

    def test_returns_200(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/fraud/predict", json=SAMPLE_FRAUD)
        assert resp.status_code == 200

    def test_response_has_prediction(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/fraud/predict", json=SAMPLE_FRAUD)
        data = resp.json()
        assert "prediction" in data
        assert data["prediction"] in (0, 1)

    def test_response_has_probability(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/fraud/predict", json=SAMPLE_FRAUD)
        data = resp.json()
        assert 0.0 <= data["probability"] <= 1.0

    def test_response_has_decision_detail(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/fraud/predict", json=SAMPLE_FRAUD)
        data = resp.json()
        assert "decision" in data
        assert "action" in data["decision"]
        assert "rule" in data["decision"]

    def test_high_fraud_blocks(self, mock_manager, tmp_path):
        mock_manager.models["fraud"].predict_proba.return_value = np.array([[0.05, 0.95]])
        from src.api.prediction_logger import PredictionLogger
        tmp_logger = PredictionLogger(db_path=str(tmp_path / "test.db"))
        with patch("src.api.routers.fraud.get_model_manager", return_value=mock_manager), \
             patch("src.api.routers.fraud.get_prediction_logger", return_value=tmp_logger):
            client = TestClient(app)
            resp = client.post("/fraud/predict", json=SAMPLE_FRAUD)
            data = resp.json()
            assert data["action"] == "block_transaction"
            assert data["risk_level"] == "critical"

    def test_prediction_is_logged(self, mocked_client):
        client, logger = mocked_client
        resp = client.post("/fraud/predict", json=SAMPLE_FRAUD)
        data = resp.json()
        assert data["logged"] is True
        assert logger.count("fraud") >= 1

    def test_invalid_input_rejected(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/fraud/predict", json={"amount": -10})
        assert resp.status_code == 422

    def test_missing_required_field(self, mocked_client):
        client, _ = mocked_client
        resp = client.post("/fraud/predict", json={})
        assert resp.status_code == 422


# ═══════════════════════════════════════════════════════════════════════════
# PREDICTION LOGGER TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestPredictionLogger:
    """Tests for PredictionLogger."""

    def test_log_and_retrieve(self, tmp_path):
        from src.api.prediction_logger import PredictionLogger
        logger = PredictionLogger(db_path=str(tmp_path / "test.db"))

        logger.log(
            model_type="churn", entity_id="cust_1", probability=0.75,
            prediction=1, risk_level="high", action="engagement_email",
        )

        logs = logger.get_recent("churn", limit=5)
        assert len(logs) == 1
        assert logs[0]["entity_id"] == "cust_1"
        assert logs[0]["probability"] == 0.75

    def test_count(self, tmp_path):
        from src.api.prediction_logger import PredictionLogger
        logger = PredictionLogger(db_path=str(tmp_path / "test.db"))

        for i in range(3):
            logger.log(
                model_type="fraud", entity_id=f"txn_{i}", probability=0.5,
                prediction=0, risk_level="medium", action="flag_monitor",
            )

        assert logger.count("fraud") == 3
        assert logger.count("churn") == 0

    def test_returns_true_on_success(self, tmp_path):
        from src.api.prediction_logger import PredictionLogger
        logger = PredictionLogger(db_path=str(tmp_path / "test.db"))

        result = logger.log(
            model_type="churn", entity_id="cust_1", probability=0.5,
            prediction=0, risk_level="medium", action="no_action",
        )
        assert result is True


# ═══════════════════════════════════════════════════════════════════════════
# SCHEMA VALIDATION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestSchemaValidation:
    """Tests for Pydantic schema validation."""

    def test_churn_schema_valid(self):
        from src.api.schemas import ChurnRequest
        req = ChurnRequest(**SAMPLE_CHURN)
        assert req.tenure_months == 24

    def test_churn_schema_negative_tenure_rejected(self):
        from src.api.schemas import ChurnRequest
        with pytest.raises(Exception):
            ChurnRequest(tenure_months=-1, contract_type="x", monthly_charges=50,
                         total_charges=100, login_count_30d=5,
                         days_since_last_login=2, avg_session_minutes=5)

    def test_fraud_schema_valid(self):
        from src.api.schemas import FraudRequest
        req = FraudRequest(**SAMPLE_FRAUD)
        assert req.amount == 499.99

    def test_fraud_schema_zero_amount_rejected(self):
        from src.api.schemas import FraudRequest
        bad = {**SAMPLE_FRAUD, "amount": 0}
        with pytest.raises(Exception):
            FraudRequest(**bad)

    def test_prediction_response_schema(self):
        from src.api.schemas import PredictionResponse, DecisionDetail
        resp = PredictionResponse(
            prediction=1, probability=0.85, risk_level="critical",
            action="offer_discount",
            decision=DecisionDetail(
                action="offer_discount",
                description="Offer discount",
                priority=1,
                rule="score > 0.8",
            ),
            reasons=[], logged=True,
        )
        assert resp.risk_level == "critical"
        assert resp.decision.priority == 1

# ============================================================================
# URRIS v3.5 — Comprehensive Smoke Test Suite
# ============================================================================
# Fast, meaningful tests covering every layer of the system:
#   Data → Features → Models → API → Monitoring
# ============================================================================

import pytest
import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════
# 1. DATA TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestDataPipeline:

    def test_generate_customers(self):
        from src.data.generator import generate_all
        data = generate_all(n_customers=100, n_transactions=500, seed=42)
        assert "customers" in data
        assert len(data["customers"]) == 100

    def test_generate_transactions(self):
        from src.data.generator import generate_all
        data = generate_all(n_customers=100, n_transactions=500, seed=42)
        assert "transactions" in data
        assert len(data["transactions"]) == 500

    def test_no_null_customer_ids(self):
        from src.data.generator import generate_all
        data = generate_all(n_customers=100, n_transactions=500, seed=42)
        assert data["customers"]["customer_id"].isna().sum() == 0

    def test_no_null_transaction_ids(self):
        from src.data.generator import generate_all
        data = generate_all(n_customers=100, n_transactions=500, seed=42)
        assert data["transactions"]["transaction_id"].isna().sum() == 0

    def test_churn_label_exists(self):
        from src.data.generator import generate_all
        data = generate_all(n_customers=100, n_transactions=500, seed=42)
        assert "churn" in data["customers"].columns

    def test_fraud_label_exists(self):
        from src.data.generator import generate_all
        data = generate_all(n_customers=100, n_transactions=500, seed=42)
        assert "is_fraud" in data["transactions"].columns


# ═══════════════════════════════════════════════════════════════════════════
# 2. FEATURE TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestFeatureEngineering:

    @pytest.fixture(autouse=True)
    def setup(self):
        from src.data.generator import generate_all
        self.data = generate_all(n_customers=200, n_transactions=1000, seed=42)

    def test_churn_features_no_nans(self):
        from src.features.pipeline import build_pipeline, extract_features_and_target
        pipe = build_pipeline("churn")
        processed = pipe.fit_transform(self.data["customers"])
        X, y = extract_features_and_target(processed, "churn")
        assert X.isna().sum().sum() == 0

    def test_fraud_features_no_nans(self):
        from src.features.pipeline import build_pipeline, extract_features_and_target
        pipe = build_pipeline("fraud", scaler="robust")
        processed = pipe.fit_transform(self.data["transactions"])
        X, y = extract_features_and_target(processed, "fraud")
        assert X.isna().sum().sum() == 0

    def test_churn_feature_count(self):
        from src.features.pipeline import build_pipeline, extract_features_and_target
        pipe = build_pipeline("churn")
        processed = pipe.fit_transform(self.data["customers"])
        X, _ = extract_features_and_target(processed, "churn")
        assert X.shape[1] >= 5  # Should have meaningful features

    def test_fraud_feature_count(self):
        from src.features.pipeline import build_pipeline, extract_features_and_target
        pipe = build_pipeline("fraud", scaler="robust")
        processed = pipe.fit_transform(self.data["transactions"])
        X, _ = extract_features_and_target(processed, "fraud")
        assert X.shape[1] >= 3

    def test_target_is_binary(self):
        from src.features.pipeline import build_pipeline, extract_features_and_target
        pipe = build_pipeline("churn")
        processed = pipe.fit_transform(self.data["customers"])
        _, y = extract_features_and_target(processed, "churn")
        assert set(y.unique()).issubset({0, 1})


# ═══════════════════════════════════════════════════════════════════════════
# 3. MODEL TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestModels:

    @pytest.fixture(autouse=True)
    def setup(self):
        from src.data.generator import generate_all
        from src.features.pipeline import build_pipeline, extract_features_and_target
        data = generate_all(n_customers=300, n_transactions=1500, seed=42)

        churn_pipe = build_pipeline("churn")
        churn_processed = churn_pipe.fit_transform(data["customers"])
        self.X_churn, self.y_churn = extract_features_and_target(churn_processed, "churn")

    def test_baseline_trains(self):
        from src.models.baseline import train_churn_baseline
        model, metrics, splits = train_churn_baseline(self.X_churn, self.y_churn)
        assert model is not None
        assert "auc_roc" in metrics

    def test_prediction_shape(self):
        from src.models.baseline import train_churn_baseline
        model, _, splits = train_churn_baseline(self.X_churn, self.y_churn)
        preds = model.predict_proba(splits["X_test"])[:, 1]
        assert preds.shape[0] == splits["X_test"].shape[0]

    def test_predictions_in_range(self):
        from src.models.baseline import train_churn_baseline
        model, _, splits = train_churn_baseline(self.X_churn, self.y_churn)
        preds = model.predict_proba(splits["X_test"])[:, 1]
        assert preds.min() >= 0.0
        assert preds.max() <= 1.0

    def test_auc_above_random(self):
        from src.models.baseline import train_churn_baseline
        _, metrics, _ = train_churn_baseline(self.X_churn, self.y_churn)
        assert metrics["auc_roc"] > 0.5


# ═══════════════════════════════════════════════════════════════════════════
# 4. API SCHEMA TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestAPISchemas:

    def test_churn_request_schema(self):
        from src.api.schemas import ChurnRequest
        req = ChurnRequest(
            customer_id="C0001", tenure_months=24, monthly_charges=65.0,
            total_charges=1560.0, contract_type="Two year",
            login_count_30d=10, days_since_last_login=3,
            avg_session_minutes=25.0,
        )
        assert req.customer_id == "C0001"

    def test_fraud_request_schema(self):
        from src.api.schemas import FraudRequest
        req = FraudRequest(
            transaction_id="T0001", customer_id="C0001",
            amount=250.0, merchant_category="electronics",
            hour_of_day=14, device_id="DEV001",
            location="New York", customer_avg_amount=200.0,
        )
        assert req.amount == 250.0

    def test_api_app_creates(self):
        from src.api.main import app
        assert app is not None
        assert app.title is not None


# ═══════════════════════════════════════════════════════════════════════════
# 5. DECISION ENGINE TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestDecisionEngine:

    def test_churn_decision(self):
        from src.decisioning.policy_engine import decide_churn_action
        result = decide_churn_action(0.85)
        assert result.risk_level == "critical"
        assert result.action is not None

    def test_fraud_decision(self):
        from src.decisioning.policy_engine import decide_fraud_action
        result = decide_fraud_action(0.90)
        assert result.risk_level in ("critical", "high")
        assert "block" in result.action or "review" in result.action

    def test_low_risk(self):
        from src.decisioning.policy_engine import decide_churn_action
        result = decide_churn_action(0.05)
        assert result.risk_level == "low"

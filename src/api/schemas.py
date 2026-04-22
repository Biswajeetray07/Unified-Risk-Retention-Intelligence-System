# ============================================================================
# URRIS v3.5 — Pydantic Schemas (Request/Response Models)
# ============================================================================
# Strict validation for API inputs and standardized response format.
# All fields have defaults where sensible to make the API easy to test.
# ============================================================================

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════════════
# REQUEST SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════


class ChurnRequest(BaseModel):
    """
    Customer data for churn prediction.

    Maps directly to the raw fields expected by the churn feature pipeline.
    The pipeline handles all feature engineering internally.
    """

    # ── Account info ───────────────────────────────────────────────────
    customer_id: str = Field("unknown", description="Customer identifier")
    tenure_months: float = Field(..., ge=0, le=120, description="Months as customer")
    contract_type: str = Field(
        ..., description="Contract type: month-to-month, one_year, two_year"
    )
    monthly_charges: float = Field(..., ge=0, description="Current monthly charge ($)")
    total_charges: float = Field(..., ge=0, description="Lifetime total charges ($)")
    customer_value: str = Field(
        "medium", description="Customer segment: high, medium, low"
    )

    # ── Behavior ───────────────────────────────────────────────────────
    login_count_30d: int = Field(..., ge=0, description="Logins in the last 30 days")
    days_since_last_login: int = Field(
        ..., ge=0, description="Days since most recent login"
    )
    avg_session_minutes: float = Field(
        ..., ge=0, description="Average session duration (minutes)"
    )
    support_tickets: int = Field(0, ge=0, description="Support tickets filed")

    model_config = {"json_schema_extra": {"examples": [{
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
    }]}}


class FraudRequest(BaseModel):
    """
    Transaction data for fraud prediction.

    Maps directly to the raw fields expected by the fraud feature pipeline.
    """

    # ── Transaction ────────────────────────────────────────────────────
    transaction_id: str = Field("unknown", description="Transaction identifier")
    amount: float = Field(..., gt=0, description="Transaction amount ($)")
    merchant_category: str = Field(
        ..., description="Merchant category (e.g., electronics, grocery)"
    )

    # ── Temporal ───────────────────────────────────────────────────────
    hour_of_day: int = Field(..., ge=0, le=23, description="Hour of transaction (0-23)")
    is_weekend: bool = Field(False, description="Whether transaction is on weekend")

    # ── Device ─────────────────────────────────────────────────────────
    device_id: str = Field(..., description="Device identifier")
    is_new_device: bool = Field(False, description="Whether device is new/unseen")

    # ── Location ───────────────────────────────────────────────────────
    location: str = Field(..., description="Transaction location/city")
    is_foreign: bool = Field(False, description="Whether transaction is international")

    # ── Customer context ───────────────────────────────────────────────
    customer_id: str = Field(..., description="Customer identifier")
    customer_avg_amount: float = Field(
        ..., ge=0, description="Customer's historical average transaction amount"
    )

    model_config = {"json_schema_extra": {"examples": [{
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
    }]}}


# ═══════════════════════════════════════════════════════════════════════════
# RESPONSE SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════


class ReasonDetail(BaseModel):
    """A single feature contributing to the prediction."""

    feature: str = Field(..., description="Feature name")
    impact: float = Field(..., description="SHAP contribution (+/-)")


class DecisionDetail(BaseModel):
    """Business decision from the policy engine."""

    action: str = Field(..., description="Recommended action code")
    description: str = Field(..., description="Human-readable action description")
    priority: int = Field(..., ge=1, le=4, description="Priority 1 (highest) to 4")
    rule: str = Field(..., description="Which business rule fired (audit trail)")


class PredictionResponse(BaseModel):
    """
    Standardized prediction response for both churn and fraud.

    Includes ML prediction, policy engine decision, and SHAP explanations.
    """

    # ── ML prediction ──────────────────────────────────────────────────
    prediction: int = Field(..., description="Binary prediction (0 or 1)")
    probability: float = Field(..., ge=0, le=1, description="Probability of positive class")

    # ── Business decision ──────────────────────────────────────────────
    risk_level: str = Field(..., description="critical, high, medium, or low")
    action: str = Field(..., description="Recommended action code")
    decision: DecisionDetail = Field(..., description="Full decision detail with audit trail")

    # ── Explanations ───────────────────────────────────────────────────
    reasons: list[ReasonDetail] = Field(
        default_factory=list, description="Top contributing features (SHAP)"
    )

    # ── Metadata ───────────────────────────────────────────────────────
    model_version: str = Field("3.5.0", description="Model version")
    logged: bool = Field(False, description="Whether prediction was logged to DB")

    model_config = {"json_schema_extra": {"examples": [{
        "prediction": 1,
        "probability": 0.82,
        "risk_level": "critical",
        "action": "offer_discount",
        "decision": {
            "action": "offer_discount",
            "description": "Offer personalized discount + personal call from account manager",
            "priority": 1,
            "rule": "score(0.82) > critical(0.8) AND value=high",
        },
        "reasons": [
            {"feature": "charge_per_login", "impact": 0.34},
            {"feature": "is_inactive", "impact": 0.21},
            {"feature": "tenure_months", "impact": -0.18},
        ],
        "model_version": "3.5.0",
        "logged": True,
    }]}}


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    service: str
    version: str
    models_loaded: dict[str, bool]

# ============================================================================
# URRIS v3.5 — Churn Prediction Router
# ============================================================================
# POST /churn/predict
#   Input:  ChurnRequest (customer data)
#   Output: PredictionResponse (ML + decision + SHAP reasons)
#
# Pipeline: Request → Features → Model → Decision Engine → SHAP → Log → Response
# ============================================================================

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from loguru import logger

from src.api.schemas import (
    ChurnRequest, PredictionResponse, DecisionDetail, ReasonDetail,
)
from src.api.dependencies import get_model_manager
from src.api.prediction_logger import get_prediction_logger
from src.decisioning.policy_engine import decide_churn_action

router = APIRouter(prefix="/churn", tags=["Churn Prediction"])


def _build_churn_features(req: ChurnRequest) -> pd.DataFrame:
    """
    Convert a ChurnRequest into the feature vector the model expects.

    This mirrors the feature engineering in churn_features.py but for
    a single customer (real-time inference).
    """
    # ── RFM features ───────────────────────────────────────────────────
    rfm_recency = req.days_since_last_login
    rfm_frequency = req.login_count_30d
    rfm_monetary = req.total_charges

    rfm_r_score = max(1, min(5, 6 - int(rfm_recency / 7)))
    rfm_f_score = max(1, min(5, int(rfm_frequency / 5) + 1))
    rfm_m_score = max(1, min(5, int(rfm_monetary / 500) + 1))
    rfm_score = rfm_r_score + rfm_f_score + rfm_m_score

    # ── Engagement features ────────────────────────────────────────────
    avg_session_depth = req.avg_session_minutes
    session_intensity = (
        req.login_count_30d * req.avg_session_minutes
        if req.avg_session_minutes > 0 else 0
    )
    engagement_ratio = req.login_count_30d / max(req.days_since_last_login, 1)
    login_frequency_norm = req.login_count_30d / 30.0
    is_power_user = 1 if req.login_count_30d > 20 else 0
    session_quality_score = min(req.avg_session_minutes / 10.0, 5.0)

    # ── Behavioral features ────────────────────────────────────────────
    is_inactive = 1 if req.days_since_last_login > 14 else 0
    inactivity_severity = min(req.days_since_last_login / 30.0, 3.0)
    support_burden = req.support_tickets
    has_support_tickets = 1 if req.support_tickets > 0 else 0
    charge_per_login = req.monthly_charges / max(req.login_count_30d, 1)
    is_high_value_at_risk = (
        1 if req.monthly_charges > 70 and req.days_since_last_login > 7 else 0
    )

    # ── Account features ───────────────────────────────────────────────
    tenure_months = req.tenure_months
    contract_map = {"month-to-month": 0, "one_year": 1, "two_year": 2}
    tenure_bucket_encoded = min(int(req.tenure_months / 12), 5)
    contract_commitment = contract_map.get(req.contract_type, 0)
    charge_growth_ratio = (
        req.monthly_charges / max(req.total_charges / max(req.tenure_months, 1), 0.01)
    )
    is_new_customer = 1 if req.tenure_months < 6 else 0
    monthly_to_total_ratio = req.monthly_charges / max(req.total_charges, 1)

    # ── Build feature vector (same order as training) ──────────────────
    features = pd.DataFrame([{
        "rfm_recency": rfm_recency,
        "rfm_frequency": rfm_frequency,
        "rfm_monetary": rfm_monetary,
        "rfm_r_score": rfm_r_score,
        "rfm_f_score": rfm_f_score,
        "rfm_m_score": rfm_m_score,
        "rfm_score": rfm_score,
        "avg_session_depth": avg_session_depth,
        "session_intensity": session_intensity,
        "engagement_ratio": engagement_ratio,
        "login_frequency_norm": login_frequency_norm,
        "is_power_user": is_power_user,
        "session_quality_score": session_quality_score,
        "is_inactive": is_inactive,
        "inactivity_severity": inactivity_severity,
        "support_burden": support_burden,
        "has_support_tickets": has_support_tickets,
        "charge_per_login": charge_per_login,
        "is_high_value_at_risk": is_high_value_at_risk,
        "tenure_months": tenure_months,
        "tenure_bucket_encoded": tenure_bucket_encoded,
        "contract_commitment": contract_commitment,
        "charge_growth_ratio": charge_growth_ratio,
        "is_new_customer": is_new_customer,
        "monthly_to_total_ratio": monthly_to_total_ratio,
    }])

    return features


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict customer churn",
    description="Submit customer data to get a churn risk prediction with decision and explainable reasons.",
)
async def predict_churn(request: ChurnRequest):
    """
    Predict churn probability for a single customer.

    Pipeline: Request → Feature Engineering → Model → Decision Engine → SHAP → Log → Response
    """
    try:
        manager = get_model_manager()
        model = manager.get_model("churn")

        # ── Step 1: Build features ─────────────────────────────────────
        features = _build_churn_features(request)

        # ── Step 2: ML prediction ──────────────────────────────────────
        probability = float(model.predict_proba(features)[0, 1])
        prediction = int(probability >= 0.5)

        # ── Step 3: Business decision ──────────────────────────────────
        decision = decide_churn_action(
            score=probability,
            customer_value=request.customer_value,
        )

        decision_detail = DecisionDetail(
            action=decision.action,
            description=decision.metadata.get("description", ""),
            priority=decision.priority,
            rule=decision.rule,
        )

        # ── Step 4: SHAP explanation (top 3) ───────────────────────────
        reasons = []
        try:
            from src.models.explain import explain_prediction
            explanation = explain_prediction(model, features, top_n=3)

            # Merge top positive and negative, sorted by |impact|
            all_reasons = (
                explanation.get("top_positive", [])[:3]
                + explanation.get("top_negative", [])[:3]
            )
            all_reasons.sort(key=lambda c: abs(c["shap_value"]), reverse=True)
            reasons = [
                ReasonDetail(feature=c["feature"], impact=round(c["shap_value"], 4))
                for c in all_reasons[:3]
            ]
        except Exception as e:
            logger.warning(f"  SHAP explanation skipped: {e}")

        # ── Step 5: Log prediction ─────────────────────────────────────
        logged = False
        try:
            pred_logger = get_prediction_logger()
            logged = pred_logger.log(
                model_type="churn",
                entity_id=request.customer_id,
                probability=probability,
                prediction=prediction,
                risk_level=decision.risk_level,
                action=decision.action,
                rule=decision.rule,
                reasons=[r.model_dump() for r in reasons],
                request_data=request.model_dump(),
            )
        except Exception as e:
            logger.warning(f"  Prediction logging failed: {e}")

        return PredictionResponse(
            prediction=prediction,
            probability=round(probability, 6),
            risk_level=decision.risk_level,
            action=decision.action,
            decision=decision_detail,
            reasons=reasons,
            logged=logged,
        )

    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"  Churn prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

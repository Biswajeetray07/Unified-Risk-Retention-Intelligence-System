# ============================================================================
# URRIS v3.5 — Fraud Detection Router
# ============================================================================
# POST /fraud/predict
#   Input:  FraudRequest (transaction data)
#   Output: PredictionResponse (ML + decision + SHAP reasons)
#
# Pipeline: Request → Features → Model → Decision Engine → SHAP → Log → Response
# ============================================================================

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from loguru import logger

from src.api.schemas import (
    FraudRequest, PredictionResponse, DecisionDetail, ReasonDetail,
)
from src.api.dependencies import get_model_manager
from src.api.prediction_logger import get_prediction_logger
from src.decisioning.policy_engine import decide_fraud_action

router = APIRouter(prefix="/fraud", tags=["Fraud Detection"])


def _build_fraud_features(req: FraudRequest) -> pd.DataFrame:
    """
    Convert a FraudRequest into the feature vector the model expects.

    MUST produce the exact same 30 columns as fraud_features.py training pipeline.
    For real-time single-transaction inference, velocity/history features use
    sensible defaults since we lack the full transaction history.
    """
    amount = req.amount
    customer_avg = req.customer_avg_amount

    # ── Velocity features (defaults for single-txn inference) ──────────
    txn_count_1h = 1
    txn_count_24h = 5
    txn_sum_1h = amount
    txn_sum_24h = amount * 5
    txn_rate_1h = 1.0

    # ── Amount features ────────────────────────────────────────────────
    amount_log = np.log1p(amount)
    customer_mean_amount = customer_avg
    customer_std_amount = customer_avg * 0.5
    customer_median_amount = customer_avg
    amount_zscore = (amount - customer_avg) / max(customer_std_amount, 1)
    amount_to_mean_ratio = amount / max(customer_avg, 1)
    amount_to_median_ratio = amount / max(customer_avg, 1)
    is_high_amount = 1 if amount > customer_avg * 3 else 0

    # ── Temporal features ──────────────────────────────────────────────
    txn_hour = req.hour_of_day
    txn_day_of_week = 5 if req.is_weekend else 2  # Sat or Tue default
    is_weekend = 1 if req.is_weekend else 0
    is_late_night = 1 if req.hour_of_day < 6 or req.hour_of_day >= 23 else 0
    time_since_last_txn = 3600.0  # 1 hour default
    is_rapid_succession = 0

    # ── Device features ────────────────────────────────────────────────
    is_new_device = 1 if req.is_new_device else 0
    device_txn_count = 1 if req.is_new_device else 10
    customer_device_count = 2 if req.is_new_device else 1
    device_frequency_ratio = 0.1 if req.is_new_device else 0.9
    is_rare_device = 1 if req.is_new_device else 0

    # ── Location/Geo features ─────────────────────────────────────────
    is_geo_mismatch = 1 if req.is_foreign else 0
    customer_location_count = 2 if req.is_foreign else 1
    location_frequency_ratio = 0.1 if req.is_foreign else 0.9
    is_rare_location = 1 if req.is_foreign else 0
    merchant_diversity = 3
    location_change_count = 1 if req.is_foreign else 0

    # ── Build feature vector (EXACT order as training pipeline) ────────
    features = pd.DataFrame([{
        "txn_count_1h": txn_count_1h,
        "txn_count_24h": txn_count_24h,
        "txn_sum_1h": txn_sum_1h,
        "txn_sum_24h": txn_sum_24h,
        "txn_rate_1h": txn_rate_1h,
        "amount_log": amount_log,
        "customer_mean_amount": customer_mean_amount,
        "customer_std_amount": customer_std_amount,
        "customer_median_amount": customer_median_amount,
        "amount_zscore": amount_zscore,
        "amount_to_mean_ratio": amount_to_mean_ratio,
        "amount_to_median_ratio": amount_to_median_ratio,
        "is_high_amount": is_high_amount,
        "txn_hour": txn_hour,
        "txn_day_of_week": txn_day_of_week,
        "is_weekend": is_weekend,
        "is_late_night": is_late_night,
        "time_since_last_txn": time_since_last_txn,
        "is_rapid_succession": is_rapid_succession,
        "is_new_device": is_new_device,
        "device_txn_count": device_txn_count,
        "customer_device_count": customer_device_count,
        "device_frequency_ratio": device_frequency_ratio,
        "is_rare_device": is_rare_device,
        "is_geo_mismatch": is_geo_mismatch,
        "customer_location_count": customer_location_count,
        "location_frequency_ratio": location_frequency_ratio,
        "is_rare_location": is_rare_location,
        "merchant_diversity": merchant_diversity,
        "location_change_count": location_change_count,
    }])

    return features


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict transaction fraud",
    description="Submit transaction data to get a fraud risk prediction with decision and explainable reasons.",
)
async def predict_fraud(request: FraudRequest):
    """
    Predict fraud probability for a single transaction.

    Pipeline: Request → Feature Engineering → Model → Decision Engine → SHAP → Log → Response
    """
    try:
        manager = get_model_manager()
        model = manager.get_model("fraud")

        # ── Step 1: Build features ─────────────────────────────────────
        features = _build_fraud_features(request)

        # ── Step 2: ML prediction ──────────────────────────────────────
        probability = float(model.predict_proba(features)[0, 1])
        prediction = int(probability >= 0.5)

        # ── Step 3: Business decision ──────────────────────────────────
        decision = decide_fraud_action(
            score=probability,
            amount=request.amount,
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
                model_type="fraud",
                entity_id=request.transaction_id,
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
        logger.error(f"  Fraud prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

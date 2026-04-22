# ============================================================================
# src/api/ — FastAPI Application Layer
# ============================================================================
# Responsibilities:
#   - Prediction endpoints (/churn/predict, /fraud/predict)
#   - Health check & readiness probes
#   - Model loading (singleton pattern)
#   - SHAP-powered explanations in responses
# ============================================================================

from src.api.main import app

__all__ = ["app"]

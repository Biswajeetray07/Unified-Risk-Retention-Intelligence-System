# ============================================================================
# URRIS v3.5 — Health Check Router
# ============================================================================

from fastapi import APIRouter
from src.api.schemas import HealthResponse
from src.api.dependencies import get_model_manager

router = APIRouter(prefix="/health", tags=["Health"])


@router.get(
    "",
    response_model=HealthResponse,
    summary="System health check",
    description="Returns API status, version, and which models are loaded.",
)
async def health_check():
    """Check if the API and models are ready."""
    manager = get_model_manager()
    return HealthResponse(
        status="healthy" if manager.ready else "degraded",
        service="URRIS API",
        version="3.5.0",
        models_loaded={
            "churn": manager.is_loaded("churn"),
            "fraud": manager.is_loaded("fraud"),
        },
    )

# ============================================================================
# URRIS v3.5 — FastAPI Application Entry Point
# ============================================================================
# Production-ready API for churn prediction and fraud detection.
#
# Startup:
#   1. Load trained models from disk (joblib)
#   2. Warm up models with dummy input (avoid cold-start latency)
#   3. Register routers (/churn, /fraud, /health)
#
# Run:
#   uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
# ============================================================================

import sys
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

# ── Force UTF-8 on Windows ────────────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# LIFESPAN (startup + shutdown)
# ═══════════════════════════════════════════════════════════════════════════


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.

    On startup:
        - Load trained models from disk
        - Warm up models with dummy predictions
    On shutdown:
        - Cleanup resources
    """
    # ── STARTUP ────────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("  URRIS v3.5 — Starting API server")
    logger.info("=" * 55)

    start = time.time()

    from src.api.dependencies import get_model_manager
    manager = get_model_manager()

    elapsed = time.time() - start
    if manager.ready:
        logger.info(f"  Models loaded in {elapsed:.2f}s")
        logger.info(f"  Available: {list(manager.models.keys())}")
    else:
        logger.warning("  No models loaded — prediction endpoints will return 503")
        logger.warning("  Run: python -m src.models.run_training --skip-tuning")

    logger.info("=" * 55)

    yield  # ← App is running, serving requests

    # ── SHUTDOWN ───────────────────────────────────────────────────────
    logger.info("  URRIS API shutting down...")


# ═══════════════════════════════════════════════════════════════════════════
# APP CREATION
# ═══════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="URRIS API",
    description=(
        "**Unified Risk & Retention Intelligence System**\n\n"
        "Production-grade ML API for:\n"
        "- **Churn Prediction** — Identify at-risk customers with actionable retention recommendations\n"
        "- **Fraud Detection** — Real-time transaction scoring with SHAP-powered explanations\n\n"
        "All predictions include:\n"
        "- Probability score (0-1)\n"
        "- Risk level (HIGH / MEDIUM / LOW)\n"
        "- Recommended action\n"
        "- SHAP feature explanations (why?)"
    ),
    version="3.5.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ── CORS ───────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════════════
# ROUTER REGISTRATION
# ═══════════════════════════════════════════════════════════════════════════

from src.api.routers.health import router as health_router
from src.api.routers.churn import router as churn_router
from src.api.routers.fraud import router as fraud_router

app.include_router(health_router)
app.include_router(churn_router)
app.include_router(fraud_router)


# ── Root ───────────────────────────────────────────────────────────────────

@app.get("/", tags=["System"])
async def root():
    """API root — welcome message with navigation links."""
    return {
        "service": "URRIS — Unified Risk & Retention Intelligence System",
        "version": "3.5.0",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "churn_predict": "/churn/predict",
            "fraud_predict": "/fraud/predict",
        },
    }


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )

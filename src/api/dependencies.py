# ============================================================================
# URRIS v3.5 — FastAPI Dependencies
# ============================================================================
# Singleton model loader + DB session factory.
#
# The ModelManager loads trained models from disk once at startup and
# serves them for every request — no per-request disk I/O.
#
# Usage:
#   manager = get_model_manager()
#   model = manager.get_model("churn")
# ============================================================================

import sys
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from loguru import logger

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "data" / "models"


class ModelManager:
    """
    Singleton manager for trained ML models.

    Loads models from disk once and keeps them in memory.
    Thread-safe for uvicorn workers (each worker gets its own instance).

    Attributes:
        models: Dict mapping model name to fitted classifier.
        ready: Whether all models are loaded and warmed up.
    """

    def __init__(self):
        self.models: dict = {}
        self.ready: bool = False

    def load_models(self, model_dir: Optional[str] = None) -> None:
        """
        Load all available models from disk.

        Searches for best_churn.joblib and best_fraud.joblib.
        Falls back to churn_lgbm.joblib and fraud_xgb.joblib.
        """
        directory = Path(model_dir) if model_dir else MODEL_DIR

        if not directory.exists():
            logger.warning(f"  Model directory not found: {directory}")
            logger.warning("  Run training first: python -m src.models.run_training")
            return

        # Churn model
        for name in ["best_churn", "churn_lgbm_tuned", "churn_lgbm"]:
            path = directory / f"{name}.joblib"
            if path.exists():
                self.models["churn"] = joblib.load(path)
                logger.info(f"  Loaded churn model: {path.name}")
                break

        # Fraud model
        for name in ["best_fraud", "fraud_xgb_tuned", "fraud_xgb"]:
            path = directory / f"{name}.joblib"
            if path.exists():
                self.models["fraud"] = joblib.load(path)
                logger.info(f"  Loaded fraud model: {path.name}")
                break

        if not self.models:
            logger.warning("  No models found. Predictions will fail.")
        else:
            logger.info(f"  Models loaded: {list(self.models.keys())}")

    def warmup(self) -> None:
        """
        Warm up models with dummy input to trigger JIT compilation.

        The first predict call on LightGBM/XGBoost is slower due to
        internal initialization. Warming up at startup ensures the
        first real request gets fast inference.
        """
        if "churn" in self.models:
            n_features = self.models["churn"].n_features_in_
            dummy = np.zeros((1, n_features))
            self.models["churn"].predict_proba(dummy)
            logger.info(f"  Warmed up churn model ({n_features} features)")

        if "fraud" in self.models:
            n_features = self.models["fraud"].n_features_in_
            dummy = np.zeros((1, n_features))
            self.models["fraud"].predict_proba(dummy)
            logger.info(f"  Warmed up fraud model ({n_features} features)")

        self.ready = True
        logger.info("  Model manager ready.")

    def get_model(self, name: str):
        """
        Get a loaded model by name.

        Args:
            name: "churn" or "fraud".

        Returns:
            Fitted classifier.

        Raises:
            RuntimeError: If model is not loaded.
        """
        if name not in self.models:
            raise RuntimeError(
                f"Model '{name}' not loaded. "
                f"Available: {list(self.models.keys())}. "
                f"Run: python -m src.models.run_training"
            )
        return self.models[name]

    def is_loaded(self, name: str) -> bool:
        """Check if a model is loaded."""
        return name in self.models


# ── Singleton instance ─────────────────────────────────────────────────────
_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    """
    Get the singleton ModelManager instance.

    Creates and loads models on first call.
    Subsequent calls return the same instance.
    """
    global _manager
    if _manager is None:
        _manager = ModelManager()
        _manager.load_models()
        _manager.warmup()
    return _manager

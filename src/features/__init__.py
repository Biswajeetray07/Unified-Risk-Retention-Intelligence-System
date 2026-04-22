# ============================================================================
# src/features/ — Feature Engineering Layer
# ============================================================================
# Responsibilities:
#   - RFM features, engagement scores, behavioral signals (churn)
#   - Velocity, amount deviation, device/geo anomaly features (fraud)
#   - Unified sklearn Pipeline for train/serve consistency
#   - Pipeline persistence via joblib
#
# Public API:
#   churn_features.py → build_churn_features(), compute_rfm(), ...
#   fraud_features.py → build_fraud_features(), compute_velocity_features(), ...
#   pipeline.py       → build_pipeline(), save_pipeline(), load_pipeline(),
#                        extract_features_and_target()
# ============================================================================

from src.features.churn_features import (
    build_churn_features,
    compute_rfm,
    compute_engagement_features,
    compute_behavioral_features,
    compute_account_features,
    describe_features,
)

from src.features.fraud_features import (
    build_fraud_features,
    compute_velocity_features,
    compute_amount_features,
    compute_temporal_features,
    compute_device_features,
    compute_geo_features,
)

from src.features.pipeline import (
    build_pipeline,
    save_pipeline,
    load_pipeline,
    extract_features_and_target,
)

from src.features.validation import (
    validate_features,
    feature_importance,
    validate_and_rank,
)

__all__ = [
    # Churn features
    "build_churn_features",
    "compute_rfm",
    "compute_engagement_features",
    "compute_behavioral_features",
    "compute_account_features",
    "describe_features",
    # Fraud features
    "build_fraud_features",
    "compute_velocity_features",
    "compute_amount_features",
    "compute_temporal_features",
    "compute_device_features",
    "compute_geo_features",
    # Pipeline
    "build_pipeline",
    "save_pipeline",
    "load_pipeline",
    "extract_features_and_target",
    # Validation
    "validate_features",
    "feature_importance",
    "validate_and_rank",
]

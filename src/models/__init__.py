# ============================================================================
# src/models/ — Model Training & Evaluation Layer
# ============================================================================
# Responsibilities:
#   - Baseline models (Logistic Regression, Decision Tree)
#   - Advanced models (LightGBM for churn, XGBoost for fraud)
#   - Hyperparameter tuning via Optuna
#   - Full evaluation (ML metrics + business metrics + threshold optimization)
#   - MLflow experiment tracking & artifact logging
#   - SHAP explanations (global + local)
#   - Model persistence (joblib save/load)
# ============================================================================

from src.models.baseline import (
    evaluate_model,
    print_metrics,
    train_churn_baseline,
    train_fraud_baseline,
    compare_models as compare_baselines,
)

from src.models.train import (
    train_churn_model,
    train_fraud_model,
    save_model,
    load_model,
    train_all,
)

from src.models.tuning import (
    tune_churn_model,
    tune_fraud_model,
    train_tuned_model,
)

from src.models.evaluate import (
    full_evaluate,
    print_evaluation,
    compare_models,
    print_comparison,
    select_best_model,
)

from src.models.mlflow_utils import (
    setup_mlflow,
    log_experiment,
    log_confusion_matrix,
    log_feature_importance,
    log_business_metrics,
    list_runs,
)

from src.models.explain import (
    get_global_importance,
    explain_prediction,
    explain_batch,
    format_explanation_for_api,
)

__all__ = [
    # Baseline
    "evaluate_model",
    "print_metrics",
    "train_churn_baseline",
    "train_fraud_baseline",
    "compare_baselines",
    # Advanced
    "train_churn_model",
    "train_fraud_model",
    "save_model",
    "load_model",
    "train_all",
    # Tuning
    "tune_churn_model",
    "tune_fraud_model",
    "train_tuned_model",
    # Evaluation
    "full_evaluate",
    "print_evaluation",
    "compare_models",
    "print_comparison",
    "select_best_model",
    # MLflow
    "setup_mlflow",
    "log_experiment",
    "log_confusion_matrix",
    "log_feature_importance",
    "log_business_metrics",
    "list_runs",
    # SHAP
    "get_global_importance",
    "explain_prediction",
    "explain_batch",
    "format_explanation_for_api",
]

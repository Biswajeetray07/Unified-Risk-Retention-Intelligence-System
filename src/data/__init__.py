# ============================================================================
# src/data/ — Data Layer
# ============================================================================
# Responsibilities:
#   - Loading raw Kaggle datasets (churn + fraud)
#   - Data cleaning & preprocessing pipelines
#   - Synthetic data generation with controlled distributions
#   - sklearn pipeline-based preprocessing (train/serve consistent)
#   - Pipeline persistence (joblib save/load)
#
# Public API:
#   loader.py        → load_churn_data(), load_fraud_data(),
#                      load_kaggle_churn(), load_kaggle_fraud()
#   cleaning.py      → clean_churn_data(), clean_fraud_data()
#   generator.py     → generate_all(), save_to_csv(), save_to_postgres()
#   preprocessing.py → preprocess_churn(), preprocess_fraud(), preprocess_all()
#                      save_pipeline(), load_pipeline()
# ============================================================================

from src.data.loader import (
    load_churn_data,
    load_fraud_data,
    load_kaggle_churn,
    load_kaggle_fraud,
)
from src.data.cleaning import clean_churn_data, clean_fraud_data
from src.data.generator import generate_all, save_to_csv
from src.data.preprocessing import (
    preprocess_churn,
    preprocess_fraud,
    preprocess_all,
    save_pipeline,
    load_pipeline,
)

__all__ = [
    # Loader
    "load_churn_data",
    "load_fraud_data",
    "load_kaggle_churn",
    "load_kaggle_fraud",
    # Cleaning
    "clean_churn_data",
    "clean_fraud_data",
    # Generator
    "generate_all",
    "save_to_csv",
    # Preprocessing
    "preprocess_churn",
    "preprocess_fraud",
    "preprocess_all",
    "save_pipeline",
    "load_pipeline",
]

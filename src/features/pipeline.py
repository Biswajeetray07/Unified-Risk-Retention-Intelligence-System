# ============================================================================
# URRIS v3.5 — Unified sklearn Pipeline
# ============================================================================
# Combines feature engineering + preprocessing into a single sklearn Pipeline
# object that works identically for training and inference (FastAPI).
#
# Architecture:
#   Raw DataFrame
#     → Step 1: FeatureEngineerTransformer (custom sklearn wrapper)
#     → Step 2: ColumnTransformer (impute + scale numeric features)
#     → Output: numpy array ready for model.fit() / model.predict()
#
# Key Design:
#   - Custom sklearn Transformers wrap our pandas feature builders
#   - Same pipeline object used for train (fit_transform) and serve (transform)
#   - Serializable via joblib for deployment in FastAPI
#   - Feature names preserved through the pipeline
#   - build_pipeline("churn") or build_pipeline("fraud") — single entry point
# ============================================================================

from pathlib import Path
from typing import Optional, Literal

import joblib
import numpy as np
import pandas as pd
from loguru import logger

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler

from src.features.churn_features import build_churn_features
from src.features.fraud_features import build_fraud_features


# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = PROJECT_ROOT / "data" / "pipelines"


# ═══════════════════════════════════════════════════════════════════════════
# 1. CUSTOM SKLEARN TRANSFORMERS
# ═══════════════════════════════════════════════════════════════════════════
# These wrap our pandas-based feature engineering functions so they
# integrate natively into sklearn Pipeline / ColumnTransformer.
# ═══════════════════════════════════════════════════════════════════════════


class ChurnFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    sklearn-compatible transformer that wraps build_churn_features().

    Accepts a merged customer+behavior DataFrame (or two separate ones
    via the customer_cols / behavior_cols split convention).

    The fit step is stateless (feature engineering doesn't learn parameters).
    The transform step runs all 4 feature groups and returns a clean DataFrame.

    Attributes:
        feature_names_: List of feature column names (set after first transform).
        target_col: Name of the target column to preserve.
        id_col: Name of the ID column to preserve.
    """

    def __init__(self, target_col: str = "churn", id_col: str = "customer_id"):
        self.target_col = target_col
        self.id_col = id_col
        self.feature_names_: list[str] = []

        # Column groups for splitting a merged DataFrame
        self._customer_cols = [
            "customer_id", "signup_date", "tenure_days", "contract_type",
            "monthly_charges", "total_charges", "churn", "churn_risk_score",
        ]
        self._behavior_cols = [
            "customer_id", "login_count_30d", "session_duration_mins",
            "last_login_days", "support_tickets_90d", "pages_viewed_30d",
        ]

    def fit(self, X: pd.DataFrame, y=None):
        """Stateless fit — feature engineering has no learned parameters."""
        return self

    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """
        Run churn feature engineering on input DataFrame.

        Args:
            X: Merged customer+behavior DataFrame.

        Returns:
            Engineered feature DataFrame with IDs, features, and target.
        """
        # Split merged DataFrame into customer and behavior parts
        cust_cols = [c for c in self._customer_cols if c in X.columns]
        behav_cols = [c for c in self._behavior_cols if c in X.columns]

        df_customers = X[cust_cols].copy()
        df_behavior = X[behav_cols].copy()

        # Run feature engineering
        features = build_churn_features(df_customers, df_behavior)
        self.feature_names_ = [
            c for c in features.columns
            if c not in (self.id_col, self.target_col)
        ]
        return features

    def get_feature_names_out(self, input_features=None):
        """Return feature names for downstream pipeline steps."""
        return self.feature_names_


class FraudFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    sklearn-compatible transformer that wraps build_fraud_features().

    Accepts a transaction DataFrame and produces the complete fraud
    feature matrix with velocity, amount, temporal, device, and geo features.

    The fit step is stateless (feature engineering doesn't learn parameters).

    Attributes:
        feature_names_: List of feature column names (set after first transform).
        target_col: Name of the target column to preserve.
        id_cols: Names of ID columns to preserve.
    """

    def __init__(self, target_col: str = "is_fraud",
                 id_cols: Optional[list[str]] = None):
        self.target_col = target_col
        self.id_cols = id_cols or ["transaction_id", "customer_id"]
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        """Stateless fit — feature engineering has no learned parameters."""
        return self

    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """
        Run fraud feature engineering on input DataFrame.

        Args:
            X: Transaction DataFrame.

        Returns:
            Engineered feature DataFrame with IDs, features, and target.
        """
        features = build_fraud_features(X)
        self.feature_names_ = [
            c for c in features.columns
            if c not in self.id_cols and c != self.target_col
        ]
        return features

    def get_feature_names_out(self, input_features=None):
        """Return feature names for downstream pipeline steps."""
        return self.feature_names_


# ═══════════════════════════════════════════════════════════════════════════
# 2. SCALER STEP (wraps ColumnTransformer for final scaling)
# ═══════════════════════════════════════════════════════════════════════════


class DataFrameScaler(BaseEstimator, TransformerMixin):
    """
    sklearn-compatible scaler that operates on DataFrames.

    Accepts a DataFrame from the feature transformer, separates IDs/target
    from features, fits a scaler on the numeric features, and returns
    a clean DataFrame with scaled features + preserved IDs/target.

    This solves the sklearn problem of losing column names when passing
    through ColumnTransformer — critical for interpretability and debugging.

    Args:
        feature_type: "churn" or "fraud" — determines ID/target columns.
        scaler_class: sklearn scaler class to use.
    """

    def __init__(self, feature_type: str = "churn", scaler_class=StandardScaler):
        self.feature_type = feature_type
        self.scaler_class = scaler_class
        self.scaler_ = None
        self.feature_cols_: list[str] = []
        self.id_cols_: list[str] = []
        self.target_col_: str = ""

    def _get_meta_cols(self) -> tuple[list[str], str]:
        """Return ID columns and target column for the given feature type."""
        if self.feature_type == "churn":
            return ["customer_id"], "churn"
        elif self.feature_type == "fraud":
            return ["transaction_id", "customer_id"], "is_fraud"
        else:
            raise ValueError(f"Unknown feature_type: {self.feature_type}")

    def fit(self, X: pd.DataFrame, y=None):
        """
        Fit the scaler on numeric feature columns only.

        ID columns and the target column are excluded from scaling.
        """
        self.id_cols_, self.target_col_ = self._get_meta_cols()

        # Identify feature columns (everything except IDs and target)
        self.feature_cols_ = [
            c for c in X.columns
            if c not in self.id_cols_ and c != self.target_col_
        ]

        # Fit scaler on feature columns
        self.scaler_ = self.scaler_class()
        self.scaler_.fit(X[self.feature_cols_].values.astype(float))

        logger.info(
            f"   📏 Scaler fitted on {len(self.feature_cols_)} features "
            f"({self.scaler_class.__name__})"
        )
        return self

    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """
        Scale feature columns and return a clean DataFrame.

        IDs and target are preserved without scaling.
        """
        out = pd.DataFrame(index=X.index)

        # Preserve IDs
        for col in self.id_cols_:
            if col in X.columns:
                out[col] = X[col].values

        # Scale features
        scaled = self.scaler_.transform(X[self.feature_cols_].values.astype(float))
        scaled_df = pd.DataFrame(scaled, columns=self.feature_cols_, index=X.index)

        out = pd.concat([out, scaled_df], axis=1)

        # Preserve target
        if self.target_col_ in X.columns:
            out[self.target_col_] = X[self.target_col_].values

        return out

    def get_feature_names_out(self, input_features=None):
        """Return scaled feature names."""
        return self.feature_cols_


# ═══════════════════════════════════════════════════════════════════════════
# 3. PIPELINE BUILDER
# ═══════════════════════════════════════════════════════════════════════════


def build_pipeline(
    feature_type: Literal["churn", "fraud"],
    scaler: str = "standard",
) -> Pipeline:
    """
    Build a unified sklearn Pipeline for churn or fraud prediction.

    The pipeline has two steps:
        1. feature_engineer: Transforms raw data into engineered features
        2. scaler: Standardizes all numeric features

    The SAME pipeline object is used for:
        - Training:  pipeline.fit_transform(train_df)
        - Inference:  pipeline.transform(new_df)  (e.g., in FastAPI)

    Args:
        feature_type: "churn" or "fraud".
        scaler: Scaler type — "standard" (StandardScaler) or
                "robust" (RobustScaler, better for outlier-heavy fraud data).

    Returns:
        Unfitted sklearn Pipeline.

    Raises:
        ValueError: If feature_type is not "churn" or "fraud".

    Example:
        >>> pipe = build_pipeline("churn")
        >>> processed = pipe.fit_transform(train_df)
        >>> # Later in FastAPI:
        >>> prediction_input = pipe.transform(new_customer_df)
    """
    logger.info("=" * 60)
    logger.info(f"🔨 Building pipeline: {feature_type}")
    logger.info("=" * 60)

    # ── Select feature transformer ─────────────────────────────────────
    if feature_type == "churn":
        feature_transformer = ChurnFeatureTransformer()
    elif feature_type == "fraud":
        feature_transformer = FraudFeatureTransformer()
    else:
        raise ValueError(
            f"Unknown feature_type: '{feature_type}'. "
            f"Must be 'churn' or 'fraud'."
        )

    # ── Select scaler ──────────────────────────────────────────────────
    scaler_map = {
        "standard": StandardScaler,
        "robust": RobustScaler,
    }
    scaler_class = scaler_map.get(scaler, StandardScaler)

    # ── Build pipeline ─────────────────────────────────────────────────
    pipeline = Pipeline([
        ("feature_engineer", feature_transformer),
        ("scaler", DataFrameScaler(
            feature_type=feature_type,
            scaler_class=scaler_class,
        )),
    ])

    logger.info(f"   ✅ Pipeline built: {feature_type} ({scaler} scaler)")
    logger.info(f"   Steps: {[name for name, _ in pipeline.steps]}")
    return pipeline


# ═══════════════════════════════════════════════════════════════════════════
# 4. PIPELINE PERSISTENCE
# ═══════════════════════════════════════════════════════════════════════════


def save_pipeline(pipeline: Pipeline, name: str, output_dir: Optional[str] = None) -> Path:
    """
    Save a fitted pipeline to disk using joblib.

    Args:
        pipeline: Fitted sklearn Pipeline.
        name: Pipeline name (e.g., 'churn_full', 'fraud_full').
        output_dir: Directory to save into. Defaults to data/pipelines/.

    Returns:
        Path to the saved pipeline file.
    """
    out_dir = Path(output_dir) if output_dir else PIPELINE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    filepath = out_dir / f"{name}.joblib"
    joblib.dump(pipeline, filepath)
    logger.info(f"💾 Pipeline saved: {filepath}")
    return filepath


def load_pipeline(name: str, input_dir: Optional[str] = None) -> Pipeline:
    """
    Load a fitted pipeline from disk.

    Args:
        name: Pipeline name (e.g., 'churn_full').
        input_dir: Directory to load from. Defaults to data/pipelines/.

    Returns:
        Fitted sklearn Pipeline.

    Raises:
        FileNotFoundError: If the pipeline file does not exist.
    """
    in_dir = Path(input_dir) if input_dir else PIPELINE_DIR
    filepath = in_dir / f"{name}.joblib"

    if not filepath.exists():
        raise FileNotFoundError(f"Pipeline not found: {filepath}")

    pipeline = joblib.load(filepath)
    logger.info(f"📂 Pipeline loaded: {filepath}")
    return pipeline


# ═══════════════════════════════════════════════════════════════════════════
# 5. CONVENIENCE HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def extract_features_and_target(
    processed_df: pd.DataFrame,
    feature_type: Literal["churn", "fraud"],
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Split a processed DataFrame into X (features) and y (target).

    Removes ID columns and target, returning only model-ready features.
    This is the final step before model.fit(X, y).

    Args:
        processed_df: Output from pipeline.fit_transform() or pipeline.transform().
        feature_type: "churn" or "fraud".

    Returns:
        Tuple of (X_features, y_target).

    Example:
        >>> pipe = build_pipeline("churn")
        >>> processed = pipe.fit_transform(train_df)
        >>> X, y = extract_features_and_target(processed, "churn")
        >>> model.fit(X, y)
    """
    if feature_type == "churn":
        id_cols = ["customer_id"]
        target_col = "churn"
    elif feature_type == "fraud":
        id_cols = ["transaction_id", "customer_id"]
        target_col = "is_fraud"
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")

    drop_cols = [c for c in id_cols + [target_col] if c in processed_df.columns]
    X = processed_df.drop(columns=drop_cols)
    y = processed_df[target_col] if target_col in processed_df.columns else None

    logger.info(f"   📐 X: {X.shape}, y: {y.shape if y is not None else 'None'}")
    return X, y


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Demo the unified pipeline:
        python -m src.features.pipeline
    """
    from src.data.generator import generate_all

    print("=" * 60)
    print("URRIS v3.5 — Unified Pipeline Demo")
    print("=" * 60)

    # Generate synthetic data
    datasets = generate_all(n_customers=500, n_transactions=5_000)

    # ── CHURN PIPELINE ─────────────────────────────────────────────────
    print("\n" + "─" * 40)
    print("📋 CHURN PIPELINE")
    print("─" * 40)

    churn_pipe = build_pipeline("churn")
    churn_processed = churn_pipe.fit_transform(datasets["customers"])

    print(f"✅ Output: {churn_processed.shape}")
    print(f"Columns: {list(churn_processed.columns)}")
    print(f"Sample:\n{churn_processed.head(3).to_string()}\n")

    # Extract X, y
    X_churn, y_churn = extract_features_and_target(churn_processed, "churn")
    print(f"X: {X_churn.shape}, y: {y_churn.shape}")

    # Test inference mode
    new_data = datasets["customers"].head(10)
    inference_result = churn_pipe.transform(new_data)
    print(f"Inference: {inference_result.shape}")
    assert list(churn_processed.columns) == list(inference_result.columns), "Column mismatch!"
    print("✅ Train/inference column consistency verified\n")

    # ── FRAUD PIPELINE ─────────────────────────────────────────────────
    print("─" * 40)
    print("📋 FRAUD PIPELINE")
    print("─" * 40)

    fraud_pipe = build_pipeline("fraud", scaler="robust")
    fraud_processed = fraud_pipe.fit_transform(datasets["transactions"])

    print(f"✅ Output: {fraud_processed.shape}")
    print(f"Columns: {list(fraud_processed.columns)}")

    X_fraud, y_fraud = extract_features_and_target(fraud_processed, "fraud")
    print(f"X: {X_fraud.shape}, y: {y_fraud.shape}")

    # ── SAVE PIPELINES ─────────────────────────────────────────────────
    save_pipeline(churn_pipe, "churn_full")
    save_pipeline(fraud_pipe, "fraud_full")

    # ── RELOAD & VERIFY ────────────────────────────────────────────────
    loaded = load_pipeline("churn_full")
    reload_result = loaded.transform(new_data)
    pd.testing.assert_frame_equal(inference_result, reload_result)
    print("\n✅ Save → Load → Transform consistency verified")

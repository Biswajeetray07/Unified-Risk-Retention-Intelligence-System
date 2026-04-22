# ============================================================================
# URRIS v3.5 — Production Preprocessing Layer
# ============================================================================
# sklearn-based preprocessing pipelines for churn and fraud models.
#
# Architecture:
#   - Uses ColumnTransformer + Pipeline for train/serve consistency
#   - Returns BOTH (processed_df, fitted_pipeline) — no leakage
#   - fit_transform() for training, transform() for inference
#   - Pipelines are serializable via joblib for deployment
#
# Key Design Decisions:
#   - Column names auto-detected from DataFrame dtypes
#   - ID/target/leakage columns excluded before fitting
#   - Log-transform applied to skewed fraud amounts
#   - Custom FunctionTransformer for domain-specific logic
#   - All transformers configured with remainder="passthrough"
# ============================================================================

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from loguru import logger

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    RobustScaler,
)


# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PIPELINE_DIR = PROJECT_ROOT / "data" / "pipelines"


# ═══════════════════════════════════════════════════════════════════════════
# COLUMN DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════
# Explicit column rosters prevent silent schema drift and make
# train/serve alignment auditable. These are the columns produced
# by our generator and expected from Kaggle datasets post-normalization.
# ═══════════════════════════════════════════════════════════════════════════

# ── Churn dataset columns ──────────────────────────────────────────────────
CHURN_ID_COLS = ["customer_id"]
CHURN_TARGET = "churn"
CHURN_DROP_COLS = ["signup_date", "churn_risk_score"]  # leakage / non-feature

CHURN_NUMERIC_COLS = [
    "tenure_days",
    "monthly_charges",
    "total_charges",
    "login_count_30d",
    "session_duration_mins",
    "last_login_days",
    "support_tickets_90d",
    "pages_viewed_30d",
]

CHURN_CATEGORICAL_COLS = [
    "contract_type",
]

# ── Fraud dataset columns ─────────────────────────────────────────────────
FRAUD_ID_COLS = ["transaction_id", "customer_id"]
FRAUD_TARGET = "is_fraud"
FRAUD_DROP_COLS = ["timestamp", "fraud_risk_score"]  # leakage / non-feature

FRAUD_NUMERIC_COLS = [
    "amount",
    "is_new_device",
    "is_geo_mismatch",
]

FRAUD_LOG_COLS = ["amount"]  # apply log1p before scaling

FRAUD_CATEGORICAL_COLS = [
    "merchant",
    "device_id",
    "location",
]


# ═══════════════════════════════════════════════════════════════════════════
# CUSTOM TRANSFORMERS
# ═══════════════════════════════════════════════════════════════════════════


class LogTransformer(BaseEstimator, TransformerMixin):
    """
    Apply log1p transform to specified columns to handle right-skewed data.

    Works with both numpy arrays and pandas DataFrames.
    Stores column indices at fit time for consistent inference.
    """

    def __init__(self, columns: Optional[list[str]] = None):
        self.columns = columns

    def fit(self, X, y=None):
        """No fitting needed — stateless transform."""
        return self

    def transform(self, X, y=None):
        """Apply log1p to all columns (receives pre-selected subset)."""
        X = X.copy()
        if isinstance(X, pd.DataFrame):
            X = X.values
        return np.log1p(np.abs(X.astype(float)))

    def get_feature_names_out(self, input_features=None):
        """Return feature names for downstream pipeline steps."""
        if input_features is not None:
            return [f"{name}_log" for name in input_features]
        return input_features


class OutlierCapper(BaseEstimator, TransformerMixin):
    """
    Cap outliers at fit-time quantile boundaries.

    Learns the lower and upper bounds from training data, then applies
    them consistently during inference — preventing data leakage.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper
        self.lower_bounds_ = None
        self.upper_bounds_ = None

    def fit(self, X, y=None):
        """Learn quantile bounds from training data."""
        X_arr = np.array(X, dtype=float)
        self.lower_bounds_ = np.quantile(X_arr, self.lower, axis=0)
        self.upper_bounds_ = np.quantile(X_arr, self.upper, axis=0)
        return self

    def transform(self, X, y=None):
        """Clip values to learned bounds."""
        X_arr = np.array(X, dtype=float).copy()
        X_arr = np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)
        return X_arr

    def get_feature_names_out(self, input_features=None):
        return input_features


# ═══════════════════════════════════════════════════════════════════════════
# COLUMN DETECTION HELPERS
# ═══════════════════════════════════════════════════════════════════════════


def _detect_columns(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    id_cols: list[str],
    drop_cols: list[str],
    target_col: str,
) -> tuple[list[str], list[str]]:
    """
    Validate and filter column lists against actual DataFrame columns.

    Returns only columns that actually exist in the DataFrame, and logs
    any missing columns as warnings.

    Args:
        df: Input DataFrame.
        numeric_cols: Expected numeric feature columns.
        categorical_cols: Expected categorical feature columns.
        id_cols: ID columns to exclude.
        drop_cols: Leakage/non-feature columns to exclude.
        target_col: Target column name.

    Returns:
        Tuple of (valid_numeric_cols, valid_categorical_cols).
    """
    all_available = set(df.columns)
    exclude = set(id_cols + drop_cols + [target_col])

    # Filter to only existing columns
    valid_num = [c for c in numeric_cols if c in all_available and c not in exclude]
    valid_cat = [c for c in categorical_cols if c in all_available and c not in exclude]

    # Warn about missing expected columns
    missing_num = [c for c in numeric_cols if c not in all_available]
    missing_cat = [c for c in categorical_cols if c not in all_available]

    if missing_num:
        logger.warning(f"   ⚠️  Missing numeric columns (skipped): {missing_num}")
    if missing_cat:
        logger.warning(f"   ⚠️  Missing categorical columns (skipped): {missing_cat}")

    logger.info(f"   Numeric features ({len(valid_num)}): {valid_num}")
    logger.info(f"   Categorical features ({len(valid_cat)}): {valid_cat}")

    return valid_num, valid_cat


def _separate_features_target(
    df: pd.DataFrame,
    target_col: str,
    id_cols: list[str],
    drop_cols: list[str],
) -> tuple[pd.DataFrame, Optional[pd.Series], pd.DataFrame]:
    """
    Separate a DataFrame into features, target, and metadata.

    Args:
        df: Full DataFrame.
        target_col: Target column name.
        id_cols: ID columns to preserve separately.
        drop_cols: Columns to drop entirely.

    Returns:
        Tuple of (features_df, target_series_or_None, ids_df).
    """
    # Preserve IDs
    existing_ids = [c for c in id_cols if c in df.columns]
    ids_df = df[existing_ids].copy() if existing_ids else pd.DataFrame()

    # Extract target
    target = df[target_col].copy() if target_col in df.columns else None

    # Drop non-features
    cols_to_drop = [c for c in (id_cols + drop_cols + [target_col]) if c in df.columns]
    features = df.drop(columns=cols_to_drop)

    return features, target, ids_df


# ═══════════════════════════════════════════════════════════════════════════
# 1. CHURN PREPROCESSING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════


def _build_churn_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    """
    Build the sklearn Pipeline for churn data.

    Numeric path:   Impute(median) → OutlierCap → StandardScale
    Categorical path: Impute(mode) → OneHotEncode

    Args:
        numeric_cols: Validated numeric column names.
        categorical_cols: Validated categorical column names.

    Returns:
        Unfitted sklearn Pipeline wrapping a ColumnTransformer.
    """
    # ── Numeric sub-pipeline ───────────────────────────────────────────
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("outlier_cap", OutlierCapper(lower=0.01, upper=0.99)),
        ("scaler", StandardScaler()),
    ])

    # ── Categorical sub-pipeline ───────────────────────────────────────
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first",
            sparse_output=False,
            handle_unknown="infrequent_if_exist",
            min_frequency=0.01,
        )),
    ])

    # ── Column transformer ─────────────────────────────────────────────
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
    ])


def preprocess_churn(
    df: pd.DataFrame,
    pipeline: Optional[Pipeline] = None,
    fit: bool = True,
) -> tuple[pd.DataFrame, Pipeline]:
    """
    Preprocess churn data using a sklearn ColumnTransformer pipeline.

    Training mode (fit=True):
        - Builds and fits the pipeline on the input data.
        - Returns (processed_df, fitted_pipeline).

    Inference mode (fit=False):
        - Requires a pre-fitted pipeline.
        - Applies transform only (no fitting) — prevents data leakage.

    Args:
        df: Raw churn DataFrame (from generator or loader).
        pipeline: Pre-fitted pipeline for inference. Required if fit=False.
        fit: If True, fit_transform. If False, transform only.

    Returns:
        Tuple of (processed_DataFrame, fitted_Pipeline).

    Raises:
        ValueError: If fit=False and no pipeline is provided.

    Example:
        # Training
        processed, pipe = preprocess_churn(train_df, fit=True)

        # Inference (reuses fitted pipeline)
        processed_new, _ = preprocess_churn(new_df, pipeline=pipe, fit=False)
    """
    logger.info("=" * 60)
    logger.info(f"🔧 PREPROCESSING: Churn ({'FIT + TRANSFORM' if fit else 'TRANSFORM ONLY'})")
    logger.info(f"   Input shape: {df.shape}")
    logger.info("=" * 60)

    # ── Validate mode ──────────────────────────────────────────────────
    if not fit and pipeline is None:
        raise ValueError(
            "Inference mode requires a fitted pipeline. "
            "Pass pipeline=<fitted_pipeline> or set fit=True."
        )

    # ── Separate features / target / IDs ───────────────────────────────
    features, target, ids = _separate_features_target(
        df, CHURN_TARGET, CHURN_ID_COLS, CHURN_DROP_COLS
    )

    # ── Detect valid columns ───────────────────────────────────────────
    num_cols, cat_cols = _detect_columns(
        features, CHURN_NUMERIC_COLS, CHURN_CATEGORICAL_COLS,
        CHURN_ID_COLS, CHURN_DROP_COLS, CHURN_TARGET,
    )

    # ── Build or reuse pipeline ────────────────────────────────────────
    if fit:
        pipeline = _build_churn_pipeline(num_cols, cat_cols)
        processed_array = pipeline.fit_transform(features)
        logger.info("   ✅ Pipeline fitted on training data")
    else:
        processed_array = pipeline.transform(features)
        logger.info("   ✅ Pipeline applied (inference mode)")

    # ── Reconstruct DataFrame with feature names ───────────────────────
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    # Clean up sklearn's verbose naming: "num__tenure_days" → "tenure_days"
    clean_names = [
        name.split("__", 1)[1] if "__" in name else name
        for name in feature_names
    ]

    processed_df = pd.DataFrame(processed_array, columns=clean_names, index=df.index)

    # ── Re-attach target and IDs ───────────────────────────────────────
    if target is not None:
        processed_df[CHURN_TARGET] = target.values
    if not ids.empty:
        for col in ids.columns:
            processed_df.insert(0, col, ids[col].values)

    logger.info(f"   Output shape: {processed_df.shape}")
    logger.info(f"   Features: {len(clean_names)} | Target: {CHURN_TARGET}")
    return processed_df, pipeline


# ═══════════════════════════════════════════════════════════════════════════
# 2. FRAUD PREPROCESSING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════


def _build_fraud_pipeline(
    numeric_cols: list[str],
    log_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    """
    Build the sklearn Pipeline for fraud data.

    Log-transform path:  log1p → Impute(median) → RobustScale
    Numeric path:        Impute(median) → OutlierCap → StandardScale
    Categorical path:    Impute(constant) → OneHotEncode

    Uses RobustScaler for log-transformed amount to handle remaining
    outliers after log compression.

    Args:
        numeric_cols: Validated numeric column names.
        log_cols: Columns to log-transform first (subset of numeric).
        categorical_cols: Validated categorical column names.

    Returns:
        Unfitted sklearn Pipeline wrapping a ColumnTransformer.
    """
    # ── Separate log-transformed vs regular numeric ────────────────────
    regular_numeric = [c for c in numeric_cols if c not in log_cols]
    valid_log_cols = [c for c in log_cols if c in numeric_cols]

    transformers = []

    # ── Log-transform sub-pipeline (for skewed columns like amount) ────
    if valid_log_cols:
        log_pipeline = Pipeline([
            ("log_transform", LogTransformer()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ])
        transformers.append(("log", log_pipeline, valid_log_cols))

    # ── Regular numeric sub-pipeline ───────────────────────────────────
    if regular_numeric:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("outlier_cap", OutlierCapper(lower=0.01, upper=0.99)),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", numeric_pipeline, regular_numeric))

    # ── Categorical sub-pipeline ───────────────────────────────────────
    if categorical_cols:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(
                drop="first",
                sparse_output=False,
                handle_unknown="infrequent_if_exist",
                min_frequency=0.005,  # lower threshold for fraud (rare events)
            )),
        ])
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    # ── Column transformer ─────────────────────────────────────────────
    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
    ])


def preprocess_fraud(
    df: pd.DataFrame,
    pipeline: Optional[Pipeline] = None,
    fit: bool = True,
) -> tuple[pd.DataFrame, Pipeline]:
    """
    Preprocess fraud data using a sklearn ColumnTransformer pipeline.

    Training mode (fit=True):
        - Builds and fits the pipeline on the input data.
        - Log-transforms skewed amount columns before scaling.
        - Returns (processed_df, fitted_pipeline).

    Inference mode (fit=False):
        - Requires a pre-fitted pipeline.
        - Applies transform only (no fitting) — prevents data leakage.

    Args:
        df: Raw fraud DataFrame (from generator or loader).
        pipeline: Pre-fitted pipeline for inference. Required if fit=False.
        fit: If True, fit_transform. If False, transform only.

    Returns:
        Tuple of (processed_DataFrame, fitted_Pipeline).

    Raises:
        ValueError: If fit=False and no pipeline is provided.

    Example:
        # Training
        processed, pipe = preprocess_fraud(train_df, fit=True)

        # Inference (reuses fitted pipeline)
        processed_new, _ = preprocess_fraud(new_df, pipeline=pipe, fit=False)
    """
    logger.info("=" * 60)
    logger.info(f"🔧 PREPROCESSING: Fraud ({'FIT + TRANSFORM' if fit else 'TRANSFORM ONLY'})")
    logger.info(f"   Input shape: {df.shape}")
    logger.info("=" * 60)

    # ── Validate mode ──────────────────────────────────────────────────
    if not fit and pipeline is None:
        raise ValueError(
            "Inference mode requires a fitted pipeline. "
            "Pass pipeline=<fitted_pipeline> or set fit=True."
        )

    # ── Separate features / target / IDs ───────────────────────────────
    features, target, ids = _separate_features_target(
        df, FRAUD_TARGET, FRAUD_ID_COLS, FRAUD_DROP_COLS
    )

    # ── Detect valid columns ───────────────────────────────────────────
    num_cols, cat_cols = _detect_columns(
        features, FRAUD_NUMERIC_COLS, FRAUD_CATEGORICAL_COLS,
        FRAUD_ID_COLS, FRAUD_DROP_COLS, FRAUD_TARGET,
    )

    # ── Build or reuse pipeline ────────────────────────────────────────
    valid_log = [c for c in FRAUD_LOG_COLS if c in num_cols]

    if fit:
        pipeline = _build_fraud_pipeline(num_cols, valid_log, cat_cols)
        processed_array = pipeline.fit_transform(features)
        logger.info("   ✅ Pipeline fitted on training data")
    else:
        processed_array = pipeline.transform(features)
        logger.info("   ✅ Pipeline applied (inference mode)")

    # ── Reconstruct DataFrame with feature names ───────────────────────
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [
        name.split("__", 1)[1] if "__" in name else name
        for name in feature_names
    ]

    processed_df = pd.DataFrame(processed_array, columns=clean_names, index=df.index)

    # ── Re-attach target and IDs ───────────────────────────────────────
    if target is not None:
        processed_df[FRAUD_TARGET] = target.values
    if not ids.empty:
        for col in ids.columns:
            processed_df.insert(0, col, ids[col].values)

    logger.info(f"   Output shape: {processed_df.shape}")
    logger.info(f"   Features: {len(clean_names)} | Target: {FRAUD_TARGET}")
    return processed_df, pipeline


# ═══════════════════════════════════════════════════════════════════════════
# 3. PIPELINE PERSISTENCE (save / load)
# ═══════════════════════════════════════════════════════════════════════════


def save_pipeline(pipeline: Pipeline, name: str, output_dir: Optional[str] = None) -> Path:
    """
    Save a fitted pipeline to disk using joblib.

    Args:
        pipeline: Fitted sklearn Pipeline.
        name: Pipeline name (e.g., 'churn_pipeline', 'fraud_pipeline').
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
        name: Pipeline name (e.g., 'churn_pipeline').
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
# 4. FULL PREPROCESSING ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════


def preprocess_all(
    churn_df: Optional[pd.DataFrame] = None,
    fraud_df: Optional[pd.DataFrame] = None,
    save_pipelines: bool = True,
    save_data: bool = True,
) -> dict:
    """
    Run both preprocessing pipelines and optionally save outputs.

    Args:
        churn_df: Raw churn DataFrame. If None, generates synthetic data.
        fraud_df: Raw fraud DataFrame. If None, generates synthetic data.
        save_pipelines: Whether to save fitted pipelines to disk.
        save_data: Whether to save processed DataFrames to CSV.

    Returns:
        Dict with keys: churn_df, churn_pipeline, fraud_df, fraud_pipeline.
    """
    logger.info("=" * 60)
    logger.info("🧠 URRIS v3.5 — Full Preprocessing Pipeline")
    logger.info("=" * 60)

    results = {}

    # ── Generate synthetic data if none provided ───────────────────────
    if churn_df is None or fraud_df is None:
        from src.data.generator import generate_all
        datasets = generate_all(n_customers=1_000, n_transactions=10_000)
        if churn_df is None:
            churn_df = datasets["customers"]
        if fraud_df is None:
            fraud_df = datasets["transactions"]

    # ── Churn pipeline ─────────────────────────────────────────────────
    churn_processed, churn_pipe = preprocess_churn(churn_df, fit=True)
    results["churn_df"] = churn_processed
    results["churn_pipeline"] = churn_pipe

    # ── Fraud pipeline ─────────────────────────────────────────────────
    fraud_processed, fraud_pipe = preprocess_fraud(fraud_df, fit=True)
    results["fraud_df"] = fraud_processed
    results["fraud_pipeline"] = fraud_pipe

    # ── Save ───────────────────────────────────────────────────────────
    if save_pipelines:
        save_pipeline(churn_pipe, "churn_pipeline")
        save_pipeline(fraud_pipe, "fraud_pipeline")

    if save_data:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        churn_processed.to_csv(PROCESSED_DIR / "churn_processed.csv", index=False)
        fraud_processed.to_csv(PROCESSED_DIR / "fraud_processed.csv", index=False)
        logger.info(f"💾 Processed data saved to: {PROCESSED_DIR}")

    logger.info("─" * 60)
    logger.info("📊 Preprocessing Summary:")
    logger.info(f"   Churn:  {churn_df.shape} → {churn_processed.shape}")
    logger.info(f"   Fraud:  {fraud_df.shape} → {fraud_processed.shape}")
    logger.info("─" * 60)

    return results


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run the full preprocessing pipeline with synthetic data:
        python -m src.data.preprocessing
    """
    from src.data.generator import generate_all

    print("=" * 60)
    print("URRIS v3.5 — Preprocessing Pipeline Demo")
    print("=" * 60)

    # Generate synthetic data
    datasets = generate_all(n_customers=500, n_transactions=5_000)

    # ── Churn preprocessing ────────────────────────────────────────────
    churn_processed, churn_pipe = preprocess_churn(datasets["customers"], fit=True)
    print(f"\n✅ Churn processed: {churn_processed.shape}")
    print(f"   Columns: {list(churn_processed.columns)}")
    print(f"   Sample:\n{churn_processed.head(3).to_string()}\n")

    # ── Fraud preprocessing ────────────────────────────────────────────
    fraud_processed, fraud_pipe = preprocess_fraud(datasets["transactions"], fit=True)
    print(f"\n✅ Fraud processed: {fraud_processed.shape}")
    print(f"   Columns: {list(fraud_processed.columns)}")
    print(f"   Sample:\n{fraud_processed.head(3).to_string()}\n")

    # ── Test inference mode (no leakage) ───────────────────────────────
    print("\n🔁 Testing inference mode (transform only)...")
    churn_infer, _ = preprocess_churn(
        datasets["customers"].head(10), pipeline=churn_pipe, fit=False
    )
    print(f"   Inference output: {churn_infer.shape}")

    fraud_infer, _ = preprocess_fraud(
        datasets["transactions"].head(20), pipeline=fraud_pipe, fit=False
    )
    print(f"   Inference output: {fraud_infer.shape}")

    # ── Save pipelines ─────────────────────────────────────────────────
    save_pipeline(churn_pipe, "churn_pipeline")
    save_pipeline(fraud_pipe, "fraud_pipeline")
    print("\n💾 Pipelines saved to data/pipelines/")

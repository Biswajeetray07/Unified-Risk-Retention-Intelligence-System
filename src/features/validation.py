# ============================================================================
# URRIS v3.5 — Feature Validation & Importance
# ============================================================================
# Lightweight validation layer that runs between feature engineering
# and model training. Catches data quality issues early and provides
# a quick feature importance ranking via a shallow LightGBM.
#
# Two main functions:
#   validate_features(df) → quality checks + cleaned DataFrame
#   feature_importance(X, y) → ranked importance via LightGBM
#
# Design:
#   - Fast execution (< 2 seconds on 10K rows)
#   - Clear, actionable log output
#   - Returns cleaned data — safe to chain into model training
# ============================================================================

from typing import Optional, Literal

import numpy as np
import pandas as pd
from loguru import logger


# ═══════════════════════════════════════════════════════════════════════════
# 1. FEATURE VALIDATION
# ═══════════════════════════════════════════════════════════════════════════


class ValidationReport:
    """
    Container for validation results.

    Attributes:
        passed: Whether all checks passed.
        checks: Dict of {check_name: (passed, detail_message)}.
        warnings: List of warning messages.
        dropped_columns: Columns removed during cleaning.
    """

    def __init__(self):
        self.passed: bool = True
        self.checks: dict[str, tuple[bool, str]] = {}
        self.warnings: list[str] = []
        self.dropped_columns: list[str] = []

    def add_check(self, name: str, passed: bool, detail: str):
        self.checks[name] = (passed, detail)
        if not passed:
            self.passed = False
            self.warnings.append(f"❌ {name}: {detail}")

    def summary(self) -> str:
        lines = ["─" * 50, "📋 Feature Validation Report", "─" * 50]
        for name, (ok, detail) in self.checks.items():
            icon = "✅" if ok else "❌"
            lines.append(f"   {icon} {name}: {detail}")
        if self.dropped_columns:
            lines.append(f"   🗑️  Dropped columns: {self.dropped_columns}")
        status = "PASSED ✅" if self.passed else "FAILED ❌"
        lines.append(f"\n   Overall: {status}")
        lines.append("─" * 50)
        return "\n".join(lines)


def validate_features(
    df: pd.DataFrame,
    expected_min_features: int = 10,
    id_cols: Optional[list[str]] = None,
    target_col: Optional[str] = None,
    drop_constant: bool = True,
    fix_nulls: bool = True,
    fix_inf: bool = True,
) -> tuple[pd.DataFrame, ValidationReport]:
    """
    Validate a feature DataFrame and return a cleaned version.

    Checks performed:
        1. No null values (or fills them with 0 if fix_nulls=True)
        2. No infinite values (or clips them if fix_inf=True)
        3. Minimum feature count met
        4. No constant columns (zero variance — useless for models)
        5. No duplicate columns

    Args:
        df: Feature DataFrame to validate.
        expected_min_features: Minimum number of features expected.
        id_cols: ID columns to exclude from validation.
        target_col: Target column to exclude from validation.
        drop_constant: Whether to drop zero-variance columns.
        fix_nulls: Whether to fill nulls with 0 (True) or just warn (False).
        fix_inf: Whether to clip infinite values (True) or just warn (False).

    Returns:
        Tuple of (cleaned_DataFrame, ValidationReport).

    Example:
        >>> clean_df, report = validate_features(features, target_col="churn")
        >>> print(report.summary())
        >>> if report.passed:
        ...     model.fit(clean_df)
    """
    logger.info("=" * 50)
    logger.info("🔍 FEATURE VALIDATION")
    logger.info("=" * 50)

    report = ValidationReport()
    out = df.copy()

    # ── Identify feature columns ───────────────────────────────────────
    exclude = set(id_cols or [])
    if target_col:
        exclude.add(target_col)
    feature_cols = [c for c in out.columns if c not in exclude]
    numeric_cols = out[feature_cols].select_dtypes(include=["number"]).columns.tolist()

    logger.info(f"   Columns: {len(df.columns)} total, {len(feature_cols)} features, {len(numeric_cols)} numeric")

    # ── Check 1: Null values ───────────────────────────────────────────
    null_counts = out[feature_cols].isnull().sum()
    total_nulls = null_counts.sum()

    if total_nulls == 0:
        report.add_check("Null values", True, "0 nulls found")
    else:
        null_cols = null_counts[null_counts > 0]
        detail = f"{total_nulls} nulls in {len(null_cols)} columns: {list(null_cols.index[:5])}"
        if fix_nulls:
            out[feature_cols] = out[feature_cols].fillna(0)
            detail += " → filled with 0"
            report.add_check("Null values", True, detail)
            logger.warning(f"   ⚠️  {detail}")
        else:
            report.add_check("Null values", False, detail)

    # ── Check 2: Infinite values ───────────────────────────────────────
    if numeric_cols:
        inf_mask = np.isinf(out[numeric_cols].values)
        total_infs = inf_mask.sum()

        if total_infs == 0:
            report.add_check("Infinite values", True, "0 infinities found")
        else:
            inf_col_counts = pd.Series(inf_mask.sum(axis=0), index=numeric_cols)
            inf_cols = inf_col_counts[inf_col_counts > 0]
            detail = f"{total_infs} infs in {len(inf_cols)} columns"
            if fix_inf:
                # Clip to large finite values
                for col in inf_cols.index:
                    finite_vals = out[col][np.isfinite(out[col])]
                    if len(finite_vals) > 0:
                        out[col] = out[col].clip(
                            lower=finite_vals.min(),
                            upper=finite_vals.max(),
                        )
                detail += " → clipped to finite range"
                report.add_check("Infinite values", True, detail)
                logger.warning(f"   ⚠️  {detail}")
            else:
                report.add_check("Infinite values", False, detail)
    else:
        report.add_check("Infinite values", True, "No numeric columns to check")

    # ── Check 3: Feature count ─────────────────────────────────────────
    n_features = len(feature_cols)
    if n_features >= expected_min_features:
        report.add_check(
            "Feature count", True,
            f"{n_features} features (≥ {expected_min_features} required)"
        )
    else:
        report.add_check(
            "Feature count", False,
            f"{n_features} features (< {expected_min_features} required)"
        )

    # ── Check 4: Constant columns (zero variance) ─────────────────────
    if numeric_cols:
        variances = out[numeric_cols].var()
        constant_cols = variances[variances == 0].index.tolist()

        if not constant_cols:
            report.add_check("Constant columns", True, "No zero-variance columns")
        else:
            detail = f"{len(constant_cols)} constant columns: {constant_cols[:5]}"
            if drop_constant:
                out = out.drop(columns=constant_cols)
                report.dropped_columns.extend(constant_cols)
                detail += " → dropped"
                report.add_check("Constant columns", True, detail)
                logger.warning(f"   ⚠️  {detail}")
            else:
                report.add_check("Constant columns", False, detail)
    else:
        report.add_check("Constant columns", True, "No numeric columns to check")

    # ── Check 5: Duplicate columns ─────────────────────────────────────
    dup_cols = out.columns[out.columns.duplicated()].tolist()
    if not dup_cols:
        report.add_check("Duplicate columns", True, "No duplicate column names")
    else:
        report.add_check("Duplicate columns", False, f"Duplicates found: {dup_cols}")

    # ── Log summary ────────────────────────────────────────────────────
    logger.info(report.summary())
    return out, report


# ═══════════════════════════════════════════════════════════════════════════
# 2. FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════


def feature_importance(
    X: pd.DataFrame,
    y: pd.Series,
    method: Literal["lightgbm", "random_forest"] = "lightgbm",
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Compute feature importance using a quick, shallow model.

    Trains a lightweight model (100 trees, max_depth=4) purely for
    importance ranking — NOT for prediction. This is a diagnostic tool
    to verify that engineered features carry predictive signal.

    Args:
        X: Feature DataFrame (numeric only, no IDs or target).
        y: Target Series (binary 0/1).
        method: "lightgbm" (faster, handles imbalance) or
                "random_forest" (no extra dependency).
        top_n: Number of top features to display.

    Returns:
        DataFrame with columns: feature, importance, rank.
        Sorted by importance descending.

    Example:
        >>> importance = feature_importance(X_train, y_train)
        >>> print(importance.head(10))
    """
    logger.info("=" * 50)
    logger.info(f"📊 FEATURE IMPORTANCE ({method})")
    logger.info(f"   X: {X.shape}, y: {y.shape} (positive rate: {y.mean():.2%})")
    logger.info("=" * 50)

    feature_names = list(X.columns)

    if method == "lightgbm":
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            num_leaves=16,
            min_child_samples=20,
            class_weight="balanced",
            verbosity=-1,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X.values, y.values)
        importances = model.feature_importances_

    elif method == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X.values, y.values)
        importances = model.feature_importances_

    else:
        raise ValueError(f"Unknown method: {method}. Use 'lightgbm' or 'random_forest'.")

    # ── Build importance DataFrame ─────────────────────────────────────
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    })
    importance_df = importance_df.sort_values("importance", ascending=False).reset_index(drop=True)
    importance_df["rank"] = range(1, len(importance_df) + 1)
    importance_df["importance_pct"] = (
        importance_df["importance"] / importance_df["importance"].sum() * 100
    ).round(2)

    # ── Log top features ───────────────────────────────────────────────
    display_n = min(top_n, len(importance_df))
    logger.info(f"\n   Top {display_n} features:")
    for _, row in importance_df.head(display_n).iterrows():
        bar = "█" * int(row["importance_pct"])
        logger.info(f"   {row['rank']:3d}. {row['feature']:30s} {row['importance_pct']:5.1f}% {bar}")

    # ── Warn about low-importance features ─────────────────────────────
    zero_imp = importance_df[importance_df["importance"] == 0]
    if len(zero_imp) > 0:
        logger.warning(
            f"   ⚠️  {len(zero_imp)} features with ZERO importance: "
            f"{list(zero_imp['feature'].values[:5])}"
        )

    return importance_df


# ═══════════════════════════════════════════════════════════════════════════
# 3. FULL VALIDATION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════


def validate_and_rank(
    df: pd.DataFrame,
    feature_type: Literal["churn", "fraud"],
    method: str = "lightgbm",
) -> tuple[pd.DataFrame, pd.DataFrame, ValidationReport]:
    """
    Run full validation + feature importance in one call.

    Combines validate_features() and feature_importance() into a single
    entry point. Identifies the target and ID columns automatically
    based on feature_type.

    Args:
        df: Feature DataFrame (output from build_pipeline).
        feature_type: "churn" or "fraud".
        method: Importance method ("lightgbm" or "random_forest").

    Returns:
        Tuple of (cleaned_df, importance_df, validation_report).

    Example:
        >>> clean, importance, report = validate_and_rank(processed, "churn")
        >>> print(report.summary())
        >>> print(importance.head(10))
    """
    # ── Determine metadata columns ─────────────────────────────────────
    if feature_type == "churn":
        id_cols = ["customer_id"]
        target_col = "churn"
    elif feature_type == "fraud":
        id_cols = ["transaction_id", "customer_id"]
        target_col = "is_fraud"
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")

    # ── Step 1: Validate ───────────────────────────────────────────────
    clean_df, report = validate_features(
        df, id_cols=id_cols, target_col=target_col
    )

    # ── Step 2: Feature importance ─────────────────────────────────────
    feature_cols = [
        c for c in clean_df.columns
        if c not in id_cols and c != target_col
    ]
    X = clean_df[feature_cols].astype(float)
    y = clean_df[target_col]

    importance = feature_importance(X, y, method=method)

    return clean_df, importance, report


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run validation + importance on synthetic data:
        python -m src.features.validation
    """
    from src.features.pipeline import build_pipeline, extract_features_and_target

    from src.data.generator import generate_all

    print("=" * 60)
    print("URRIS v3.5 — Feature Validation & Importance Demo")
    print("=" * 60)

    # Generate data
    datasets = generate_all(n_customers=1_000, n_transactions=10_000)

    # ── CHURN ──────────────────────────────────────────────────────────
    print("\n📋 CHURN VALIDATION")
    churn_pipe = build_pipeline("churn")
    churn_processed = churn_pipe.fit_transform(datasets["customers"])

    clean, importance, report = validate_and_rank(churn_processed, "churn")
    print(report.summary())
    print(f"\n📊 Top 10 Churn Features:\n{importance.head(10).to_string(index=False)}\n")

    # ── FRAUD ──────────────────────────────────────────────────────────
    print("\n📋 FRAUD VALIDATION")
    fraud_pipe = build_pipeline("fraud", scaler="robust")
    fraud_processed = fraud_pipe.fit_transform(datasets["transactions"])

    clean, importance, report = validate_and_rank(fraud_processed, "fraud")
    print(report.summary())
    print(f"\n📊 Top 10 Fraud Features:\n{importance.head(10).to_string(index=False)}\n")

# ============================================================================
# URRIS v3.5 — Model Explainability (SHAP)
# ============================================================================
# Provides human-readable explanations for model predictions using SHAP
# (SHapley Additive exPlanations) TreeExplainer.
#
# Two levels of explanation:
#   Global: Which features matter most across all predictions?
#   Local:  Why did the model flag THIS customer / transaction?
#
# All outputs are JSON-friendly for API responses and logging.
#
# Usage:
#   importance = get_global_importance(model, X)
#   explanation = explain_prediction(model, X.iloc[[0]])
# ============================================================================

import sys
from typing import Optional

import numpy as np
import pandas as pd
import shap
from loguru import logger

# ── Force UTF-8 on Windows ────────────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# 1. GLOBAL FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════


def get_global_importance(
    model,
    X: pd.DataFrame,
    max_samples: int = 1000,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Compute global feature importance using SHAP TreeExplainer.

    Unlike model.feature_importances_ (which uses split count or gain),
    SHAP values measure each feature's marginal contribution to every
    prediction. This gives a more accurate and theoretically grounded
    ranking.

    For large datasets, a random subsample is used for speed.

    Args:
        model: Fitted tree-based classifier (LightGBM, XGBoost, RandomForest).
        X: Feature DataFrame.
        max_samples: Maximum rows to explain (subsample for speed).
        top_n: Number of top features to return.

    Returns:
        DataFrame with columns: feature, mean_abs_shap, rank.
        Sorted by mean_abs_shap descending.

    Example:
        >>> importance = get_global_importance(lgbm_model, X_test)
        >>> print(importance.head(10))
    """
    logger.info("=" * 55)
    logger.info("  SHAP: Global Feature Importance")
    logger.info("=" * 55)

    # Subsample for speed on large datasets
    if len(X) > max_samples:
        X_sample = X.sample(n=max_samples, random_state=42)
        logger.info(f"  Subsampled: {len(X):,} -> {max_samples:,} rows")
    else:
        X_sample = X

    # Compute SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For binary classification, shap_values may be a list [neg, pos]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # positive class

    # Mean absolute SHAP value per feature
    mean_abs = np.abs(shap_values).mean(axis=0)

    importance = pd.DataFrame({
        "feature": X_sample.columns,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)

    importance["rank"] = range(1, len(importance) + 1)

    logger.info(f"  Top {min(top_n, len(importance))} features:")
    for _, row in importance.head(10).iterrows():
        bar = "#" * max(int(row["mean_abs_shap"] / importance["mean_abs_shap"].max() * 30), 1)
        logger.info(f"    {row['rank']:>2d}. {row['feature']:30s} {row['mean_abs_shap']:.4f} {bar}")

    return importance


# ═══════════════════════════════════════════════════════════════════════════
# 2. LOCAL PREDICTION EXPLANATION
# ═══════════════════════════════════════════════════════════════════════════


def explain_prediction(
    model,
    X_row: pd.DataFrame,
    top_n: int = 10,
) -> dict:
    """
    Explain a single prediction using SHAP values.

    Returns a JSON-friendly dict showing which features pushed the
    prediction higher (positive SHAP) or lower (negative SHAP).

    This is what powers the "Why was I flagged?" feature in the API.

    Args:
        model: Fitted tree-based classifier.
        X_row: Single-row DataFrame (one customer or transaction).
        top_n: Number of top contributing features to return.

    Returns:
        Dict with keys:
            - prediction: predicted class (0/1)
            - probability: predicted probability of positive class
            - base_value: model's average prediction (bias)
            - top_positive: features pushing prediction UP
            - top_negative: features pushing prediction DOWN
            - all_contributions: full list sorted by |SHAP|

    Example:
        >>> explanation = explain_prediction(model, X_test.iloc[[42]])
        >>> for f in explanation["top_positive"]:
        ...     print(f"{f['feature']}: +{f['shap_value']:.4f}")
    """
    if len(X_row) != 1:
        raise ValueError(f"Expected 1 row, got {len(X_row)}. Use X.iloc[[idx]].")

    # Prediction
    pred_class = int(model.predict(X_row)[0])
    pred_proba = float(model.predict_proba(X_row)[0, 1])

    # SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_row)

    # For binary classification
    if isinstance(shap_values, list):
        sv = shap_values[1][0]  # positive class, first (only) row
        base = float(explainer.expected_value[1])
    else:
        sv = shap_values[0]
        base = float(
            explainer.expected_value[1]
            if isinstance(explainer.expected_value, (list, np.ndarray))
            else explainer.expected_value
        )

    # Build contribution list
    contributions = []
    for i, col in enumerate(X_row.columns):
        contributions.append({
            "feature": col,
            "value": _safe_value(X_row.iloc[0, i]),
            "shap_value": round(float(sv[i]), 6),
            "impact": "positive" if sv[i] > 0 else "negative",
        })

    # Sort by absolute SHAP value
    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    # Split into positive and negative contributors
    top_positive = [c for c in contributions if c["shap_value"] > 0][:top_n]
    top_negative = [c for c in contributions if c["shap_value"] < 0][:top_n]

    explanation = {
        "prediction": pred_class,
        "probability": round(pred_proba, 6),
        "base_value": round(base, 6),
        "top_positive": top_positive,
        "top_negative": top_negative,
        "all_contributions": contributions[:top_n],
    }

    logger.info(f"  Prediction: {pred_class} (p={pred_proba:.4f})")
    logger.info(f"  Base value: {base:.4f}")
    logger.info(f"  Top drivers (+):")
    for c in top_positive[:5]:
        logger.info(f"    + {c['feature']:30s} shap={c['shap_value']:+.4f}  val={c['value']}")
    logger.info(f"  Top drivers (-):")
    for c in top_negative[:5]:
        logger.info(f"    - {c['feature']:30s} shap={c['shap_value']:+.4f}  val={c['value']}")

    return explanation


def _safe_value(val) -> object:
    """Convert numpy types to JSON-serializable Python types."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return round(float(val), 6)
    if isinstance(val, np.bool_):
        return bool(val)
    return val


# ═══════════════════════════════════════════════════════════════════════════
# 3. BATCH EXPLANATIONS
# ═══════════════════════════════════════════════════════════════════════════


def explain_batch(
    model,
    X: pd.DataFrame,
    top_n: int = 5,
) -> list[dict]:
    """
    Explain multiple predictions in batch.

    Args:
        model: Fitted tree-based classifier.
        X: Multi-row DataFrame.
        top_n: Top features per prediction.

    Returns:
        List of explanation dicts (same format as explain_prediction).
    """
    logger.info(f"  SHAP: Explaining {len(X)} predictions...")

    explanations = []
    for i in range(len(X)):
        exp = explain_prediction(model, X.iloc[[i]], top_n=top_n)
        explanations.append(exp)

    logger.info(f"  Done: {len(explanations)} explanations generated")
    return explanations


# ═══════════════════════════════════════════════════════════════════════════
# 4. SUMMARY FOR API / JSON
# ═══════════════════════════════════════════════════════════════════════════


def format_explanation_for_api(explanation: dict) -> dict:
    """
    Format an explanation dict for clean API/JSON output.

    Strips internal details and returns a concise, user-friendly response.

    Args:
        explanation: Dict from explain_prediction().

    Returns:
        Simplified dict suitable for FastAPI response.
    """
    return {
        "prediction": explanation["prediction"],
        "probability": explanation["probability"],
        "risk_level": (
            "HIGH" if explanation["probability"] > 0.7
            else "MEDIUM" if explanation["probability"] > 0.3
            else "LOW"
        ),
        "reasons_for": [
            {"feature": c["feature"], "impact": round(c["shap_value"], 4)}
            for c in explanation["top_positive"][:5]
        ],
        "reasons_against": [
            {"feature": c["feature"], "impact": round(c["shap_value"], 4)}
            for c in explanation["top_negative"][:5]
        ],
    }


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run SHAP explanations:
        python -m src.models.explain
    """
    import json
    from src.data.generator import generate_all
    from src.features.pipeline import build_pipeline, extract_features_and_target
    from src.models.train import train_churn_model, train_fraud_model

    print("=" * 55)
    print("  URRIS v3.5 — SHAP Explanations")
    print("=" * 55)

    # ── Generate + train ───────────────────────────────────────────────
    datasets = generate_all(n_customers=2_000, n_transactions=10_000, seed=42)

    churn_pipe = build_pipeline("churn")
    churn_processed = churn_pipe.fit_transform(datasets["customers"])
    X_churn, y_churn = extract_features_and_target(churn_processed, "churn")

    churn_model, _, churn_splits = train_churn_model(X_churn, y_churn)

    # ── Global importance ──────────────────────────────────────────────
    print("\n--- Global Feature Importance ---")
    importance = get_global_importance(churn_model, churn_splits["X_test"])
    print(importance.to_string(index=False))

    # ── Local explanation (single customer) ────────────────────────────
    print("\n--- Single Prediction Explanation ---")
    explanation = explain_prediction(churn_model, churn_splits["X_test"].iloc[[0]])
    api_output = format_explanation_for_api(explanation)
    print(json.dumps(api_output, indent=2))

    # ── Batch (first 3 customers) ──────────────────────────────────────
    print("\n--- Batch Explanations (3 customers) ---")
    batch = explain_batch(churn_model, churn_splits["X_test"].head(3))
    for i, exp in enumerate(batch):
        api = format_explanation_for_api(exp)
        print(f"\n  Customer {i+1}: {api['risk_level']} risk (p={api['probability']:.4f})")
        for r in api["reasons_for"][:3]:
            print(f"    + {r['feature']}: {r['impact']:+.4f}")

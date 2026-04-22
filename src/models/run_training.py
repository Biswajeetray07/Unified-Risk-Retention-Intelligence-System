# ============================================================================
# URRIS v3.5 — Training Orchestrator
# ============================================================================
# End-to-end training pipeline that ties every module together:
#
#   1. Data generation / loading
#   2. Feature engineering (churn + fraud pipelines)
#   3. Baseline models (LogReg + DecisionTree)
#   4. Advanced models (LightGBM + XGBoost)
#   5. Hyperparameter tuning (Optuna)
#   6. Full evaluation (ML metrics + business metrics)
#   7. MLflow experiment logging
#   8. Best model selection + save
#
# CLI:
#   python -m src.models.run_training                  # full pipeline
#   python -m src.models.run_training --skip-tuning    # skip Optuna
#   python -m src.models.run_training --task churn     # churn only
#   python -m src.models.run_training --task fraud     # fraud only
#   python -m src.models.run_training --data-source kaggle  # real Kaggle data
# ============================================================================

import sys
import argparse
import time
from pathlib import Path

import pandas as pd
from loguru import logger

# ── Force UTF-8 on Windows ────────────────────────────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# ── Project paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "data" / "models"


# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

DEFAULT_CONFIG = {
    # Data
    "n_customers": 5_000,
    "n_transactions": 50_000,
    "seed": 42,
    "data_source": "synthetic",  # 'synthetic' or 'kaggle'

    # Tuning
    "n_trials_churn": 30,
    "n_trials_fraud": 30,

    # Output
    "save_models": True,
    "log_mlflow": True,
}


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════


def step_load_data(config: dict) -> dict:
    """Load or generate data for the training pipeline."""
    logger.info("=" * 60)
    logger.info("  STEP 1: Data Loading")
    logger.info("=" * 60)

    data_source = config.get("data_source", "synthetic")

    if data_source == "kaggle":
        from src.data.loader import load_kaggle_churn, load_kaggle_fraud

        logger.info("  Loading Kaggle datasets from data/external/...")
        customers = load_kaggle_churn()
        transactions = load_kaggle_fraud()

        # Wrap into the same structure as generate_all()
        datasets = {
            "customers": customers,
            "transactions": transactions,
        }
        logger.info(f"  Customers:    {datasets['customers'].shape} (Kaggle Telco Churn)")
        logger.info(f"  Transactions: {datasets['transactions'].shape} (Kaggle Credit Card Fraud)")
    else:
        from src.data.generator import generate_all

        churn_path = PROCESSED_DIR / "churn_features.csv"
        fraud_path = PROCESSED_DIR / "fraud_features.csv"

        if churn_path.exists() and fraud_path.exists():
            logger.info(f"  Found processed data in {PROCESSED_DIR}")
            logger.info("  Using existing files (delete to regenerate)")
        else:
            logger.info("  No processed data found — generating synthetic data...")

        datasets = generate_all(
            n_customers=config["n_customers"],
            n_transactions=config["n_transactions"],
            seed=config["seed"],
        )

        logger.info(f"  Customers:    {datasets['customers'].shape}")
        logger.info(f"  Transactions: {datasets['transactions'].shape}")

    return datasets


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════


def step_build_features(datasets: dict) -> dict:
    """Build churn and fraud feature sets."""
    from src.features.pipeline import build_pipeline, extract_features_and_target

    logger.info("=" * 60)
    logger.info("  STEP 2: Feature Engineering")
    logger.info("=" * 60)

    features = {}

    # Churn features
    churn_pipe = build_pipeline("churn")
    churn_processed = churn_pipe.fit_transform(datasets["customers"])
    X_churn, y_churn = extract_features_and_target(churn_processed, "churn")
    features["churn"] = {"X": X_churn, "y": y_churn}
    logger.info(f"  Churn features: {X_churn.shape} (churn rate: {y_churn.mean():.2%})")

    # Fraud features
    fraud_pipe = build_pipeline("fraud", scaler="robust")
    fraud_processed = fraud_pipe.fit_transform(datasets["transactions"])
    X_fraud, y_fraud = extract_features_and_target(fraud_processed, "fraud")
    features["fraud"] = {"X": X_fraud, "y": y_fraud}
    logger.info(f"  Fraud features: {X_fraud.shape} (fraud rate: {y_fraud.mean():.4%})")

    return features


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: BASELINE MODELS
# ═══════════════════════════════════════════════════════════════════════════


def step_train_baselines(features: dict, tasks: list) -> dict:
    """Train baseline models for comparison benchmarks."""
    from src.models.baseline import train_churn_baseline, train_fraud_baseline

    logger.info("=" * 60)
    logger.info("  STEP 3: Baseline Models")
    logger.info("=" * 60)

    results = {}

    if "churn" in tasks:
        X, y = features["churn"]["X"], features["churn"]["y"]
        model, metrics, splits = train_churn_baseline(X, y)
        results["churn_baseline"] = {
            "model": model, "metrics": metrics, "splits": splits,
            "name": "Churn Baseline (LogReg)",
        }

    if "fraud" in tasks:
        X, y = features["fraud"]["X"], features["fraud"]["y"]
        model, metrics, splits = train_fraud_baseline(X, y)
        results["fraud_baseline"] = {
            "model": model, "metrics": metrics, "splits": splits,
            "name": "Fraud Baseline (DTree)",
        }

    return results


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4: ADVANCED MODELS
# ═══════════════════════════════════════════════════════════════════════════


def step_train_advanced(features: dict, tasks: list) -> dict:
    """Train production-grade LightGBM and XGBoost models."""
    from src.models.train import train_churn_model, train_fraud_model

    logger.info("=" * 60)
    logger.info("  STEP 4: Advanced Models")
    logger.info("=" * 60)

    results = {}

    if "churn" in tasks:
        X, y = features["churn"]["X"], features["churn"]["y"]
        model, metrics, splits = train_churn_model(X, y)
        results["churn_advanced"] = {
            "model": model, "metrics": metrics, "splits": splits,
            "name": "Churn LightGBM",
        }

    if "fraud" in tasks:
        X, y = features["fraud"]["X"], features["fraud"]["y"]
        model, metrics, splits = train_fraud_model(X, y)
        results["fraud_advanced"] = {
            "model": model, "metrics": metrics, "splits": splits,
            "name": "Fraud XGBoost",
        }

    return results


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5: HYPERPARAMETER TUNING (OPTIONAL)
# ═══════════════════════════════════════════════════════════════════════════


def step_tune_models(features: dict, tasks: list, config: dict) -> dict:
    """Run Optuna hyperparameter tuning and retrain with best params."""
    from src.models.tuning import tune_churn_model, tune_fraud_model, train_tuned_model

    logger.info("=" * 60)
    logger.info("  STEP 5: Hyperparameter Tuning (Optuna)")
    logger.info("=" * 60)

    results = {}

    if "churn" in tasks:
        X, y = features["churn"]["X"], features["churn"]["y"]
        best_params, study = tune_churn_model(X, y, n_trials=config["n_trials_churn"])
        model, metrics, splits = train_tuned_model(X, y, best_params, "churn")
        results["churn_tuned"] = {
            "model": model, "metrics": metrics, "splits": splits,
            "name": "Churn LightGBM (Tuned)",
            "best_params": best_params,
            "study": study,
        }

    if "fraud" in tasks:
        X, y = features["fraud"]["X"], features["fraud"]["y"]
        best_params, study = tune_fraud_model(X, y, n_trials=config["n_trials_fraud"])
        model, metrics, splits = train_tuned_model(X, y, best_params, "fraud")
        results["fraud_tuned"] = {
            "model": model, "metrics": metrics, "splits": splits,
            "name": "Fraud XGBoost (Tuned)",
            "best_params": best_params,
            "study": study,
        }

    return results


# ═══════════════════════════════════════════════════════════════════════════
# STEP 6: FULL EVALUATION
# ═══════════════════════════════════════════════════════════════════════════


def step_evaluate_all(all_results: dict, tasks: list) -> dict:
    """Run full evaluation (ML + business + threshold) on all models."""
    from src.models.evaluate import full_evaluate

    logger.info("=" * 60)
    logger.info("  STEP 6: Full Evaluation")
    logger.info("=" * 60)

    evaluations = {}

    for key, res in all_results.items():
        model_type = "churn" if "churn" in key else "fraud"
        if model_type not in tasks:
            continue

        eval_result = full_evaluate(
            res["model"],
            res["splits"]["X_test"],
            res["splits"]["y_test"],
            res["name"],
            model_type,
        )
        evaluations[key] = eval_result

    return evaluations


# ═══════════════════════════════════════════════════════════════════════════
# STEP 7: MLFLOW LOGGING
# ═══════════════════════════════════════════════════════════════════════════


def step_log_mlflow(all_results: dict, evaluations: dict, tasks: list) -> dict:
    """Log all experiments to MLflow."""
    from src.models.mlflow_utils import setup_mlflow, log_experiment

    logger.info("=" * 60)
    logger.info("  STEP 7: MLflow Experiment Logging")
    logger.info("=" * 60)

    run_ids = {}

    for key, res in all_results.items():
        model_type = "churn" if "churn" in key else "fraud"
        if model_type not in tasks:
            continue

        experiment_name = f"urris_{model_type}"
        setup_mlflow(experiment_name)

        # Get evaluation metrics if available
        eval_metrics = evaluations.get(key, res.get("metrics", {}))

        # Get model params
        params = {}
        if hasattr(res["model"], "get_params"):
            params = res["model"].get_params()
        if "best_params" in res:
            params.update(res["best_params"])

        # Get feature names
        feat_names = None
        if "X_train" in res.get("splits", {}):
            feat_names = res["splits"]["X_train"].columns.tolist()
        elif "X_test" in res.get("splits", {}):
            feat_names = res["splits"]["X_test"].columns.tolist()

        # Get business result
        biz = eval_metrics.get("business_result") if isinstance(eval_metrics, dict) else None

        run_id = log_experiment(
            model=res["model"],
            metrics=eval_metrics,
            params=params,
            run_name=key,
            model_type=model_type,
            feature_names=feat_names,
            business_result=biz,
            tags={"pipeline_stage": key, "version": "3.5"},
        )
        run_ids[key] = run_id
        logger.info(f"  Logged {key} -> run_id={run_id}")

    return run_ids


# ═══════════════════════════════════════════════════════════════════════════
# STEP 8: BEST MODEL SELECTION + SAVE
# ═══════════════════════════════════════════════════════════════════════════


def step_select_and_save(
    all_results: dict,
    evaluations: dict,
    tasks: list,
) -> dict:
    """Select the best model per task and save to disk."""
    from src.models.evaluate import select_best_model
    from src.models.train import save_model

    logger.info("=" * 60)
    logger.info("  STEP 8: Best Model Selection + Save")
    logger.info("=" * 60)

    winners = {}

    for task in tasks:
        # Collect evaluations for this task
        task_evals = {
            k: v for k, v in evaluations.items() if task in k
        }

        if not task_evals:
            logger.warning(f"  No evaluations for {task}")
            continue

        # Select best by optimized net profit
        best_name, best_eval = select_best_model(task_evals, "net_profit_optimized")

        # Get the model object
        best_model = all_results[best_name]["model"]

        # Save
        save_model(best_model, f"best_{task}")
        winners[task] = {
            "name": best_name,
            "model": best_model,
            "auc_roc": best_eval["auc_roc"],
            "net_profit": best_eval.get("net_profit_optimized", 0),
            "optimal_threshold": best_eval.get("optimal_threshold", 0.5),
        }

        logger.info(f"  {task.upper()} WINNER: {best_name}")
        logger.info(f"    AUC-ROC:          {best_eval['auc_roc']:.4f}")
        logger.info(f"    Optimized Profit: ${best_eval.get('net_profit_optimized', 0):,.2f}")
        logger.info(f"    Best Threshold:   {best_eval.get('optimal_threshold', 0.5)}")

    return winners


# ═══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════


def print_summary(
    evaluations: dict,
    winners: dict,
    elapsed: float,
) -> None:
    """Print a final summary of the training pipeline."""
    from src.models.evaluate import compare_models, print_comparison

    print(f"\n{'='*60}")
    print(f"  URRIS v3.5 — Training Pipeline Summary")
    print(f"{'='*60}")
    print(f"  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Models evaluated: {len(evaluations)}")

    # Comparison tables
    churn_evals = {k: v for k, v in evaluations.items() if "churn" in k}
    fraud_evals = {k: v for k, v in evaluations.items() if "fraud" in k}

    if churn_evals:
        print(f"\n  CHURN MODELS:")
        table = compare_models(churn_evals)
        print_comparison(table, sort_by="AUC-ROC")

    if fraud_evals:
        print(f"\n  FRAUD MODELS:")
        table = compare_models(fraud_evals)
        print_comparison(table, sort_by="AUC-ROC")

    # Winners
    print(f"\n{'='*60}")
    print(f"  WINNERS (saved to {MODEL_DIR})")
    print(f"{'='*60}")
    for task, info in winners.items():
        print(f"  {task.upper():8s} -> {info['name']}")
        print(f"             AUC: {info['auc_roc']:.4f} | "
              f"Profit: ${info['net_profit']:,.2f} | "
              f"Threshold: {info['optimal_threshold']}")
    print(f"{'='*60}\n")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════


def run_training_pipeline(
    tasks: list = None,
    skip_tuning: bool = False,
    config: dict = None,
) -> dict:
    """
    Execute the full URRIS training pipeline.

    This is the single entry point that orchestrates every step:
    data → features → baselines → advanced → tuning → eval → log → save.

    Args:
        tasks: List of tasks to run. Default: ["churn", "fraud"].
        skip_tuning: Skip Optuna hyperparameter tuning.
        config: Override default configuration.

    Returns:
        Dict with keys: evaluations, winners, run_ids.
    """
    if tasks is None:
        tasks = ["churn", "fraud"]
    if config is None:
        config = DEFAULT_CONFIG.copy()

    start_time = time.time()

    print("=" * 60)
    print("  URRIS v3.5 — Full Training Pipeline")
    print(f"  Tasks: {tasks}")
    print(f"  Data source: {config.get('data_source', 'synthetic')}")
    print(f"  Tuning: {'ON' if not skip_tuning else 'OFF'}")
    print("=" * 60)

    # ── Step 1: Load data ──────────────────────────────────────────────
    datasets = step_load_data(config)

    # ── Step 2: Build features ─────────────────────────────────────────
    features = step_build_features(datasets)

    # ── Step 3: Train baselines ────────────────────────────────────────
    baseline_results = step_train_baselines(features, tasks)

    # ── Step 4: Train advanced models ──────────────────────────────────
    advanced_results = step_train_advanced(features, tasks)

    # ── Step 5: Hyperparameter tuning (optional) ───────────────────────
    tuned_results = {}
    if not skip_tuning:
        tuned_results = step_tune_models(features, tasks, config)

    # ── Merge all results ──────────────────────────────────────────────
    all_results = {**baseline_results, **advanced_results, **tuned_results}

    # ── Step 6: Full evaluation ────────────────────────────────────────
    evaluations = step_evaluate_all(all_results, tasks)

    # ── Step 7: MLflow logging ─────────────────────────────────────────
    run_ids = {}
    if config.get("log_mlflow", True):
        run_ids = step_log_mlflow(all_results, evaluations, tasks)

    # ── Step 8: Best model selection + save ────────────────────────────
    winners = {}
    if config.get("save_models", True):
        winners = step_select_and_save(all_results, evaluations, tasks)

    # ── Summary ────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print_summary(evaluations, winners, elapsed)

    return {
        "evaluations": evaluations,
        "winners": winners,
        "run_ids": run_ids,
        "all_results": all_results,
    }


# ═══════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="URRIS v3.5 — Full Training Pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--task", choices=["churn", "fraud", "both"], default="both",
        help="Which task to train (default: both)",
    )
    parser.add_argument(
        "--skip-tuning", action="store_true",
        help="Skip Optuna hyperparameter tuning (faster)",
    )
    parser.add_argument(
        "--n-customers", type=int, default=5_000,
        help="Number of synthetic customers (default: 5000)",
    )
    parser.add_argument(
        "--n-transactions", type=int, default=50_000,
        help="Number of synthetic transactions (default: 50000)",
    )
    parser.add_argument(
        "--n-trials", type=int, default=30,
        help="Optuna trials per model (default: 30)",
    )
    parser.add_argument(
        "--no-mlflow", action="store_true",
        help="Disable MLflow logging",
    )
    parser.add_argument(
        "--data-source", choices=["synthetic", "kaggle"], default="synthetic",
        help="Data source: 'synthetic' (generated) or 'kaggle' (real datasets)",
    )

    args = parser.parse_args()

    tasks = ["churn", "fraud"] if args.task == "both" else [args.task]
    config = {
        **DEFAULT_CONFIG,
        "n_customers": args.n_customers,
        "n_transactions": args.n_transactions,
        "n_trials_churn": args.n_trials,
        "n_trials_fraud": args.n_trials,
        "log_mlflow": not args.no_mlflow,
        "data_source": args.data_source,
    }

    run_training_pipeline(
        tasks=tasks,
        skip_tuning=args.skip_tuning,
        config=config,
    )

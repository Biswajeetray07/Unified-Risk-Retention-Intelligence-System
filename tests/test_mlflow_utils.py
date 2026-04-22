# ============================================================================
# URRIS v3.5 — Tests for MLflow Experiment Tracking
# ============================================================================
# Tests use a temporary directory as the tracking URI to avoid polluting
# the project's mlruns/ directory.
# ============================================================================

import json
import numpy as np
import pandas as pd
import pytest
import mlflow

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.data.generator import generate_all
from src.features.pipeline import build_pipeline, extract_features_and_target
from src.metrics.business_metrics import BusinessResult, churn_business_value
from src.models.mlflow_utils import (
    setup_mlflow,
    log_experiment,
    log_confusion_matrix,
    log_feature_importance,
    log_business_metrics,
    list_runs,
)


# ── Shared fixtures ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def trained_churn():
    """Return (model, X_test, y_test, feature_names) for churn."""
    datasets = generate_all(n_customers=300, n_transactions=1_000, seed=42)
    pipe = build_pipeline("churn")
    processed = pipe.fit_transform(datasets["customers"])
    X, y = extract_features_and_target(processed, "churn")

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    model = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test, X_train.columns.tolist()


@pytest.fixture
def mlflow_tmp(tmp_path):
    """Set up MLflow with a temporary tracking directory."""
    uri = tmp_path.as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("test_experiment")
    return tmp_path


# ═══════════════════════════════════════════════════════════════════════════
# SETUP TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestSetupMlflow:
    """Tests for setup_mlflow()."""

    def test_returns_experiment_id(self, tmp_path):
        exp_id = setup_mlflow("test_setup", tracking_uri=tmp_path.as_uri())
        assert isinstance(exp_id, str)

    def test_experiment_name_set(self, tmp_path):
        setup_mlflow("custom_name", tracking_uri=tmp_path.as_uri())
        exp = mlflow.get_experiment_by_name("custom_name")
        assert exp is not None
        assert exp.name == "custom_name"

    def test_idempotent(self, tmp_path):
        """Calling setup twice with same name should not fail."""
        id1 = setup_mlflow("idempotent_test", tracking_uri=tmp_path.as_uri())
        id2 = setup_mlflow("idempotent_test", tracking_uri=tmp_path.as_uri())
        assert id1 == id2


# ═══════════════════════════════════════════════════════════════════════════
# LOG EXPERIMENT TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestLogExperiment:
    """Tests for log_experiment()."""

    def test_returns_run_id(self, trained_churn, mlflow_tmp):
        model, X_test, y_test, feat_names = trained_churn

        from src.models.baseline import evaluate_model
        metrics = evaluate_model(model, X_test, y_test, "test")

        run_id = log_experiment(
            model=model,
            metrics=metrics,
            params={"max_iter": 500, "solver": "lbfgs"},
            run_name="test_run",
            model_type="churn",
            feature_names=feat_names,
        )
        assert isinstance(run_id, str)
        assert len(run_id) == 32

    def test_metrics_logged(self, trained_churn, mlflow_tmp):
        model, X_test, y_test, feat_names = trained_churn

        from src.models.baseline import evaluate_model
        metrics = evaluate_model(model, X_test, y_test, "test")

        run_id = log_experiment(
            model=model,
            metrics=metrics,
            params={"test": "value"},
            run_name="metrics_test",
        )

        run = mlflow.get_run(run_id)
        logged_metrics = run.data.metrics
        assert "auc_roc" in logged_metrics
        assert "f1" in logged_metrics
        assert "accuracy" in logged_metrics

    def test_params_logged(self, trained_churn, mlflow_tmp):
        model, X_test, y_test, _ = trained_churn

        from src.models.baseline import evaluate_model
        metrics = evaluate_model(model, X_test, y_test, "test")

        run_id = log_experiment(
            model=model,
            metrics=metrics,
            params={"learning_rate": "0.05", "max_depth": "6"},
            run_name="params_test",
        )

        run = mlflow.get_run(run_id)
        assert "learning_rate" in run.data.params
        assert "max_depth" in run.data.params

    def test_tags_logged(self, trained_churn, mlflow_tmp):
        model, X_test, y_test, _ = trained_churn

        from src.models.baseline import evaluate_model
        metrics = evaluate_model(model, X_test, y_test, "test")

        run_id = log_experiment(
            model=model,
            metrics=metrics,
            params={},
            run_name="tags_test",
            tags={"version": "3.5", "dataset": "synthetic"},
        )

        run = mlflow.get_run(run_id)
        assert run.data.tags["version"] == "3.5"
        assert run.data.tags["model_type"] == "churn"

    def test_with_business_result(self, trained_churn, mlflow_tmp):
        model, X_test, y_test, feat_names = trained_churn

        from src.models.baseline import evaluate_model
        metrics = evaluate_model(model, X_test, y_test, "test")

        y_proba = model.predict_proba(X_test)[:, 1]
        biz = churn_business_value(y_test, y_proba)

        run_id = log_experiment(
            model=model,
            metrics=metrics,
            params={},
            run_name="biz_test",
            business_result=biz,
        )

        run = mlflow.get_run(run_id)
        assert "biz_net_profit" in run.data.metrics


# ═══════════════════════════════════════════════════════════════════════════
# ARTIFACT LOGGER TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestArtifactLoggers:
    """Tests for individual artifact loggers."""

    def test_confusion_matrix_logged(self, mlflow_tmp):
        cm = np.array([[90, 10], [5, 45]])
        with mlflow.start_run() as run:
            log_confusion_matrix(cm)
            run_id = run.info.run_id

        # Verify run completed and artifact URI was assigned
        run_data = mlflow.get_run(run_id)
        assert run_data.info.status == "FINISHED"
        assert run_data.info.artifact_uri is not None

    def test_feature_importance_logged(self, mlflow_tmp):
        features = ["feat_a", "feat_b", "feat_c"]
        importances = np.array([0.5, 0.3, 0.2])
        with mlflow.start_run() as run:
            log_feature_importance(features, importances, top_n=3)
            run_id = run.info.run_id

        run_data = mlflow.get_run(run_id)
        assert run_data.info.status == "FINISHED"
        assert run_data.info.artifact_uri is not None

    def test_business_metrics_logged(self, mlflow_tmp):
        biz = BusinessResult(
            model_type="churn", net_profit=5000, revenue_saved=8000,
            cost_incurred=3000, missed_loss=2000, roi=166.7,
            tp=80, fp=30, fn=20, tn=870,
        )
        with mlflow.start_run():
            log_business_metrics(biz)
            run_id = mlflow.active_run().info.run_id

        run = mlflow.get_run(run_id)
        assert run.data.metrics["biz_net_profit"] == 5000
        assert run.data.metrics["biz_roi_pct"] == 166.7


# ═══════════════════════════════════════════════════════════════════════════
# LIST RUNS TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestListRuns:
    """Tests for list_runs()."""

    def test_returns_dataframe(self, mlflow_tmp):
        mlflow.set_experiment("list_test")
        with mlflow.start_run():
            mlflow.log_metric("auc_roc", 0.85)

        runs = list_runs("list_test", sort_by="metrics.auc_roc")
        assert isinstance(runs, pd.DataFrame)
        assert len(runs) >= 1

    def test_nonexistent_experiment(self, mlflow_tmp):
        runs = list_runs("nonexistent_experiment_xyz")
        assert isinstance(runs, pd.DataFrame)
        assert len(runs) == 0

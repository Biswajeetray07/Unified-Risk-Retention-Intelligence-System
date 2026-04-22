# ============================================================================
# URRIS v3.5 — Tests for Performance Tracking
# ============================================================================

import pytest
import numpy as np
import pandas as pd

from src.monitoring.performance import (
    PerformanceStore,
    track_performance,
    get_rolling_metrics,
    compare_to_baseline,
    get_trend_data,
)


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def predictions_df():
    np.random.seed(42)
    return pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(200)],
        "probability": np.concatenate([
            np.random.beta(2, 5, 140),   # mostly low (true negatives)
            np.random.beta(5, 2, 60),    # mostly high (true positives)
        ]),
    })


@pytest.fixture
def actuals_df():
    return pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(200)],
        "actual": np.array([0] * 140 + [1] * 60),
    })


@pytest.fixture
def store(tmp_path):
    return PerformanceStore(db_path=str(tmp_path / "perf_test.db"))


# ═══════════════════════════════════════════════════════════════════════════
# STORE TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestPerformanceStore:

    def test_init_creates_table(self, store):
        df = store.query_all("churn")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0

    def test_insert_and_query(self, store):
        store.insert({
            "model_type": "churn", "eval_date": "2026-04-20",
            "n_samples": 100, "auc": 0.85, "precision": 0.80,
            "recall": 0.75, "f1": 0.77, "accuracy": 0.82,
            "baseline_auc": 0.891, "auc_delta": -0.041,
            "degraded": False,
        })
        df = store.query_all("churn")
        assert len(df) == 1
        assert df.iloc[0]["auc"] == 0.85

    def test_query_filters_by_model_type(self, store):
        for mt in ["churn", "fraud"]:
            store.insert({
                "model_type": mt, "eval_date": "2026-04-20",
                "n_samples": 50, "auc": 0.80, "precision": 0.75,
                "recall": 0.70, "f1": 0.72, "accuracy": 0.78,
            })
        assert len(store.query_all("churn")) == 1
        assert len(store.query_all("fraud")) == 1


# ═══════════════════════════════════════════════════════════════════════════
# TRACK PERFORMANCE TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestTrackPerformance:

    def test_returns_dict(self, predictions_df, actuals_df, tmp_path):
        result = track_performance(
            predictions_df, actuals_df,
            model_type="churn", db_path=str(tmp_path / "t1.db"),
        )
        assert isinstance(result, dict)

    def test_has_required_metrics(self, predictions_df, actuals_df, tmp_path):
        result = track_performance(
            predictions_df, actuals_df,
            model_type="churn", db_path=str(tmp_path / "t2.db"),
        )
        for key in ["auc", "precision", "recall", "f1", "accuracy"]:
            assert key in result
            assert 0 <= result[key] <= 1

    def test_auc_reasonable(self, predictions_df, actuals_df, tmp_path):
        result = track_performance(
            predictions_df, actuals_df,
            model_type="churn", db_path=str(tmp_path / "t3.db"),
        )
        # With correlated predictions/actuals, AUC should be decent
        assert result["auc"] > 0.5

    def test_persists_to_db(self, predictions_df, actuals_df, tmp_path):
        db = str(tmp_path / "t4.db")
        track_performance(predictions_df, actuals_df, model_type="churn", db_path=db)
        store = PerformanceStore(db)
        df = store.query_all("churn")
        assert len(df) == 1

    def test_baseline_comparison(self, predictions_df, actuals_df, tmp_path):
        result = track_performance(
            predictions_df, actuals_df,
            model_type="churn", db_path=str(tmp_path / "t5.db"),
        )
        assert "baseline_auc" in result
        assert "auc_delta" in result
        assert isinstance(result["degraded"], bool)

    def test_empty_merge_returns_error(self, tmp_path):
        pred = pd.DataFrame({"customer_id": ["A"], "probability": [0.5]})
        actual = pd.DataFrame({"customer_id": ["B"], "actual": [1]})
        result = track_performance(
            pred, actual, model_type="churn",
            db_path=str(tmp_path / "t6.db"),
        )
        assert result.get("error") == "no_matching_records"

    def test_custom_threshold(self, predictions_df, actuals_df, tmp_path):
        r1 = track_performance(
            predictions_df, actuals_df, model_type="churn",
            threshold=0.3, db_path=str(tmp_path / "t7a.db"),
        )
        r2 = track_performance(
            predictions_df, actuals_df, model_type="churn",
            threshold=0.7, db_path=str(tmp_path / "t7b.db"),
        )
        # Lower threshold → higher recall, lower precision
        assert r1["recall"] >= r2["recall"]


# ═══════════════════════════════════════════════════════════════════════════
# ROLLING METRICS TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestGetRollingMetrics:

    def test_no_data(self, tmp_path):
        result = get_rolling_metrics(
            model_type="churn", window=7,
            db_path=str(tmp_path / "r1.db"),
        )
        assert result["status"] == "no_data"
        assert result["n_evaluations"] == 0

    def test_with_data(self, predictions_df, actuals_df, tmp_path):
        db = str(tmp_path / "r2.db")
        # Insert 3 days of evaluations
        for i in range(3):
            track_performance(
                predictions_df, actuals_df, model_type="churn",
                db_path=db, eval_date=f"2026-04-{20+i}",
            )
        result = get_rolling_metrics(model_type="churn", window=30, db_path=db)
        assert result["n_evaluations"] == 3
        assert "avg_auc" in result

    def test_trend_detection(self, tmp_path):
        db = str(tmp_path / "r3.db")
        store = PerformanceStore(db)
        # Insert improving trend
        for i, auc in enumerate([0.70, 0.75, 0.80, 0.85]):
            store.insert({
                "model_type": "churn", "eval_date": f"2026-04-{18+i}",
                "n_samples": 100, "auc": auc, "precision": 0.8,
                "recall": 0.7, "f1": 0.75, "accuracy": 0.8,
            })
        result = get_rolling_metrics("churn", window=30, db_path=db)
        assert result["trend"] in ("improving", "degrading", "stable", "insufficient_data")


# ═══════════════════════════════════════════════════════════════════════════
# BASELINE COMPARISON TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestCompareToBaseline:

    def test_healthy_model(self):
        metrics = {
            "model_type": "churn",
            "auc": 0.90, "precision": 0.85,
            "recall": 0.80, "f1": 0.82, "accuracy": 0.87,
        }
        result = compare_to_baseline(metrics)
        assert result["health"] == "healthy"

    def test_critical_model(self):
        metrics = {
            "model_type": "churn",
            "auc": 0.60, "precision": 0.50,
            "recall": 0.40, "f1": 0.44, "accuracy": 0.55,
        }
        result = compare_to_baseline(metrics)
        assert result["health"] == "critical"

    def test_has_per_metric_deltas(self):
        metrics = {
            "model_type": "fraud",
            "auc": 0.95, "precision": 0.90,
            "recall": 0.85, "f1": 0.87, "accuracy": 0.97,
        }
        result = compare_to_baseline(metrics)
        assert "metrics" in result
        for m in ["auc", "precision", "recall", "f1", "accuracy"]:
            assert m in result["metrics"]
            assert "delta" in result["metrics"][m]
            assert "status" in result["metrics"][m]

    def test_recommendation(self):
        result = compare_to_baseline({
            "model_type": "churn",
            "auc": 0.89, "precision": 0.82,
            "recall": 0.78, "f1": 0.80, "accuracy": 0.85,
        })
        assert "recommendation" in result
        assert len(result["recommendation"]) > 0


# ═══════════════════════════════════════════════════════════════════════════
# TREND DATA TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestGetTrendData:

    def test_empty_returns_empty_df(self, tmp_path):
        df = get_trend_data("churn", db_path=str(tmp_path / "td1.db"))
        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_returns_data(self, predictions_df, actuals_df, tmp_path):
        db = str(tmp_path / "td2.db")
        track_performance(predictions_df, actuals_df, model_type="churn", db_path=db)
        df = get_trend_data("churn", db_path=db)
        assert not df.empty
        assert "auc" in df.columns

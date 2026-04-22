# ============================================================================
# URRIS v3.5 — Tests for Business Metrics
# ============================================================================

import numpy as np
import pandas as pd
import pytest

from src.metrics.business_metrics import (
    BusinessResult,
    churn_business_value,
    fraud_business_value,
    find_optimal_threshold,
)


# ═══════════════════════════════════════════════════════════════════════════
# BUSINESS RESULT TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestBusinessResult:
    """Tests for the BusinessResult dataclass."""

    def test_default_values(self):
        r = BusinessResult()
        assert r.net_profit == 0.0
        assert r.roi == 0.0

    def test_summary_returns_string(self):
        r = BusinessResult(model_type="test", net_profit=1000.0)
        s = r.summary()
        assert "test" in s
        assert "$" in s


# ═══════════════════════════════════════════════════════════════════════════
# CHURN BUSINESS VALUE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestChurnBusinessValue:
    """Tests for churn_business_value()."""

    def test_returns_business_result(self):
        y_true = np.array([1, 1, 0, 0, 1])
        y_proba = np.array([0.8, 0.7, 0.3, 0.2, 0.6])
        result = churn_business_value(y_true, y_proba)
        assert isinstance(result, BusinessResult)

    def test_perfect_predictions(self):
        """Perfect model: all TP, no FP, no FN."""
        y_true = np.array([1, 1, 0, 0])
        y_proba = np.array([0.9, 0.8, 0.1, 0.2])
        result = churn_business_value(y_true, y_proba, threshold=0.5)
        assert result.tp == 2
        assert result.fp == 0
        assert result.fn == 0

    def test_profit_is_positive_for_good_model(self):
        """A good model should generate positive net profit."""
        y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
        y_proba = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.1, 0.3, 0.1, 0.2, 0.1])
        result = churn_business_value(y_true, y_proba, threshold=0.5)
        assert result.net_profit > 0

    def test_all_negatives_no_action(self):
        """If model predicts all negative, no cost but missed all churners."""
        y_true = np.array([1, 1, 0, 0])
        y_proba = np.array([0.1, 0.2, 0.1, 0.1])
        result = churn_business_value(y_true, y_proba, threshold=0.5)
        assert result.tp == 0
        assert result.cost_incurred == 0
        assert result.missed_loss > 0

    def test_confusion_matrix_sums(self):
        y_true = np.array([1, 0, 1, 0, 1])
        y_proba = np.array([0.9, 0.8, 0.3, 0.2, 0.6])
        result = churn_business_value(y_true, y_proba)
        total = result.tp + result.fp + result.tn + result.fn
        assert total == len(y_true)

    def test_custom_costs(self):
        y_true = np.array([1, 0])
        y_proba = np.array([0.9, 0.1])
        result = churn_business_value(
            y_true, y_proba,
            revenue_per_save=2000, cost_per_action=50,
        )
        assert result.revenue_saved == 2000  # 1 TP * 2000
        assert result.cost_incurred == 50    # 1 action * 50

    def test_breakdown_has_keys(self):
        y_true = np.array([1, 0])
        y_proba = np.array([0.9, 0.1])
        result = churn_business_value(y_true, y_proba)
        assert "customers_saved" in result.breakdown
        assert "false_alarms" in result.breakdown
        assert "total_actions" in result.breakdown


# ═══════════════════════════════════════════════════════════════════════════
# FRAUD BUSINESS VALUE TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFraudBusinessValue:
    """Tests for fraud_business_value()."""

    def test_returns_business_result(self):
        y_true = np.array([1, 0, 0, 0, 1])
        y_proba = np.array([0.9, 0.1, 0.1, 0.1, 0.8])
        result = fraud_business_value(y_true, y_proba)
        assert isinstance(result, BusinessResult)

    def test_perfect_fraud_detection(self):
        y_true = np.array([1, 1, 0, 0])
        y_proba = np.array([0.9, 0.8, 0.1, 0.2])
        result = fraud_business_value(y_true, y_proba, threshold=0.5)
        assert result.tp == 2
        assert result.fn == 0
        assert result.missed_loss == 0

    def test_prevented_loss_calculation(self):
        y_true = np.array([1, 0])
        y_proba = np.array([0.9, 0.1])
        result = fraud_business_value(
            y_true, y_proba, avg_fraud_loss=5000, investigation_cost=200,
        )
        assert result.revenue_saved == 5000   # 1 TP * 5000
        assert result.cost_incurred == 200    # 1 investigation * 200

    def test_missed_fraud_is_costly(self):
        """Missing all fraud should result in large missed_loss."""
        y_true = np.array([1, 1, 0, 0])
        y_proba = np.array([0.1, 0.1, 0.1, 0.1])
        result = fraud_business_value(y_true, y_proba, avg_fraud_loss=5000)
        assert result.missed_loss == 10000  # 2 * 5000

    def test_confusion_matrix_sums(self):
        y_true = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
        y_proba = np.array([0.9, 0.8, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.7])
        result = fraud_business_value(y_true, y_proba)
        total = result.tp + result.fp + result.tn + result.fn
        assert total == len(y_true)

    def test_breakdown_has_keys(self):
        y_true = np.array([1, 0])
        y_proba = np.array([0.9, 0.1])
        result = fraud_business_value(y_true, y_proba)
        assert "fraud_caught" in result.breakdown
        assert "fraud_missed" in result.breakdown
        assert "total_investigations" in result.breakdown


# ═══════════════════════════════════════════════════════════════════════════
# THRESHOLD OPTIMIZATION TESTS
# ═══════════════════════════════════════════════════════════════════════════


class TestFindOptimalThreshold:
    """Tests for find_optimal_threshold()."""

    def test_returns_threshold_and_result(self):
        y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
        y_proba = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1, 0.2, 0.1, 0.15, 0.1])
        threshold, result = find_optimal_threshold(y_true, y_proba, "churn")
        assert isinstance(threshold, float)
        assert isinstance(result, BusinessResult)

    def test_threshold_in_valid_range(self):
        y_true = np.array([1, 1, 0, 0, 0])
        y_proba = np.array([0.9, 0.7, 0.3, 0.2, 0.1])
        threshold, _ = find_optimal_threshold(y_true, y_proba, "churn")
        assert 0.0 < threshold < 1.0

    def test_fraud_threshold_optimization(self):
        y_true = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        y_proba = np.array([0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        threshold, result = find_optimal_threshold(y_true, y_proba, "fraud")
        assert result.net_profit > 0

    def test_custom_thresholds(self):
        y_true = np.array([1, 0, 0, 0])
        y_proba = np.array([0.9, 0.1, 0.1, 0.1])
        thresholds = np.array([0.3, 0.5, 0.7])
        threshold, _ = find_optimal_threshold(
            y_true, y_proba, "churn", thresholds=thresholds
        )
        assert threshold in [0.3, 0.5, 0.7]

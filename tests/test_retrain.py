# ============================================================================
# URRIS v3.5 — Tests for Automated Retraining System
# ============================================================================

import json
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from src.models.retrain import (
    should_promote,
    evaluate_triggers,
    log_retrain,
)


# ═══════════════════════════════════════════════════════════════════════════
# PROMOTION LOGIC TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestShouldPromote:

    def test_first_deployment_always_promotes(self):
        new = {"auc_roc": 0.80, "net_profit_optimized": 5000}
        result = should_promote(new, current_metrics=None)
        assert result["promote"] is True
        assert "first" in result["reason"].lower()

    def test_promotes_on_auc_improvement(self):
        new = {"auc_roc": 0.90, "net_profit_optimized": 5000}
        cur = {"auc_roc": 0.85, "net_profit_optimized": 5000}
        result = should_promote(new, cur)
        assert result["promote"] is True
        assert "auc" in result["reason"].lower()

    def test_promotes_on_profit_improvement(self):
        new = {"auc_roc": 0.84, "net_profit_optimized": 8000}
        cur = {"auc_roc": 0.85, "net_profit_optimized": 5000}
        result = should_promote(new, cur)
        assert result["promote"] is True
        assert "profit" in result["reason"].lower()

    def test_rejects_when_no_improvement(self):
        new = {"auc_roc": 0.83, "net_profit_optimized": 4000}
        cur = {"auc_roc": 0.85, "net_profit_optimized": 5000}
        result = should_promote(new, cur)
        assert result["promote"] is False
        assert "no improvement" in result["reason"].lower()

    def test_comparison_dict_present(self):
        new = {"auc_roc": 0.90, "net_profit_optimized": 6000}
        cur = {"auc_roc": 0.85, "net_profit_optimized": 5000}
        result = should_promote(new, cur)
        assert "comparison" in result
        comp = result["comparison"]
        assert "new_auc" in comp
        assert "current_auc" in comp
        assert "auc_delta" in comp
        assert "profit_delta" in comp

    def test_equal_auc_promotes(self):
        """Equal AUC with min_auc_improvement=0 should promote."""
        new = {"auc_roc": 0.85, "net_profit_optimized": 5000}
        cur = {"auc_roc": 0.85, "net_profit_optimized": 5000}
        result = should_promote(new, cur, min_auc_improvement=0.0)
        assert result["promote"] is True

    def test_min_auc_improvement_enforced(self):
        new = {"auc_roc": 0.851, "net_profit_optimized": 5000}
        cur = {"auc_roc": 0.850, "net_profit_optimized": 5000}
        result = should_promote(new, cur, min_auc_improvement=0.01)
        assert result["promote"] is False

    def test_fallback_profit_keys(self):
        """Should handle net_profit_default when net_profit_optimized missing."""
        new = {"auc_roc": 0.83, "net_profit_default": 8000}
        cur = {"auc_roc": 0.85, "net_profit_default": 5000}
        result = should_promote(new, cur)
        assert result["promote"] is True


# ═══════════════════════════════════════════════════════════════════════════
# TRIGGER EVALUATION TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestEvaluateTriggers:

    def test_returns_dict(self):
        result = evaluate_triggers(model_type="churn")
        assert isinstance(result, dict)
        assert "should_retrain" in result
        assert "reasons" in result

    def test_has_trigger_type(self):
        result = evaluate_triggers(model_type="churn")
        assert "trigger_type" in result

    def test_reasons_is_list(self):
        result = evaluate_triggers(model_type="churn")
        assert isinstance(result["reasons"], list)


# ═══════════════════════════════════════════════════════════════════════════
# RETRAIN LOG TESTS
# ═══════════════════════════════════════════════════════════════════════════

class TestLogRetrain:

    def test_creates_log_file(self, tmp_path, monkeypatch):
        log_path = tmp_path / "retrain_log.json"
        monkeypatch.setattr("src.models.retrain.RETRAIN_LOG", log_path)

        log_retrain({"task": "churn", "status": "promoted", "timestamp": "2026-04-22"})

        assert log_path.exists()
        data = json.loads(log_path.read_text())
        assert len(data) == 1
        assert data[0]["task"] == "churn"

    def test_appends_to_existing(self, tmp_path, monkeypatch):
        log_path = tmp_path / "retrain_log.json"
        monkeypatch.setattr("src.models.retrain.RETRAIN_LOG", log_path)

        log_retrain({"task": "churn", "status": "promoted"})
        log_retrain({"task": "fraud", "status": "rejected"})

        data = json.loads(log_path.read_text())
        assert len(data) == 2
        assert data[0]["task"] == "churn"
        assert data[1]["task"] == "fraud"

    def test_handles_corrupted_log(self, tmp_path, monkeypatch):
        log_path = tmp_path / "retrain_log.json"
        log_path.write_text("corrupted{{{")
        monkeypatch.setattr("src.models.retrain.RETRAIN_LOG", log_path)

        log_retrain({"task": "churn", "status": "promoted"})

        data = json.loads(log_path.read_text())
        assert len(data) == 1

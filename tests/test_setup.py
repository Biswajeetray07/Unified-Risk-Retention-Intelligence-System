# ============================================================================
# URRIS v3.5 — Test Suite
# ============================================================================

import pytest


class TestHealthCheck:
    """Smoke tests for project setup."""

    def test_import_src(self):
        """Verify the src package is importable."""
        import src
        assert src.__version__ == "3.5.0"

    def test_import_config(self):
        """Verify config module loads without error."""
        from src.utils.config import get_settings
        settings = get_settings()
        assert settings.postgres_db == "urris"

    def test_import_preprocessing(self):
        """Verify preprocessing module is importable."""
        from src.data.preprocessing import preprocess_churn, preprocess_fraud
        assert callable(preprocess_churn)
        assert callable(preprocess_fraud)

# dashboard/pages/__init__.py
from dashboard.pages.risk_overview import render as render_risk_overview
from dashboard.pages.churn_dashboard import render as render_churn_dashboard

__all__ = ["render_risk_overview", "render_churn_dashboard"]

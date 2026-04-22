# ============================================================================
# URRIS v3.5 — Risk Overview Page
# ============================================================================
# Unified risk snapshot: KPI cards, score histograms, risk heatmap,
# and trend sparklines across both churn and fraud models.
#
# Import: from dashboard.pages.risk_overview import render
# ============================================================================

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


RISK_COLORS = {
    "critical": "#EF4444",
    "high": "#F59E0B",
    "medium": "#3B82F6",
    "low": "#10B981",
}


# ═══════════════════════════════════════════════════════════════════════════
# KPI CARD COMPONENTS
# ═══════════════════════════════════════════════════════════════════════════

def _kpi_card(label: str, value: str, subtitle: str = "",
              color: str = "#3B82F6", icon: str = "📊"):
    """Render a styled KPI card using st.markdown."""
    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, {color}15, {color}08);
        border-left: 4px solid {color};
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 8px;
    ">
        <div style="font-size: 0.85rem; color: #94A3B8; margin-bottom: 4px;">
            {icon} {label}
        </div>
        <div style="font-size: 2rem; font-weight: 700; color: #F1F5F9;
                    line-height: 1.2;">
            {value}
        </div>
        <div style="font-size: 0.8rem; color: #64748B; margin-top: 4px;">
            {subtitle}
        </div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# CHART BUILDERS
# ═══════════════════════════════════════════════════════════════════════════

def _build_dual_histogram(churn_df: pd.DataFrame,
                          fraud_df: pd.DataFrame) -> go.Figure:
    """Side-by-side probability histograms for churn and fraud."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Churn Score Distribution", "Fraud Score Distribution"),
        horizontal_spacing=0.08,
    )

    fig.add_trace(go.Histogram(
        x=churn_df["probability"], nbinsx=30, name="Churn",
        marker_color="#F59E0B", opacity=0.85,
    ), row=1, col=1)

    fig.add_trace(go.Histogram(
        x=fraud_df["probability"], nbinsx=30, name="Fraud",
        marker_color="#EF4444", opacity=0.85,
    ), row=1, col=2)

    # Threshold lines
    for col in [1, 2]:
        threshold = 0.6 if col == 1 else 0.7
        fig.add_vline(
            x=threshold, line_dash="dash", line_color="#F1F5F9",
            annotation_text=f"Threshold ({threshold})",
            annotation_font_color="#F1F5F9",
            row=1, col=col,
        )

    fig.update_layout(
        template="plotly_dark",
        height=380,
        showlegend=False,
        margin=dict(t=50, b=30, l=40, r=20),
    )
    fig.update_xaxes(title_text="Probability", row=1, col=1)
    fig.update_xaxes(title_text="Probability", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)

    return fig


def _build_risk_breakdown(churn_df: pd.DataFrame,
                          fraud_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing risk levels across churn and fraud."""
    order = ["critical", "high", "medium", "low"]
    churn_cts = churn_df["risk_level"].value_counts().reindex(order, fill_value=0)
    fraud_cts = fraud_df["risk_level"].value_counts().reindex(order, fill_value=0)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Churn", x=order, y=churn_cts.values,
        marker_color="#F59E0B", text=churn_cts.values, textposition="auto",
    ))
    fig.add_trace(go.Bar(
        name="Fraud", x=order, y=fraud_cts.values,
        marker_color="#EF4444", text=fraud_cts.values, textposition="auto",
    ))

    fig.update_layout(
        title="Risk Level Comparison: Churn vs Fraud",
        barmode="group",
        template="plotly_dark",
        height=380,
        margin=dict(t=50, b=30),
        xaxis_title="Risk Level",
        yaxis_title="Count",
    )
    return fig


def _build_risk_gauge(score: float, title: str) -> go.Figure:
    """Mini gauge for an aggregate risk score."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score * 100,
        title={"text": title, "font": {"size": 14, "color": "#CBD5E1"}},
        number={"suffix": "%", "font": {"size": 28, "color": "#F1F5F9"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569"},
            "bar": {"color": "#3B82F6", "thickness": 0.7},
            "bgcolor": "#1E293B",
            "steps": [
                {"range": [0, 30], "color": "rgba(16, 185, 129, 0.2)"},
                {"range": [30, 60], "color": "rgba(245, 158, 11, 0.2)"},
                {"range": [60, 80], "color": "rgba(249, 115, 22, 0.2)"},
                {"range": [80, 100], "color": "rgba(239, 68, 68, 0.2)"},
            ],
            "threshold": {
                "line": {"color": "#F1F5F9", "width": 2},
                "thickness": 0.8,
                "value": score * 100,
            },
        },
    ))
    fig.update_layout(
        template="plotly_dark", height=220,
        margin=dict(t=40, b=10, l=20, r=20),
    )
    return fig


def _build_action_summary(churn_df: pd.DataFrame,
                          fraud_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar showing action counts for both models."""
    churn_acts = churn_df["action"].value_counts()
    fraud_acts = fraud_df["action"].value_counts()

    all_actions = sorted(set(churn_acts.index) | set(fraud_acts.index))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Churn Actions",
        y=all_actions,
        x=[churn_acts.get(a, 0) for a in all_actions],
        orientation="h", marker_color="#F59E0B",
    ))
    fig.add_trace(go.Bar(
        name="Fraud Actions",
        y=all_actions,
        x=[fraud_acts.get(a, 0) for a in all_actions],
        orientation="h", marker_color="#EF4444",
    ))

    fig.update_layout(
        title="Actions Triggered",
        barmode="stack",
        template="plotly_dark",
        height=350,
        margin=dict(t=50, b=30, l=150),
        xaxis_title="Count",
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# MAIN RENDER
# ═══════════════════════════════════════════════════════════════════════════

def render(get_churn, get_fraud, demo_data_fn):
    """
    Render the Risk Overview page.

    Args:
        get_churn: Callable that returns churn predictions DataFrame.
        get_fraud: Callable that returns fraud predictions DataFrame.
        demo_data_fn: Callable returning (churn_df, fraud_df) demo data.
    """
    # ── Header ─────────────────────────────────────────────────────────
    st.markdown("""
    <div style="margin-bottom: 1.5rem;">
        <h1 style="margin: 0; font-size: 2rem;">🎯 Risk Overview</h1>
        <p style="color: #94A3B8; margin: 4px 0 0 0; font-size: 0.95rem;">
            Unified risk snapshot across churn retention and fraud prevention
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load data ──────────────────────────────────────────────────────
    churn_df = get_churn()
    fraud_df = get_fraud()
    is_demo = False

    if churn_df.empty and fraud_df.empty:
        churn_df, fraud_df = demo_data_fn()
        is_demo = True
        st.info(
            "📊 **Demo data displayed.** Run the batch pipeline to populate real scores:\n"
            "```\npython -m src.batch.batch_scoring\n```"
        )

    # ── KPI Cards (Row 1) ──────────────────────────────────────────────
    total_customers = len(churn_df)
    high_churn = len(churn_df[churn_df["risk_level"].isin(["critical", "high"])])
    high_fraud = len(fraud_df[fraud_df["risk_level"].isin(["critical", "high"])])
    avg_churn = churn_df["probability"].mean() if not churn_df.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _kpi_card(
            "Total Customers", f"{total_customers:,}",
            subtitle=f"{'Demo' if is_demo else 'From batch pipeline'}",
            color="#3B82F6", icon="👥",
        )
    with k2:
        pct = high_churn / max(total_customers, 1) * 100
        _kpi_card(
            "High-Risk Churn", f"{high_churn:,}",
            subtitle=f"{pct:.1f}% of portfolio",
            color="#F59E0B", icon="⚠️",
        )
    with k3:
        _kpi_card(
            "Fraud Alerts", f"{high_fraud:,}",
            subtitle=f"Critical + high risk transactions",
            color="#EF4444", icon="🚨",
        )
    with k4:
        _kpi_card(
            "Avg Churn Score", f"{avg_churn:.2%}",
            subtitle="Portfolio-wide mean probability",
            color="#10B981", icon="📈",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Risk Gauges (Row 2) ────────────────────────────────────────────
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            _build_risk_gauge(avg_churn, "Portfolio Churn Risk"),
            use_container_width=True,
        )
    with g2:
        avg_fraud = fraud_df["probability"].mean() if not fraud_df.empty else 0
        st.plotly_chart(
            _build_risk_gauge(avg_fraud, "Transaction Fraud Risk"),
            use_container_width=True,
        )

    # ── Score Distributions (Row 3) ────────────────────────────────────
    st.plotly_chart(
        _build_dual_histogram(churn_df, fraud_df),
        use_container_width=True,
    )

    # ── Risk Breakdown + Actions (Row 4) ───────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(
            _build_risk_breakdown(churn_df, fraud_df),
            use_container_width=True,
        )
    with col_b:
        st.plotly_chart(
            _build_action_summary(churn_df, fraud_df),
            use_container_width=True,
        )

    # ── Quick Stats Table (Row 5) ──────────────────────────────────────
    st.subheader("📋 Risk Summary Table")

    summary = pd.DataFrame({
        "Metric": [
            "Total Scored", "Critical Risk", "High Risk",
            "Medium Risk", "Low Risk", "Mean Score",
            "P90 Score", "Actions Triggered",
        ],
        "Churn": [
            f"{len(churn_df):,}",
            f"{len(churn_df[churn_df['risk_level']=='critical']):,}",
            f"{len(churn_df[churn_df['risk_level']=='high']):,}",
            f"{len(churn_df[churn_df['risk_level']=='medium']):,}",
            f"{len(churn_df[churn_df['risk_level']=='low']):,}",
            f"{churn_df['probability'].mean():.4f}",
            f"{churn_df['probability'].quantile(0.9):.4f}",
            f"{len(churn_df[churn_df['action']!='no_action']):,}",
        ],
        "Fraud": [
            f"{len(fraud_df):,}",
            f"{len(fraud_df[fraud_df['risk_level']=='critical']):,}",
            f"{len(fraud_df[fraud_df['risk_level']=='high']):,}",
            f"{len(fraud_df[fraud_df['risk_level']=='medium']):,}",
            f"{len(fraud_df[fraud_df['risk_level']=='low']):,}",
            f"{fraud_df['probability'].mean():.4f}",
            f"{fraud_df['probability'].quantile(0.9):.4f}",
            f"{len(fraud_df[fraud_df['action']!='allow']):,}",
        ],
    })

    st.dataframe(summary, use_container_width=True, hide_index=True)

    # ── Footer ─────────────────────────────────────────────────────────
    st.caption(
        f"Last refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · "
        f"{'Demo data' if is_demo else 'Live data'}"
    )

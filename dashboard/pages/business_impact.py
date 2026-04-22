# ============================================================================
# URRIS v3.5 — Business Impact Page
# ============================================================================
# Revenue saved, fraud prevented, ROI metrics, time-series trends,
# and waterfall cost/benefit breakdown.
#
# Import: from dashboard.pages.business_impact import render
# ============================================================================

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

SAVE_PER_CHURN = 1000
COST_PER_RETENTION = 100
LOSS_PER_FRAUD = 5000
COST_PER_INVESTIGATION = 200


# ═══════════════════════════════════════════════════════════════════════════
# TREND DATA
# ═══════════════════════════════════════════════════════════════════════════

def _generate_trends(n_days: int = 30) -> pd.DataFrame:
    """Generate daily business impact trend data."""
    np.random.seed(42)
    dates = [datetime.now() - timedelta(days=n_days - i) for i in range(n_days)]
    return pd.DataFrame({
        "date": dates,
        "churn_caught": np.random.poisson(12, n_days),
        "retention_actions": np.random.poisson(18, n_days),
        "fraud_blocked": np.random.poisson(4, n_days),
        "fraud_reviewed": np.random.poisson(8, n_days),
    })


# ═══════════════════════════════════════════════════════════════════════════
# CHARTS
# ═══════════════════════════════════════════════════════════════════════════

def _waterfall(rev, cost_r, prev, cost_i) -> go.Figure:
    fig = go.Figure(go.Waterfall(
        orientation="v",
        measure=["relative", "relative", "relative", "relative", "total"],
        x=["Revenue Saved", "Retention Cost", "Fraud Prevented",
           "Investigation Cost", "Net Impact"],
        y=[rev, -cost_r, prev, -cost_i, 0],
        increasing={"marker": {"color": "#10B981"}},
        decreasing={"marker": {"color": "#EF4444"}},
        totals={"marker": {"color": "#3B82F6"}},
        text=[f"${v:+,.0f}" for v in [rev, -cost_r, prev, -cost_i, rev - cost_r + prev - cost_i]],
        textposition="outside",
    ))
    fig.update_layout(title="Cost / Benefit Waterfall", template="plotly_dark",
                      height=400, margin=dict(t=50, b=30))
    return fig


def _trend_lines(trends: pd.DataFrame) -> go.Figure:
    rev = trends["churn_caught"] * SAVE_PER_CHURN
    cost = trends["retention_actions"] * COST_PER_RETENTION
    prev = trends["fraud_blocked"] * LOSS_PER_FRAUD
    inv = (trends["fraud_blocked"] + trends["fraud_reviewed"]) * COST_PER_INVESTIGATION
    net = rev - cost + prev - inv

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=("Daily Net Impact ($)", "Cumulative Impact ($)"),
                        vertical_spacing=0.12)
    fig.add_trace(go.Scatter(
        x=trends["date"], y=net, mode="lines+markers",
        name="Daily Net", line=dict(color="#3B82F6", width=2),
        fill="tozeroy", fillcolor="rgba(59,130,246,0.1)",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=trends["date"], y=net.cumsum(), mode="lines",
        name="Cumulative", line=dict(color="#10B981", width=3),
    ), row=2, col=1)
    fig.update_layout(template="plotly_dark", height=500,
                      margin=dict(t=50, b=30), showlegend=False)
    fig.update_yaxes(title_text="$", row=1, col=1)
    fig.update_yaxes(title_text="$", row=2, col=1)
    return fig


def _breakdown_bars(trends: pd.DataFrame) -> go.Figure:
    rev = (trends["churn_caught"] * SAVE_PER_CHURN).sum()
    cost_r = (trends["retention_actions"] * COST_PER_RETENTION).sum()
    prev = (trends["fraud_blocked"] * LOSS_PER_FRAUD).sum()
    cost_i = ((trends["fraud_blocked"] + trends["fraud_reviewed"]) * COST_PER_INVESTIGATION).sum()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Revenue", x=["Churn", "Fraud"], y=[rev, prev],
        marker_color="#10B981", text=[f"${rev:,.0f}", f"${prev:,.0f}"],
        textposition="auto",
    ))
    fig.add_trace(go.Bar(
        name="Cost", x=["Churn", "Fraud"], y=[cost_r, cost_i],
        marker_color="#EF4444", text=[f"${cost_r:,.0f}", f"${cost_i:,.0f}"],
        textposition="auto",
    ))
    fig.update_layout(title="30-Day Revenue vs Cost", barmode="group",
                      template="plotly_dark", height=360,
                      margin=dict(t=50, b=30), yaxis_title="$",
                      legend=dict(orientation="h", y=1.02, x=0.35))
    return fig


def _roi_gauge(roi: float, title: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=roi,
        title={"text": title, "font": {"size": 14, "color": "#CBD5E1"}},
        number={"suffix": "%", "font": {"size": 28, "color": "#F1F5F9"}},
        gauge={
            "axis": {"range": [0, max(500, roi + 50)]},
            "bar": {"color": "#3B82F6"}, "bgcolor": "#1E293B",
            "steps": [
                {"range": [0, 100], "color": "rgba(239, 68, 68, 0.2)"},
                {"range": [100, 300], "color": "rgba(245, 158, 11, 0.2)"},
                {"range": [300, 500], "color": "rgba(16, 185, 129, 0.2)"},
            ],
        },
    ))
    fig.update_layout(template="plotly_dark", height=220,
                      margin=dict(t=40, b=10, l=20, r=20))
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# MAIN RENDER
# ═══════════════════════════════════════════════════════════════════════════

def render(get_churn, get_fraud, demo_data_fn):
    """Render the Business Impact page."""

    st.markdown("""
    <div style="margin-bottom: 1rem;">
        <h1 style="margin: 0; font-size: 2rem;">💰 Business Impact</h1>
        <p style="color: #94A3B8; margin: 4px 0 0 0;">
            Revenue protection, fraud prevention, and ROI tracking
        </p>
    </div>
    """, unsafe_allow_html=True)

    churn_df = get_churn()
    fraud_df = get_fraud()
    is_demo = False
    if churn_df.empty and fraud_df.empty:
        churn_df, fraud_df = demo_data_fn()
        is_demo = True
        st.info("📊 **Demo data.** Run batch pipeline for real values.")

    # ── Compute totals ─────────────────────────────────────────────────
    tp_churn = len(churn_df[churn_df["risk_level"].isin(["critical", "high"])])
    acts = len(churn_df[churn_df["action"] != "no_action"])
    rev_saved = tp_churn * SAVE_PER_CHURN
    cost_ret = acts * COST_PER_RETENTION
    net_churn = rev_saved - cost_ret

    blocked = len(fraud_df[fraud_df["action"] == "block_transaction"])
    reviewed = len(fraud_df[fraud_df["action"] == "manual_review"])
    loss_prev = blocked * LOSS_PER_FRAUD
    cost_inv = (blocked + reviewed) * COST_PER_INVESTIGATION
    net_fraud = loss_prev - cost_inv

    combined = net_churn + net_fraud
    roi_churn = net_churn / max(cost_ret, 1) * 100
    roi_fraud = net_fraud / max(cost_inv, 1) * 100
    roi_total = combined / max(cost_ret + cost_inv, 1) * 100

    # ── KPIs ───────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Revenue Saved", f"${rev_saved:,.0f}")
    k2.metric("Fraud Prevented", f"${loss_prev:,.0f}")
    k3.metric("Total Net Impact", f"${combined:,.0f}",
              delta=f"ROI {roi_total:.0f}%")
    k4.metric("Total Cost", f"${cost_ret + cost_inv:,.0f}")

    st.divider()

    # ── Churn + Fraud detail rows ──────────────────────────────────────
    st.subheader("📉 Churn Retention")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Saved", f"${rev_saved:,.0f}")
    c2.metric("Cost", f"${cost_ret:,.0f}")
    c3.metric("Net Profit", f"${net_churn:,.0f}")
    c4.metric("ROI", f"{roi_churn:.0f}%")

    st.subheader("🛡️ Fraud Prevention")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Prevented", f"${loss_prev:,.0f}")
    c2.metric("Cost", f"${cost_inv:,.0f}")
    c3.metric("Net Value", f"${net_fraud:,.0f}")
    c4.metric("ROI", f"{roi_fraud:.0f}%")

    st.divider()

    # ── ROI Gauges ─────────────────────────────────────────────────────
    g1, g2, g3 = st.columns(3)
    with g1:
        st.plotly_chart(_roi_gauge(roi_churn, "Churn ROI"), use_container_width=True)
    with g2:
        st.plotly_chart(_roi_gauge(roi_fraud, "Fraud ROI"), use_container_width=True)
    with g3:
        st.plotly_chart(_roi_gauge(roi_total, "Combined ROI"), use_container_width=True)

    # ── Waterfall ──────────────────────────────────────────────────────
    st.plotly_chart(_waterfall(rev_saved, cost_ret, loss_prev, cost_inv),
                    use_container_width=True)

    st.divider()

    # ── Trends ─────────────────────────────────────────────────────────
    st.subheader("📈 30-Day Trend")
    trends = _generate_trends(30)
    st.plotly_chart(_trend_lines(trends), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(_breakdown_bars(trends), use_container_width=True)

    st.caption(f"{'Demo' if is_demo else 'Live'} · "
               f"Updated {datetime.now().strftime('%H:%M:%S')}")

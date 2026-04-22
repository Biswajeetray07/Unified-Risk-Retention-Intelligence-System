# ============================================================================
# URRIS v3.5 — Fraud Dashboard Page
# ============================================================================
# Transaction feed with risk/amount filters, fraud alerts table,
# and amount-vs-score scatter plot.
#
# Import: from dashboard.pages.fraud_dashboard import render
# ============================================================================

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

RISK_COLORS = {
    "critical": "#EF4444", "high": "#F59E0B",
    "medium": "#3B82F6", "low": "#10B981",
}

# ═══════════════════════════════════════════════════════════════════════════
# CHART HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _risk_donut(df: pd.DataFrame) -> go.Figure:
    order = ["critical", "high", "medium", "low"]
    cts = df["risk_level"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(go.Pie(
        labels=cts.index, values=cts.values, hole=0.55,
        marker_colors=[RISK_COLORS[r] for r in cts.index],
        textinfo="label+percent", textposition="outside",
    ))
    fig.update_layout(title="Fraud Risk Distribution", template="plotly_dark",
                      height=340, margin=dict(t=40, b=20), showlegend=False)
    return fig


def _action_bars(df: pd.DataFrame) -> go.Figure:
    cts = df["action"].value_counts().sort_values()
    colors = {
        "block_transaction": "#EF4444", "manual_review": "#F59E0B",
        "flag_monitor": "#3B82F6", "allow": "#10B981",
    }
    fig = go.Figure(go.Bar(
        y=cts.index, x=cts.values, orientation="h",
        marker_color=[colors.get(a, "#64748B") for a in cts.index],
        text=cts.values, textposition="auto",
    ))
    fig.update_layout(title="Actions Triggered", template="plotly_dark",
                      height=340, margin=dict(t=40, b=20, l=150))
    return fig


def _amount_scatter(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        df.head(800), x="amount", y="probability",
        color="risk_level", color_discrete_map=RISK_COLORS,
        size="amount", size_max=18, log_x=True, opacity=0.65,
        hover_data=["transaction_id", "customer_id", "action"],
    )
    fig.add_hline(y=0.7, line_dash="dash", line_color="#F59E0B",
                  annotation_text="Review Threshold")
    fig.add_hline(y=0.9, line_dash="dash", line_color="#EF4444",
                  annotation_text="Block Threshold")
    fig.update_layout(
        title="Transaction Amount vs Fraud Score",
        template="plotly_dark", height=420,
        margin=dict(t=50, b=30),
        xaxis_title="Amount ($, log scale)",
        yaxis_title="Fraud Probability",
    )
    return fig


def _amount_histogram(df: pd.DataFrame) -> go.Figure:
    high_risk = df[df["risk_level"].isin(["critical", "high"])]
    low_risk = df[~df["risk_level"].isin(["critical", "high"])]
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=low_risk["amount"], nbinsx=40, name="Low/Med Risk",
        marker_color="#10B981", opacity=0.6,
    ))
    fig.add_trace(go.Histogram(
        x=high_risk["amount"], nbinsx=40, name="High/Critical Risk",
        marker_color="#EF4444", opacity=0.8,
    ))
    fig.update_layout(
        title="Amount Distribution by Risk",
        barmode="overlay", template="plotly_dark",
        height=320, margin=dict(t=40, b=30),
        xaxis_title="Amount ($)", yaxis_title="Count",
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# MAIN RENDER
# ═══════════════════════════════════════════════════════════════════════════

def render(get_fraud, get_fraud_queue, demo_data_fn):
    """
    Render the Fraud Dashboard page.

    Args:
        get_fraud: Callable returning fraud predictions DataFrame.
        get_fraud_queue: Callable returning fraud queue DataFrame.
        demo_data_fn: Callable returning (churn_df, fraud_df) tuple.
    """

    st.markdown("""
    <div style="margin-bottom: 1rem;">
        <h1 style="margin: 0; font-size: 2rem;">🛡️ Fraud Dashboard</h1>
        <p style="color: #94A3B8; margin: 4px 0 0 0;">
            Transaction monitoring — filter, investigate, act
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load data ──────────────────────────────────────────────────────
    fraud_df = get_fraud()
    queue_df = get_fraud_queue()
    is_demo = False

    if fraud_df.empty:
        _, fraud_df = demo_data_fn()
        queue_df = fraud_df[fraud_df["risk_level"].isin(["critical", "high"])].copy()
        is_demo = True
        st.info("📊 **Demo data.** Run `python -m src.batch.batch_scoring` for real scores.")

    has_amount = "amount" in fraud_df.columns

    # ── KPIs ───────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Transactions Scored", f"{len(fraud_df):,}")
    blocked = len(fraud_df[fraud_df["action"] == "block_transaction"])
    k2.metric("Blocked", f"{blocked:,}",
              delta=f"{blocked/max(len(fraud_df),1)*100:.2f}%", delta_color="inverse")
    k3.metric("Review Queue", f"{len(queue_df):,}")
    if has_amount:
        flagged_amt = fraud_df.loc[
            fraud_df["risk_level"].isin(["critical", "high"]), "amount"
        ].sum()
        k4.metric("Flagged Amount", f"${flagged_amt:,.0f}")
    else:
        hi = len(fraud_df[fraud_df["risk_level"].isin(["critical", "high"])])
        k4.metric("High Risk", f"{hi:,}")

    st.divider()

    # ── Charts Row ─────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(_risk_donut(fraud_df), use_container_width=True)
    with col_b:
        st.plotly_chart(_action_bars(fraud_df), use_container_width=True)

    # ── Amount scatter + histogram ─────────────────────────────────────
    if has_amount:
        st.plotly_chart(_amount_scatter(fraud_df), use_container_width=True)

        st.plotly_chart(_amount_histogram(fraud_df), use_container_width=True)

    st.divider()

    # ── Filterable Transaction Feed ────────────────────────────────────
    st.subheader("📋 Transaction Feed")

    f1, f2, f3 = st.columns(3)
    with f1:
        risk_filter = st.multiselect(
            "Risk Level", ["critical", "high", "medium", "low"],
            default=["critical", "high", "medium", "low"],
            key="fraud_risk_filter",
        )
    with f2:
        action_filter = st.multiselect(
            "Action", sorted(fraud_df["action"].unique()),
            default=sorted(fraud_df["action"].unique()),
            key="fraud_action_filter",
        )
    with f3:
        if has_amount:
            min_amt, max_amt = float(fraud_df["amount"].min()), float(fraud_df["amount"].max())
            amt_range = st.slider(
                "Amount Range ($)",
                min_value=min_amt, max_value=max_amt,
                value=(min_amt, max_amt),
                key="fraud_amt_filter",
            )
        else:
            amt_range = None

    # Apply filters
    filtered = fraud_df[
        (fraud_df["risk_level"].isin(risk_filter))
        & (fraud_df["action"].isin(action_filter))
    ]
    if amt_range and has_amount:
        filtered = filtered[
            (filtered["amount"] >= amt_range[0])
            & (filtered["amount"] <= amt_range[1])
        ]

    filtered = filtered.sort_values("probability", ascending=False)
    st.caption(f"Showing {len(filtered):,} of {len(fraud_df):,} transactions")

    display_cols = [c for c in
                    ["transaction_id", "customer_id", "amount", "probability",
                     "risk_level", "action", "priority"]
                    if c in filtered.columns]

    def _style_risk(val):
        return f"color: {RISK_COLORS.get(val, '#FFF')}"

    styled = (
        filtered[display_cols].head(100).style
        .applymap(_style_risk, subset=["risk_level"] if "risk_level" in display_cols else [])
        .format({
            "probability": "{:.4f}",
            **({"amount": "${:,.2f}"} if "amount" in display_cols else {}),
        })
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.divider()

    # ── Fraud Alerts Table ─────────────────────────────────────────────
    st.subheader("🚨 Fraud Alerts — Investigation Queue")

    if not queue_df.empty:
        q_cols = [c for c in
                  ["transaction_id", "customer_id", "amount", "probability",
                   "action", "priority", "reason"]
                  if c in queue_df.columns]
        st.dataframe(
            queue_df[q_cols].head(30),
            use_container_width=True, hide_index=True,
        )
    else:
        st.success("✅ No pending fraud investigations.")

    st.caption(
        f"{'Demo data' if is_demo else 'Live data'} · "
        f"Updated {datetime.now().strftime('%H:%M:%S')}"
    )

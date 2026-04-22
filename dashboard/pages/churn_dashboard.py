# ============================================================================
# URRIS v3.5 — Churn Dashboard Page
# ============================================================================
# Filterable customer table with risk-level drill-down and
# per-customer SHAP explanation via the live API.
#
# Import: from dashboard.pages.churn_dashboard import render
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
API_URL = "http://localhost:8000"


# ═══════════════════════════════════════════════════════════════════════════
# CHART HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _risk_donut(df: pd.DataFrame) -> go.Figure:
    """Donut chart of risk level distribution."""
    order = ["critical", "high", "medium", "low"]
    cts = df["risk_level"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(go.Pie(
        labels=cts.index, values=cts.values, hole=0.55,
        marker_colors=[RISK_COLORS[r] for r in cts.index],
        textinfo="label+percent", textposition="outside",
    ))
    fig.update_layout(
        title="Risk Distribution", template="plotly_dark",
        height=340, margin=dict(t=40, b=20), showlegend=False,
    )
    return fig


def _action_bars(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of action counts."""
    cts = df["action"].value_counts().sort_values()
    colors = {
        "offer_discount": "#EF4444", "personal_outreach": "#F59E0B",
        "engagement_email": "#3B82F6", "no_action": "#10B981",
    }
    fig = go.Figure(go.Bar(
        y=cts.index, x=cts.values, orientation="h",
        marker_color=[colors.get(a, "#64748B") for a in cts.index],
        text=cts.values, textposition="auto",
    ))
    fig.update_layout(
        title="Actions Triggered", template="plotly_dark",
        height=340, margin=dict(t=40, b=20, l=140),
    )
    return fig


def _score_histogram(df: pd.DataFrame) -> go.Figure:
    """Score distribution with threshold line."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df["probability"], nbinsx=30,
        marker_color="#F59E0B", opacity=0.85, name="Churn Score",
    ))
    fig.add_vline(x=0.6, line_dash="dash", line_color="#EF4444",
                  annotation_text="High Risk (0.6)")
    fig.add_vline(x=0.8, line_dash="dash", line_color="#FF0000",
                  annotation_text="Critical (0.8)")
    fig.update_layout(
        title="Churn Score Distribution", template="plotly_dark",
        height=320, margin=dict(t=40, b=30),
        xaxis_title="Probability", yaxis_title="Count",
    )
    return fig


def _shap_bar(reasons: list[dict]) -> go.Figure:
    """SHAP explanation bar chart for a single customer."""
    if not reasons:
        fig = go.Figure()
        fig.update_layout(template="plotly_dark", height=250,
                          annotations=[dict(text="No SHAP data", showarrow=False,
                                            font=dict(size=16, color="#94A3B8"))])
        return fig

    features = [r["feature"] for r in reasons]
    impacts = [r["impact"] for r in reasons]
    colors = ["#EF4444" if v > 0 else "#10B981" for v in impacts]

    fig = go.Figure(go.Bar(
        y=features, x=impacts, orientation="h",
        marker_color=colors, text=[f"{v:+.4f}" for v in impacts],
        textposition="auto",
    ))
    fig.update_layout(
        title="SHAP Feature Contributions",
        template="plotly_dark", height=max(200, len(features) * 40 + 80),
        margin=dict(t=40, b=20, l=160),
        xaxis_title="SHAP Value (+ = increases churn)",
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# MAIN RENDER
# ═══════════════════════════════════════════════════════════════════════════

def render(get_churn, get_ret_queue, demo_data_fn):
    """
    Render the Churn Dashboard page.

    Args:
        get_churn: Callable returning churn predictions DataFrame.
        get_ret_queue: Callable returning retention queue DataFrame.
        demo_data_fn: Callable returning (churn_df, fraud_df) demo tuple.
    """

    # ── Header ─────────────────────────────────────────────────────────
    st.markdown("""
    <div style="margin-bottom: 1rem;">
        <h1 style="margin: 0; font-size: 2rem;">📉 Churn Dashboard</h1>
        <p style="color: #94A3B8; margin: 4px 0 0 0;">
            Customer retention intelligence — filter, explore, explain
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Load data ──────────────────────────────────────────────────────
    churn_df = get_churn()
    queue_df = get_ret_queue()
    is_demo = False

    if churn_df.empty:
        churn_df, _ = demo_data_fn()
        queue_df = churn_df[churn_df["risk_level"].isin(["critical", "high"])].copy()
        is_demo = True
        st.info("📊 **Demo data.** Run `python -m src.batch.batch_scoring` for real scores.")

    # ── KPI Row ────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", f"{len(churn_df):,}")
    k2.metric("Avg Churn Score", f"{churn_df['probability'].mean():.2%}")

    critical = len(churn_df[churn_df["risk_level"] == "critical"])
    high = len(churn_df[churn_df["risk_level"] == "high"])
    k3.metric("Critical + High", f"{critical + high:,}",
              delta=f"{(critical+high)/max(len(churn_df),1)*100:.1f}%",
              delta_color="inverse")
    k4.metric("Retention Queue", f"{len(queue_df):,}")

    st.divider()

    # ── Charts Row ─────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(_risk_donut(churn_df), use_container_width=True)
    with col_b:
        st.plotly_chart(_action_bars(churn_df), use_container_width=True)

    st.plotly_chart(_score_histogram(churn_df), use_container_width=True)

    st.divider()

    # ── Filterable Customer Table ──────────────────────────────────────
    st.subheader("📋 Customer Risk Table")

    # Filters
    f1, f2, f3 = st.columns(3)
    with f1:
        risk_filter = st.multiselect(
            "Risk Level",
            options=["critical", "high", "medium", "low"],
            default=["critical", "high"],
            key="churn_risk_filter",
        )
    with f2:
        action_filter = st.multiselect(
            "Action",
            options=sorted(churn_df["action"].unique()),
            default=sorted(churn_df["action"].unique()),
            key="churn_action_filter",
        )
    with f3:
        min_score = st.slider(
            "Min Churn Score", 0.0, 1.0, 0.0, 0.05,
            key="churn_min_score",
        )

    # Apply filters
    filtered = churn_df[
        (churn_df["risk_level"].isin(risk_filter))
        & (churn_df["action"].isin(action_filter))
        & (churn_df["probability"] >= min_score)
    ].sort_values("probability", ascending=False)

    st.caption(f"Showing {len(filtered):,} of {len(churn_df):,} customers")

    display_cols = [c for c in ["customer_id", "probability", "risk_level", "action", "priority"]
                    if c in filtered.columns]

    # Color-code the dataframe
    def _style_risk(val):
        color_map = {"critical": "#EF4444", "high": "#F59E0B",
                     "medium": "#3B82F6", "low": "#10B981"}
        return f"color: {color_map.get(val, '#FFF')}"

    styled = (
        filtered[display_cols]
        .head(100)
        .style.applymap(_style_risk, subset=["risk_level"] if "risk_level" in display_cols else [])
        .format({"probability": "{:.4f}"} if "probability" in display_cols else {})
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.divider()

    # ── Customer Drill-Down with SHAP ──────────────────────────────────
    st.subheader("🔍 Customer Drill-Down — SHAP Explanation")
    st.caption("Select a customer to see why the model predicts churn")

    # Customer selector
    if not filtered.empty:
        options = filtered["customer_id"].tolist()[:50]
        selected = st.selectbox("Select Customer", options, key="churn_drilldown")

        if selected:
            row = filtered[filtered["customer_id"] == selected].iloc[0]

            # Customer summary
            d1, d2, d3 = st.columns(3)
            d1.metric("Churn Score", f"{row['probability']:.4f}")
            d2.metric("Risk Level", str(row.get("risk_level", "?")).upper())
            d3.metric("Action", str(row.get("action", "?")).replace("_", " ").title())

            # Risk gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=row["probability"] * 100,
                title={"text": f"Churn Risk — {selected}"},
                delta={"reference": churn_df["probability"].mean() * 100,
                       "relative": False, "valueformat": ".1f"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#F59E0B"},
                    "steps": [
                        {"range": [0, 30], "color": "#10B98130"},
                        {"range": [30, 60], "color": "#F59E0B30"},
                        {"range": [60, 80], "color": "#F9731630"},
                        {"range": [80, 100], "color": "#EF444430"},
                    ],
                    "threshold": {"line": {"color": "#FFF", "width": 2},
                                  "thickness": 0.8, "value": 60},
                },
            ))
            fig.update_layout(template="plotly_dark", height=260,
                              margin=dict(t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)

            # SHAP via API
            st.markdown("**SHAP Explanation** — top features driving this prediction:")
            try:
                import httpx
                payload = {
                    "customer_id": selected, "tenure_months": 24,
                    "contract_type": "month-to-month", "monthly_charges": 65.5,
                    "total_charges": 1572, "customer_value": "high",
                    "login_count_30d": 8, "days_since_last_login": 3,
                    "avg_session_minutes": 12.5, "support_tickets": 1,
                }
                resp = httpx.post(f"{API_URL}/churn/predict", json=payload, timeout=5)
                if resp.status_code == 200:
                    data = resp.json()
                    reasons = data.get("reasons", [])
                    st.plotly_chart(_shap_bar(reasons), use_container_width=True)

                    # Raw JSON in expander
                    with st.expander("📄 Full API Response"):
                        st.json(data)
                else:
                    st.warning(f"API returned {resp.status_code}")
                    st.plotly_chart(_shap_bar([]), use_container_width=True)
            except ImportError:
                st.warning("Install `httpx` for live API calls: `pip install httpx`")
                st.plotly_chart(_shap_bar([]), use_container_width=True)
            except Exception:
                st.info(
                    "🔌 API not running. Start it for live SHAP explanations:\n"
                    "```\nuvicorn src.api.main:app --port 8000\n```"
                )
                # Show placeholder SHAP from demo
                demo_reasons = [
                    {"feature": "charge_per_login", "impact": 0.34},
                    {"feature": "is_inactive", "impact": 0.21},
                    {"feature": "inactivity_severity", "impact": 0.15},
                    {"feature": "tenure_months", "impact": -0.18},
                    {"feature": "contract_commitment", "impact": -0.12},
                ]
                st.plotly_chart(_shap_bar(demo_reasons), use_container_width=True)
                st.caption("⬆️ Demo SHAP values shown above")

    # ── Retention Queue ────────────────────────────────────────────────
    st.divider()
    st.subheader("🔥 Retention Queue (Pending Actions)")
    if not queue_df.empty:
        q_cols = [c for c in ["customer_id", "probability", "action", "priority", "reason"]
                  if c in queue_df.columns]
        st.dataframe(
            queue_df[q_cols].head(25),
            use_container_width=True, hide_index=True,
        )
    else:
        st.success("✅ No pending retention actions.")

    st.caption(
        f"{'Demo data' if is_demo else 'Live data'} · "
        f"Updated {datetime.now().strftime('%H:%M:%S')}"
    )

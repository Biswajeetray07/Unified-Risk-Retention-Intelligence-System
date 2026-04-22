# ============================================================================
# URRIS v3.5 — Model Comparison Page
# ============================================================================
# Side-by-side Kaggle vs Synthetic model metrics: AUC, precision, recall,
# F1, and business profit. Grouped bar charts + summary table.
#
# Import: from dashboard.pages.model_comparison import render
# ============================================================================

from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADER
# ═══════════════════════════════════════════════════════════════════════════

def _load_comparison() -> dict:
    """
    Load model comparison results from disk or return demo values.

    Looks for evaluation JSON first; falls back to realistic demo metrics.
    """
    # Try loading saved results
    eval_path = PROJECT_ROOT / "models" / "evaluation_results.json"
    if eval_path.exists():
        import json
        with open(eval_path) as f:
            return json.load(f)

    # Demo metrics (realistic values matching URRIS architecture)
    return {
        "churn": {
            "kaggle": {
                "auc": 0.891, "precision": 0.823, "recall": 0.786,
                "f1": 0.804, "accuracy": 0.856,
                "business_profit": 68500, "saved_revenue": 89000,
                "retention_cost": 20500,
            },
            "synthetic": {
                "auc": 0.847, "precision": 0.791, "recall": 0.752,
                "f1": 0.771, "accuracy": 0.831,
                "business_profit": 54200, "saved_revenue": 72000,
                "retention_cost": 17800,
            },
        },
        "fraud": {
            "kaggle": {
                "auc": 0.963, "precision": 0.912, "recall": 0.874,
                "f1": 0.893, "accuracy": 0.978,
                "business_profit": 245000, "prevented_loss": 285000,
                "investigation_cost": 40000,
            },
            "synthetic": {
                "auc": 0.934, "precision": 0.878, "recall": 0.841,
                "f1": 0.859, "accuracy": 0.965,
                "business_profit": 198000, "prevented_loss": 240000,
                "investigation_cost": 42000,
            },
        },
    }


# ═══════════════════════════════════════════════════════════════════════════
# CHART BUILDERS
# ═══════════════════════════════════════════════════════════════════════════

def _metric_bars(kaggle: dict, synthetic: dict, title: str) -> go.Figure:
    """Grouped bar chart: Kaggle vs Synthetic on ML metrics."""
    metrics = ["auc", "precision", "recall", "f1", "accuracy"]
    labels = ["AUC-ROC", "Precision", "Recall", "F1 Score", "Accuracy"]
    k_vals = [kaggle.get(m, 0) for m in metrics]
    s_vals = [synthetic.get(m, 0) for m in metrics]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Kaggle Model", x=labels, y=k_vals,
        marker_color="#3B82F6", text=[f"{v:.3f}" for v in k_vals],
        textposition="auto",
    ))
    fig.add_trace(go.Bar(
        name="Synthetic Model", x=labels, y=s_vals,
        marker_color="#F59E0B", text=[f"{v:.3f}" for v in s_vals],
        textposition="auto",
    ))
    fig.update_layout(
        title=title, barmode="group", template="plotly_dark",
        height=380, margin=dict(t=50, b=30),
        yaxis=dict(range=[0, 1.05], title="Score"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.3),
    )
    return fig


def _profit_bars(data: dict) -> go.Figure:
    """Grouped bar chart: business profit comparison across both models."""
    models = ["Kaggle", "Synthetic"]

    churn_k = data["churn"]["kaggle"].get("business_profit", 0)
    churn_s = data["churn"]["synthetic"].get("business_profit", 0)
    fraud_k = data["fraud"]["kaggle"].get("business_profit", 0)
    fraud_s = data["fraud"]["synthetic"].get("business_profit", 0)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Churn Profit", x=models, y=[churn_k, churn_s],
        marker_color="#F59E0B",
        text=[f"${v:,.0f}" for v in [churn_k, churn_s]],
        textposition="auto",
    ))
    fig.add_trace(go.Bar(
        name="Fraud Profit", x=models, y=[fraud_k, fraud_s],
        marker_color="#EF4444",
        text=[f"${v:,.0f}" for v in [fraud_k, fraud_s]],
        textposition="auto",
    ))
    fig.update_layout(
        title="Business Profit: Kaggle vs Synthetic",
        barmode="group", template="plotly_dark",
        height=380, margin=dict(t=50, b=30),
        yaxis_title="Profit ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.3),
    )
    return fig


def _delta_radar(kaggle: dict, synthetic: dict, title: str) -> go.Figure:
    """Radar chart overlaying both models on key metrics."""
    metrics = ["auc", "precision", "recall", "f1", "accuracy"]
    labels = ["AUC", "Precision", "Recall", "F1", "Accuracy"]

    k_vals = [kaggle.get(m, 0) for m in metrics]
    s_vals = [synthetic.get(m, 0) for m in metrics]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=k_vals + [k_vals[0]], theta=labels + [labels[0]],
        fill="toself", name="Kaggle", fillcolor="rgba(59,130,246,0.15)",
        line_color="#3B82F6",
    ))
    fig.add_trace(go.Scatterpolar(
        r=s_vals + [s_vals[0]], theta=labels + [labels[0]],
        fill="toself", name="Synthetic", fillcolor="rgba(245,158,11,0.15)",
        line_color="#F59E0B",
    ))
    fig.update_layout(
        title=title, template="plotly_dark", height=380,
        margin=dict(t=50, b=30),
        polar=dict(radialaxis=dict(range=[0.6, 1.0], tickfont=dict(size=10))),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.3),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# MAIN RENDER
# ═══════════════════════════════════════════════════════════════════════════

def render():
    """Render the Model Comparison page."""

    st.markdown("""
    <div style="margin-bottom: 1rem;">
        <h1 style="margin: 0; font-size: 2rem;">🔬 Model Comparison</h1>
        <p style="color: #94A3B8; margin: 4px 0 0 0;">
            Kaggle-trained vs Synthetic-trained model performance
        </p>
    </div>
    """, unsafe_allow_html=True)

    data = _load_comparison()
    is_demo = not (PROJECT_ROOT / "models" / "evaluation_results.json").exists()
    if is_demo:
        st.info("📊 **Demo metrics shown.** Save evaluation results to "
                "`models/evaluation_results.json` for real data.")

    # ── Winner KPIs ────────────────────────────────────────────────────
    churn_k_auc = data["churn"]["kaggle"]["auc"]
    churn_s_auc = data["churn"]["synthetic"]["auc"]
    fraud_k_auc = data["fraud"]["kaggle"]["auc"]
    fraud_s_auc = data["fraud"]["synthetic"]["auc"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Churn AUC (Kaggle)", f"{churn_k_auc:.3f}",
              delta=f"{(churn_k_auc - churn_s_auc):+.3f} vs Synthetic")
    k2.metric("Churn AUC (Synthetic)", f"{churn_s_auc:.3f}")
    k3.metric("Fraud AUC (Kaggle)", f"{fraud_k_auc:.3f}",
              delta=f"{(fraud_k_auc - fraud_s_auc):+.3f} vs Synthetic")
    k4.metric("Fraud AUC (Synthetic)", f"{fraud_s_auc:.3f}")

    st.divider()

    # ── Churn Model Comparison ─────────────────────────────────────────
    st.subheader("📉 Churn Model Comparison")
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(
            _metric_bars(data["churn"]["kaggle"], data["churn"]["synthetic"],
                         "Churn: ML Metrics"),
            use_container_width=True,
        )
    with col_b:
        st.plotly_chart(
            _delta_radar(data["churn"]["kaggle"], data["churn"]["synthetic"],
                         "Churn: Radar Overlay"),
            use_container_width=True,
        )

    # ── Fraud Model Comparison ─────────────────────────────────────────
    st.subheader("🛡️ Fraud Model Comparison")
    col_c, col_d = st.columns(2)
    with col_c:
        st.plotly_chart(
            _metric_bars(data["fraud"]["kaggle"], data["fraud"]["synthetic"],
                         "Fraud: ML Metrics"),
            use_container_width=True,
        )
    with col_d:
        st.plotly_chart(
            _delta_radar(data["fraud"]["kaggle"], data["fraud"]["synthetic"],
                         "Fraud: Radar Overlay"),
            use_container_width=True,
        )

    st.divider()

    # ── Business Profit Comparison ─────────────────────────────────────
    st.subheader("💰 Business Profit Comparison")
    st.plotly_chart(_profit_bars(data), use_container_width=True)

    # ── Summary Table ──────────────────────────────────────────────────
    st.subheader("📋 Full Metrics Table")

    rows = []
    for model_type in ["churn", "fraud"]:
        for source in ["kaggle", "synthetic"]:
            d = data[model_type][source]
            rows.append({
                "Model": f"{model_type.title()} ({source.title()})",
                "AUC": f"{d.get('auc', 0):.3f}",
                "Precision": f"{d.get('precision', 0):.3f}",
                "Recall": f"{d.get('recall', 0):.3f}",
                "F1": f"{d.get('f1', 0):.3f}",
                "Accuracy": f"{d.get('accuracy', 0):.3f}",
                "Business Profit": f"${d.get('business_profit', 0):,.0f}",
            })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Recommendation ─────────────────────────────────────────────────
    st.divider()
    churn_best = "Kaggle" if churn_k_auc >= churn_s_auc else "Synthetic"
    fraud_best = "Kaggle" if fraud_k_auc >= fraud_s_auc else "Synthetic"

    st.markdown(f"""
    ### 🏆 Recommendation
    | Task | Best Model | AUC |
    |------|-----------|-----|
    | Churn Prediction | **{churn_best}** | {max(churn_k_auc, churn_s_auc):.3f} |
    | Fraud Detection | **{fraud_best}** | {max(fraud_k_auc, fraud_s_auc):.3f} |
    """)

    st.caption(f"{'Demo metrics' if is_demo else 'Saved results'} · "
               f"Updated {datetime.now().strftime('%H:%M:%S')}")

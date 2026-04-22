# ============================================================================
# URRIS v3.5 — Streamlit Dashboard
# ============================================================================
# Run: poetry run streamlit run dashboard/app.py
# ============================================================================

import sqlite3
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_DB = PROJECT_ROOT / "data" / "batch_results.db"
LOG_DB = PROJECT_ROOT / "data" / "prediction_logs.db"
API_URL = "http://localhost:8000"

RISK_COLORS = {
    "critical": "#EF4444", "high": "#F59E0B",
    "medium": "#3B82F6", "low": "#10B981",
}

# ═══════════════════════════════════════════════════════════════════════════
# DATA LAYER
# ═══════════════════════════════════════════════════════════════════════════

def _q(db: str, sql: str) -> pd.DataFrame:
    try:
        with sqlite3.connect(db) as conn:
            return pd.read_sql_query(sql, conn)
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=30)
def get_churn():
    return _q(str(BATCH_DB), "SELECT * FROM churn_predictions ORDER BY scored_at DESC LIMIT 5000")

@st.cache_data(ttl=30)
def get_fraud():
    return _q(str(BATCH_DB), "SELECT * FROM fraud_predictions ORDER BY scored_at DESC LIMIT 5000")

@st.cache_data(ttl=30)
def get_ret_queue():
    return _q(str(BATCH_DB), "SELECT * FROM retention_queue WHERE status='pending' ORDER BY priority")

@st.cache_data(ttl=30)
def get_fraud_queue():
    return _q(str(BATCH_DB), "SELECT * FROM fraud_queue WHERE status='pending' ORDER BY priority")

@st.cache_data(ttl=30)
def get_runs():
    return _q(str(BATCH_DB), "SELECT * FROM batch_runs ORDER BY started_at DESC LIMIT 50")

@st.cache_data(ttl=30)
def get_logs():
    return _q(str(LOG_DB), "SELECT * FROM prediction_logs ORDER BY timestamp DESC LIMIT 1000")

def demo_data():
    np.random.seed(42)
    n = 500
    churn = pd.DataFrame({
        "customer_id": [f"cust_{i:04d}" for i in range(n)],
        "probability": np.clip(np.random.beta(2, 5, n), 0, 1),
        "risk_level": np.random.choice(
            ["critical","high","medium","low"], n, p=[.05,.15,.3,.5]),
        "action": np.random.choice(
            ["offer_discount","personal_outreach","engagement_email","no_action"],
            n, p=[.05,.1,.25,.6]),
        "priority": np.random.choice([1,2,3,4], n, p=[.05,.1,.25,.6]),
    })
    fraud = pd.DataFrame({
        "transaction_id": [f"txn_{i:06d}" for i in range(n*2)],
        "customer_id": [f"cust_{i%n:04d}" for i in range(n*2)],
        "amount": np.random.lognormal(4, 1.5, n*2).round(2),
        "probability": np.clip(np.random.beta(1, 20, n*2), 0, 1),
        "risk_level": np.random.choice(
            ["critical","high","medium","low"], n*2, p=[.02,.08,.2,.7]),
        "action": np.random.choice(
            ["block_transaction","manual_review","flag_monitor","allow"],
            n*2, p=[.02,.08,.2,.7]),
        "priority": np.random.choice([1,2,3,4], n*2, p=[.02,.08,.2,.7]),
    })
    return churn, fraud

# ═══════════════════════════════════════════════════════════════════════════
# CHART HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def chart_risk_bars(df, title):
    order = ["critical","high","medium","low"]
    cts = df["risk_level"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(go.Bar(
        x=cts.index, y=cts.values, text=cts.values, textposition="auto",
        marker_color=[RISK_COLORS[r] for r in cts.index]))
    fig.update_layout(title=title, template="plotly_dark",
                      height=340, margin=dict(t=40,b=30))
    return fig

def chart_hist(df, title, color="#3B82F6"):
    fig = px.histogram(df, x="probability", nbins=30,
                       color_discrete_sequence=[color])
    fig.update_layout(title=title, template="plotly_dark",
                      height=340, margin=dict(t=40,b=30))
    return fig

def chart_pie(df, title):
    cts = df["action"].value_counts()
    fig = px.pie(values=cts.values, names=cts.index, title=title,
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(template="plotly_dark", height=340,
                      margin=dict(t=40,b=30))
    return fig

# ═══════════════════════════════════════════════════════════════════════════
# PAGES
# ═══════════════════════════════════════════════════════════════════════════

def page_overview():
    from dashboard.pages.risk_overview import render as render_risk_overview
    render_risk_overview(get_churn, get_fraud, demo_data)

def page_churn():
    from dashboard.pages.churn_dashboard import render as render_churn
    render_churn(get_churn, get_ret_queue, demo_data)

def page_fraud():
    from dashboard.pages.fraud_dashboard import render as render_fraud
    render_fraud(get_fraud, get_fraud_queue, demo_data)

def page_health():
    st.header("🏥 Model Health")
    runs = get_runs(); logs = get_logs()
    if runs.empty and logs.empty:
        st.info("No data yet. Run batch or API first.")
        st.code("python -m src.batch.batch_scoring\nuvicorn src.api.main:app --port 8000")
        return
    if not runs.empty:
        st.subheader("📋 Batch Runs")
        cols = [c for c in ["batch_id","job_type","records_scored","high_risk_count",
                "queue_count","duration_seconds","started_at"] if c in runs.columns]
        st.dataframe(runs[cols], use_container_width=True, hide_index=True)
        a,b = st.columns(2)
        cr = runs[runs["job_type"]=="churn"]
        if not cr.empty:
            fig = px.bar(cr, x="batch_id", y="records_scored", title="Churn Batches",
                         color_discrete_sequence=["#F59E0B"])
            fig.update_layout(template="plotly_dark", height=300, margin=dict(t=40,b=30))
            a.plotly_chart(fig, use_container_width=True)
        frd = runs[runs["job_type"]=="fraud"]
        if not frd.empty:
            fig = px.bar(frd, x="batch_id", y="records_scored", title="Fraud Batches",
                         color_discrete_sequence=["#EF4444"])
            fig.update_layout(template="plotly_dark", height=300, margin=dict(t=40,b=30))
            b.plotly_chart(fig, use_container_width=True)
    if not logs.empty:
        st.subheader("📡 API Logs")
        c1,c2 = st.columns(2)
        c1.metric("Total Predictions", f"{len(logs):,}")
        cl = len(logs[logs["model_type"]=="churn"])
        fl = len(logs[logs["model_type"]=="fraud"])
        c2.metric("Churn / Fraud", f"{cl} / {fl}")
        st.dataframe(logs.head(20), use_container_width=True, hide_index=True)

def page_impact():
    from dashboard.pages.business_impact import render as render_impact
    render_impact(get_churn, get_fraud, demo_data)

def page_comparison():
    from dashboard.pages.model_comparison import render as render_comp
    render_comp()

def page_customer():
    st.header("🔍 Customer Intelligence")
    ch = get_churn()
    if ch.empty:
        ch, _ = demo_data()
        st.info("📊 Demo data.")
    cid = st.text_input("Customer ID", value=ch["customer_id"].iloc[0] if not ch.empty else "")
    if cid and not ch.empty:
        m = ch[ch["customer_id"]==cid]
        if m.empty:
            st.warning(f"Not found. Try: {ch['customer_id'].iloc[0]}")
            return
        r = m.iloc[0]
        st.subheader(f"Customer: {cid}")
        c1,c2,c3 = st.columns(3)
        c1.metric("Churn Score", f"{r['probability']:.2%}")
        c2.metric("Risk Level", str(r.get('risk_level','?')).upper())
        c3.metric("Action", str(r.get('action','?')).replace('_',' ').title())
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=r["probability"]*100,
            title={"text":"Churn Risk"},
            gauge={"axis":{"range":[0,100]},"bar":{"color":"#3B82F6"},
                   "steps":[
                       {"range":[0,30],"color":"#10B981"},
                       {"range":[30,60],"color":"#F59E0B"},
                       {"range":[60,80],"color":"#F97316"},
                       {"range":[80,100],"color":"#EF4444"}]}))
        fig.update_layout(template="plotly_dark", height=280, margin=dict(t=40,b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("🔮 Live API Prediction")
        if st.button("Score via API"):
            try:
                import httpx
                payload = {"customer_id":cid,"tenure_months":24,
                    "contract_type":"month-to-month","monthly_charges":65.5,
                    "total_charges":1572,"customer_value":"high",
                    "login_count_30d":8,"days_since_last_login":3,
                    "avg_session_minutes":12.5,"support_tickets":1}
                resp = httpx.post(f"{API_URL}/churn/predict", json=payload, timeout=30)
                st.json(resp.json()) if resp.status_code==200 else st.error(resp.text)
            except Exception as e:
                st.warning(f"API unavailable: {e}")

# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(page_title="URRIS Dashboard", page_icon="🎯",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown("""<style>
        .block-container{padding-top:1.5rem}
        [data-testid="stMetricValue"]{font-size:1.4rem}
    </style>""", unsafe_allow_html=True)
    with st.sidebar:
        st.title("🎯 URRIS v3.5")
        st.caption("Unified Risk & Retention\nIntelligence System")
        st.divider()
        page = st.radio("Navigation", [
            "🎯 Risk Overview", "📉 Churn Dashboard", "🛡️ Fraud Dashboard",
            "🏥 Model Health", "💰 Business Impact", "🔬 Model Comparison",
            "🔍 Customer Intelligence",
        ], label_visibility="collapsed")
        st.divider()
        if st.button("🔄 Refresh", use_container_width=True):
            st.cache_data.clear(); st.rerun()
        st.caption(f"Updated {datetime.now().strftime('%H:%M:%S')}")

    {"🎯 Risk Overview": page_overview, "📉 Churn Dashboard": page_churn,
     "🛡️ Fraud Dashboard": page_fraud, "🏥 Model Health": page_health,
     "💰 Business Impact": page_impact, "🔬 Model Comparison": page_comparison,
     "🔍 Customer Intelligence": page_customer,
    }[page]()

if __name__ == "__main__":
    main()

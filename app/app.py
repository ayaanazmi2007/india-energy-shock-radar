import json
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

USER_REPO = "your-username/india-energy-shock-radar"   # CHANGE THIS
BASE = f"https://raw.githubusercontent.com/ayaanazmi2007/main/data/processed/"

st.set_page_config(page_title="India Energy Shock Radar", layout="wide")


@st.cache_data(ttl=3600)
def load_csv(name):
    try:
        return pd.read_csv(BASE + name)
    except Exception:                       # local fallback for testing
        return pd.read_csv("data/processed/" + name)


@st.cache_data(ttl=3600)
def load_latest():
    try:
        r = requests.get(BASE + "latest.json", timeout=20)
        r.raise_for_status()
        return r.json()
    except Exception:
        with open("data/processed/latest.json") as f:
            return json.load(f)


latest = load_latest()
asof = latest["data_as_of"]

st.title("India Energy Shock Radar")
st.caption("An early-warning monitor for India's crude oil import risk. "
           "Educational project, not financial advice.")
st.caption(f"Forecast uses data through {latest['features_as_of']}. "
           f"Brent as of {asof['brent']} | USD/INR as of {asof['usd_inr']} | "
           f"ship traffic as of {asof['chokepoints']}. Slower sources update weekly.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Risk score (0-100)", f"{latest['risk_score']:.0f}",
          latest["risk_band"], delta_color="off")
c2.metric("Shock chance, next week", f"{latest['p_xgb_7d'] * 100:.0f}%")
c3.metric("Shock chance, next month", f"{latest['p_xgb_30d'] * 100:.0f}%")
c4.metric("Market regime", latest["regime"].title(),
          f"{latest['p_crisis_in_5d'] * 100:.0f}% crisis risk in a week",
          delta_color="off")
c5.metric("Median monthly import bill", f"${latest['bill_usd_bn']['p50']:.1f}bn")

st.caption("A shock means Brent moves 4% or more in a single day.")

tab1, tab2, tab3, tab4 = st.tabs(["Risk score", "Import-bill fan", "Regimes",
                                  "Method and limits"])

with tab1:
    rs = load_csv("risk_score.csv")
    rs["date"] = pd.to_datetime(rs["date"])
    fig = go.Figure(go.Scatter(x=rs["date"], y=rs["score"], name="Risk score"))
    for y in (33, 66):
        fig.add_hline(y=y, line_dash="dot")
    fig.update_layout(yaxis_range=[0, 100], height=380, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("What is driving the score today")
    parts = ["market_vol", "geopolitics", "chokepoints", "regime", "rupee"]
    st.bar_chart(rs.iloc[-1][parts].astype(float))

with tab2:
    fan = load_csv("forecast_fan.csv")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fan["day_ahead"], y=fan["p95"],
                             line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=fan["day_ahead"], y=fan["p5"], fill="tonexty",
                             fillcolor="rgba(31,119,180,0.2)",
                             line=dict(width=0), name="90% range"))
    fig.add_trace(go.Scatter(x=fan["day_ahead"], y=fan["p75"],
                             line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=fan["day_ahead"], y=fan["p25"], fill="tonexty",
                             fillcolor="rgba(31,119,180,0.4)",
                             line=dict(width=0), name="50% range"))
    fig.add_trace(go.Scatter(x=fan["day_ahead"], y=fan["p50"], name="Median",
                             line=dict(color="black")))
    fig.update_layout(xaxis_title="Trading days ahead",
                      yaxis_title="Brent, USD per barrel",
                      height=400, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Monthly crude import bill, USD billion")
    st.dataframe(pd.Series(latest["bill_usd_bn"], name="USD bn").to_frame())
    st.caption("p5 is a low case and p95 a 1-in-20 high case. Volume is a fixed assumption.")

with tab3:
    reg = load_csv("regimes.csv")
    reg["date"] = pd.to_datetime(reg["date"])
    fig = go.Figure()
    for c in ["p_calm", "p_tense", "p_crisis"]:
        fig.add_trace(go.Scatter(x=reg["date"], y=reg[c], stackgroup="one",
                                 name=c[2:].title()))
    fig.update_layout(yaxis_title="Probability", height=380, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.markdown("""
**What this is.** A statistical early-warning model, not a prediction of fact.

**Method.** Shock probabilities come from a gradient-boosted model tested with
walk-forward backtesting. Regimes come from a hidden Markov model. Import-bill
ranges come from a GARCH Monte Carlo simulation.

**Limits.** Geopolitical shocks are rare, so the sample is small. The score
weights are judgment calls. The rupee range ignores its link with oil. Import
volume is an assumption.
""")
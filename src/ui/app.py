from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
PREDICT_SCRIPT = ROOT / "src" / "predict_ipl_2026.py"
OUTPUT_CSV = ROOT / "outputs" / "ipl_2026_winner_probabilities.csv"
METRICS_JSON = ROOT / "outputs" / "model_metrics.json"

st.set_page_config(page_title="IPL 2026 Predictor", page_icon="🏏", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Playfair+Display:wght@700&display=swap');

:root {
  --ink: #132238;
  --muted: #4f6274;
  --card: #ffffff;
  --ring: #d6dee6;
}

html, body {
  font-family: 'Space Grotesk', sans-serif;
  color: var(--ink);
}

.stApp {
  background:
    radial-gradient(circle at 0% 0%, #fff2df 0%, transparent 34%),
    radial-gradient(circle at 100% 0%, #dff6f3 0%, transparent 28%),
    linear-gradient(180deg, #f8fafc 0%, #f2f5f9 100%);
  color: var(--ink);
}

.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stApp small,
.stApp div,
.stMarkdown,
.stText,
.stCaption {
  color: var(--ink);
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
[data-testid="stHeading"] {
  color: var(--ink) !important;
}

[data-testid="stSidebar"] * {
  color: var(--ink) !important;
}

[data-testid="stSlider"] label,
[data-testid="stSlider"] div,
[data-testid="stSlider"] p {
  color: var(--ink) !important;
}

[data-testid="stDataFrame"] * {
  color: var(--ink) !important;
}

.hero {
  border: 1px solid var(--ring);
  background: linear-gradient(120deg, #fffdf8 0%, #f3fffc 100%);
  border-radius: 16px;
  padding: 22px 24px;
  margin-bottom: 16px;
  box-shadow: 0 8px 20px rgba(19,34,56,0.07);
}

.hero h1 {
  font-family: 'Playfair Display', serif;
  margin: 0;
  font-size: clamp(1.45rem, 3vw, 2.05rem);
  line-height: 1.2;
  color: var(--ink);
}

.hero p {
  margin: 10px 0 0 0;
  color: var(--muted);
  font-size: 1rem;
  line-height: 1.45;
}

.metric-card {
  background: var(--card);
  border: 1px solid var(--ring);
  border-radius: 14px;
  padding: 14px 16px;
  box-shadow: 0 6px 18px rgba(19,34,56,0.06);
  margin-bottom: 10px;
}

[data-testid="stMetric"] * {
  color: var(--ink) !important;
}

.stButton > button {
  background: linear-gradient(120deg, #c84c09, #e0601f);
  color: white;
  border: none;
  border-radius: 12px;
  padding: 0.7rem 1.1rem;
  font-weight: 700;
  letter-spacing: 0.1px;
}

.stButton > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 8px 16px rgba(200,76,9,0.25);
}

div[data-testid="stMetric"] {
  background: #ffffff;
  border: 1px solid var(--ring);
  border-radius: 12px;
  padding: 10px 14px;
}

div[data-testid="stMetricLabel"] {
  color: var(--muted);
}

div[data-testid="stMetricValue"] {
  color: var(--ink);
}

@media (max-width: 900px) {
  .hero {
    padding: 18px;
  }
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <h1>IPL 2026 Winner Prediction Dashboard</h1>
  <p>Run Monte Carlo season simulations with your trained real-data model and inspect title probabilities instantly.</p>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_metrics() -> dict:
    if not METRICS_JSON.exists():
        return {}
    return json.loads(METRICS_JSON.read_text(encoding="utf-8"))


def run_simulation(simulations: int) -> tuple[bool, str]:
    cmd = [sys.executable, str(PREDICT_SCRIPT), "--simulations", str(simulations)]
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        return False, (result.stderr or result.stdout).strip()
    return True, result.stdout.strip()


def read_probabilities() -> pd.DataFrame:
    if not OUTPUT_CSV.exists():
        return pd.DataFrame(columns=["team", "winner_probability"])
    df = pd.read_csv(OUTPUT_CSV)
    df = df.sort_values("winner_probability", ascending=False).reset_index(drop=True)
    return df


sidebar_col, content_col = st.columns([1, 2.3])

with sidebar_col:
    st.subheader("Simulation Controls")
    simulations = st.slider("Number of simulations", min_value=1000, max_value=50000, step=1000, value=5000)

    if st.button("Run Prediction", use_container_width=True):
        with st.spinner("Running simulations..."):
            ok, log = run_simulation(simulations)
        if ok:
            st.success("Prediction run completed.")
            st.session_state["run_log"] = log
        else:
            st.error("Prediction failed.")
            st.code(log)

    if "run_log" in st.session_state:
        with st.expander("Latest run log"):
            st.text(st.session_state["run_log"])

    metrics = read_metrics()
    if metrics:
        st.markdown("### Model Snapshot")
        st.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
        st.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
        st.metric("Log Loss", f"{metrics.get('log_loss', 0):.3f}")

with content_col:
    df = read_probabilities()
    st.subheader("Title Winner Probabilities")

    if df.empty:
        st.info("No prediction file found yet. Click Run Prediction to generate results.")
    else:
        winner = df.iloc[0]
        st.markdown(
            f"""
<div class="metric-card">
  <span style="font-size:0.95rem;color:#4f6274;">Current Top Pick</span><br>
  <span style="font-size:1.55rem;font-weight:700;color:#0f766e;line-height:1.2;">{winner['team']}</span><br>
  <span style="font-size:1.08rem;color:#132238;">{winner['winner_probability'] * 100:.2f}% title chance</span>
</div>
""",
            unsafe_allow_html=True,
        )

        chart_df = df[["team", "winner_probability"]].copy()
        chart_df = chart_df.assign(prob_pct=lambda d: d["winner_probability"] * 100)

        fig = px.bar(
            chart_df,
            x="prob_pct",
            y="team",
            orientation="h",
            color="prob_pct",
            color_continuous_scale=["#f8c9a6", "#c84c09", "#0f766e"],
            labels={"team": "Team", "prob_pct": "Win Probability (%)"},
            text=chart_df["prob_pct"].map(lambda x: f"{x:.1f}%"),
        )
        fig.update_layout(
            plot_bgcolor="#ffffff",
            paper_bgcolor="rgba(255,255,255,0)",
            font=dict(color="#132238", size=14),
          margin=dict(l=240, r=24, t=20, b=30),
            coloraxis_showscale=False,
            yaxis=dict(categoryorder="total ascending"),
        )
        fig.update_xaxes(
          title_text="Win Probability (%)",
          tickfont=dict(color="#334e68", size=14),
          title_font=dict(color="#334e68", size=16),
          gridcolor="#e6edf3",
          zerolinecolor="#c8d4e0",
          automargin=True,
        )
        fig.update_yaxes(
          title_text="Team",
          tickfont=dict(color="#334e68", size=14),
          title_font=dict(color="#334e68", size=16),
          automargin=True,
        )
        fig.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)
        st.plotly_chart(fig, use_container_width=True)

        display_df = (
          df[["team", "winner_probability"]]
          .assign(winner_probability=lambda d: (d["winner_probability"] * 100).round(2))
          .rename(columns={"winner_probability": "winner_probability_percent"})
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

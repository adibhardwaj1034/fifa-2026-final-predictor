"""
Streamlit app: Spain vs Argentina - World Cup 2026 Final Predictor

Run with:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st
import pandas as pd
import numpy as np

from data_prep import load_h2h, tournament_summary, FIFA_RANKING
from poisson_model import run as run_poisson
from ml_model import predict_final

st.set_page_config(page_title="Spain vs Argentina - WC26 Final Predictor", page_icon="⚽", layout="wide")

st.title("Spain vs Argentina - 2026 World Cup Final Predictor")
st.caption("Sunday, July 19, 2026 - MetLife Stadium, East Rutherford, NJ")

with st.spinner("Running models..."):
    poisson_result, spain_stats, arg_stats = run_poisson()
    ml_results = predict_final()
    h2h = load_h2h()

poisson_probs = {
    "Spain": poisson_result["p_spain_win"],
    "Draw": poisson_result["p_draw"],
    "Argentina": poisson_result["p_argentina_win"],
}

st.subheader("Blended prediction")
weight_poisson = st.slider(
    "Weight given to the tournament-form (Poisson) model vs. the head-to-head ML model",
    min_value=0.0, max_value=1.0, value=0.75, step=0.05,
    help="Default (0.75) reflects the Poisson model's stronger leave-one-out performance and larger, more current evidence base.",
)
weight_ml = 1 - weight_poisson

model_choice = st.selectbox("ML model to blend in", list(ml_results.keys()))
ml_probs = ml_results[model_choice]["proba"]

blended = {
    outcome: weight_poisson * poisson_probs[outcome] + weight_ml * ml_probs.get(outcome, 0)
    for outcome in ["Spain", "Draw", "Argentina"]
}
total = sum(blended.values())
blended = {k: v / total for k, v in blended.items()}

col1, col2, col3 = st.columns(3)
col1.metric("Spain win", f"{blended['Spain']:.1%}")
col2.metric("Draw", f"{blended['Draw']:.1%}")
col3.metric("Argentina win", f"{blended['Argentina']:.1%}")

st.bar_chart(pd.DataFrame({
    "Poisson (tournament form)": poisson_probs,
    f"ML - {model_choice} (head-to-head)": ml_probs,
    "Blended": blended,
}).T)

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Poisson goal model (tournament form)")
    st.write(f"Expected goals: **Spain {poisson_result['spain_xg']:.2f} — {poisson_result['argentina_xg']:.2f} Argentina**")
    st.write(f"Most likely scoreline: **Spain {poisson_result['most_likely_score'][0]} - "
             f"{poisson_result['most_likely_score'][1]} Argentina**")
    st.dataframe(pd.DataFrame([spain_stats, arg_stats]).set_index("team"))

with right:
    st.subheader(f"ML model on head-to-head history ({model_choice})")
    st.metric("Leave-one-out CV accuracy (N=14)", f"{ml_results[model_choice]['loo_accuracy']:.1%}")
    st.caption("Naive majority-class baseline: "
               f"{h2h['outcome'].value_counts(normalize=True).max():.1%} — "
               "the ML model does not clearly beat guessing the most common historical outcome, "
               "which is expected at this sample size and is discussed in the README.")
    st.dataframe(h2h[["date", "home_team", "away_team", "spain_goals", "argentina_goals", "outcome", "competition"]])

st.divider()
st.caption(
    "Built as a portfolio project. Data: all-time Spain vs Argentina head-to-head record and each team's "
    "2026 World Cup match results. FIFA ranking snapshot is pre-tournament (11 June 2026) context only."
)

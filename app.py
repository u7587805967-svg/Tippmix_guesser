import pandas as pd
import streamlit as st
from groq_estimator import CONTEXT_KEYS, estimate_options_with_ai
from model import backtest_out_of_sample, compute_accuracy_metrics, load_logs, load_recent_matches

FIXED_LLM_TEMPERATURE = 0.1

st.set_page_config(page_title="Tippmix_guesser", layout="centered")

if "eselyek" not in st.session_state:
    st.session_state.eselyek = [None] * 6
if "elemzes" not in st.session_state:
    st.session_state.elemzes = ""
if "meta" not in st.session_state:
    st.session_state.meta = {}

sport = st.selectbox(
    "Sportág",
    ["Labdarúgás", "Kosárlabda"],
)

col_h, col_a = st.columns(2)
with col_h:
    home_team = st.text_input("Hazai csapat", key="hazai_csapat")
with col_a:
    away_team = st.text_input("Vendég csapat", key="vendeg_csapat")

mutually_exclusive = st.checkbox("Kölcsönösen kizáró opciók (összege 100%)", value=False)

with st.expander("Meccs előtti kontextus (6 tényező)"):
    ctx_inputs: dict[str, str] = {}
    for key in CONTEXT_KEYS:
        ctx_inputs[key] = st.text_input(key.replace("_", " ").capitalize(), key=f"ctx_{key}")

if st.button("Adatgyűjtés és esélyek számítása"):
    current_options = [st.session_state.get(f"opcio_{i + 1}", "") for i in range(6)]
    try:
        probs, summary, meta = estimate_options_with_ai(
            sport=sport,
            options=current_options,
            home_metric=None,
            away_metric=None,
            mutually_exclusive=mutually_exclusive,
            match_context=ctx_inputs,
            home_team=home_team,
            away_team=away_team,
            temperature=FIXED_LLM_TEMPERATURE,
        )
        st.session_state.eselyek = probs
        st.session_state.elemzes = summary
        st.session_state.meta = meta
    except Exception as e:
        st.error(f"Hiba: {e}")

for i in range(6):
    st.text_input(f"Opció {i + 1}", key=f"opcio_{i + 1}")
    opt_text = st.session_state.get(f"opcio_{i + 1}", "").strip()
    esely = st.session_state.eselyek[i] if opt_text else None
    if esely is None:
        st.markdown("Esély: **— %**")
    else:
        st.markdown(f"Esély: **{esely:.1f} %**")

if st.session_state.elemzes:
    st.caption(st.session_state.elemzes)

with st.expander("Modellpontosság, kalibráció és visszatesztelés"):
    logs_df = load_logs()
    acc = compute_accuracy_metrics(logs_df)
    st.json(acc)

    recent_rows = load_recent_matches(sport=sport, options=[home_team, away_team], days_lookback=365, limit=100)
    bt = backtest_out_of_sample(pd.DataFrame(recent_rows), sport=sport)
    st.json(bt)

import streamlit as st
from groq_estimator import CONTEXT_KEYS, estimate_options_with_ai

FIXED_LLM_TEMPERATURE = 0.1

st.set_page_config(page_title="Tippmix_guesser", layout="centered")

if "esely" not in st.session_state:
    st.session_state.esely = None
if "elemzes" not in st.session_state:
    st.session_state.elemzes = ""

with st.form("tippmix_form"):
    sport = st.selectbox(
        "Sportág",
        ["Labdarúgás", "Kosárlabda"],
    )

    col_home, col_away = st.columns(2)
    with col_home:
        st.text_input("Hazai csapat", key="hazai_csapat")
    with col_away:
        st.text_input("Vendég csapat", key="vendeg_csapat")

    st.text_input("Input", key="opcio_1")

    submitted = st.form_submit_button("Adatgyűjtés és esélyek számítása")

if submitted:
    current_options = [st.session_state.get("opcio_1", "")]
    home_team = st.session_state.get("hazai_csapat", "").strip()
    away_team = st.session_state.get("vendeg_csapat", "").strip()
    try:
        probs, summary, _ = estimate_options_with_ai(
            sport=sport,
            options=current_options,
            home_metric=None,
            away_metric=None,
            mutually_exclusive=False,
            match_context={k: "" for k in CONTEXT_KEYS},
            home_team=home_team,
            away_team=away_team,
            temperature=FIXED_LLM_TEMPERATURE,
        )
        st.session_state.esely = probs[0] if probs else None
        st.session_state.elemzes = summary
    except Exception as e:
        st.session_state.esely = None
        st.session_state.elemzes = ""
        st.error(f"Hiba: {e}")

opt_text = st.session_state.get("opcio_1", "").strip()
esely = st.session_state.esely if opt_text else None
if esely is None:
    st.markdown(f"**{opt_text or 'Input'}** — Esély: **— %**")
else:
    st.markdown(f"**{opt_text}** — Esély: **{esely:.1f} %**")

if st.session_state.elemzes:
    st.caption(st.session_state.elemzes)

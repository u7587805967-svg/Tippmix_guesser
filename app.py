import streamlit as st
from groq_estimator import CONTEXT_KEYS, estimate_options_with_ai

FIXED_LLM_TEMPERATURE = 0.1

st.set_page_config(page_title="Tippmix_guesser", layout="centered")

if "eselyek" not in st.session_state:
    st.session_state.eselyek = [None] * 6
if "elemzes" not in st.session_state:
    st.session_state.elemzes = ""

sport = st.selectbox(
    "Sportág",
    ["Labdarúgás", "Kosárlabda"],
)

if st.button("Adatgyűjtés és esélyek számítása"):
    current_options = [st.session_state.get(f"opcio_{i + 1}", "") for i in range(6)]
    try:
        probs, summary, _ = estimate_options_with_ai(
            sport=sport,
            options=current_options,
            home_metric=None,
            away_metric=None,
            mutually_exclusive=False,
            match_context={k: "" for k in CONTEXT_KEYS},
            temperature=FIXED_LLM_TEMPERATURE,
        )
        st.session_state.eselyek = probs
        st.session_state.elemzes = summary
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

import streamlit as st
from groq_estimator import estimate_options_with_ai, get_current_time_context

st.set_page_config(page_title="Tippmix_guesser", layout="centered")

if "eselyek" not in st.session_state:
    st.session_state.eselyek = [None] * 6
if "elemzes" not in st.session_state:
    st.session_state.elemzes = ""
if "utolso_ido" not in st.session_state:
    st.session_state.utolso_ido = ""

now_info = get_current_time_context()
st.caption(f"Aktuális idő: {now_info['date_local']} {now_info['time_local']}")

sport = st.selectbox(
    "Sportág",
    ["Labdarúgás", "Kosárlabda", "Tenisz", "Jégkorong", "Kézilabda", "E-sport"],
)

if st.button("Adatgyűjtés és esélyek számítása"):
    current_options = [st.session_state.get(f"opcio_{i + 1}", "") for i in range(6)]
    try:
        probs, summary, meta = estimate_options_with_ai(
            sport=sport,
            options=current_options,
            home_metric=1.45,
            away_metric=1.15,
            mutually_exclusive=True,
        )
        st.session_state.eselyek = probs
        st.session_state.elemzes = summary
        st.session_state.utolso_ido = str(meta.get("checked_at", ""))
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
if st.session_state.utolso_ido:
    st.caption(f"Lekérdezve ekkor: {st.session_state.utolso_ido}")

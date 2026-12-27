import streamlit as st
from groq_estimator import estimate_options_with_ai
from model import (
    calculate_clv,
    calculate_ev,
    compute_accuracy_metrics,
    load_logs,
    log_tip,
    upsert_match_stat,
)

st.set_page_config(page_title="Tippmix_guesser", layout="centered")

if "eselyek" not in st.session_state:
    st.session_state.eselyek = [None] * 6
if "elemzes" not in st.session_state:
    st.session_state.elemzes = ""
if "utolso_mutatok" not in st.session_state:
    st.session_state.utolso_mutatok = {}

sport = st.selectbox(
    "Sportág",
    ["Labdarúgás", "Kosárlabda", "Tenisz", "Jégkorong", "Kézilabda", "E-sport"],
)

col_m1, col_m2 = st.columns(2)
with col_m1:
    home_metric = st.number_input("Hazai / 1. fél mutató (xG / erő)", value=1.45, step=0.05)
with col_m2:
    away_metric = st.number_input("Vendég / 2. fél mutató (xG / erő)", value=1.15, step=0.05)

mutually_exclusive = st.checkbox("Kölcsönösen kizáró opciók (100%-ra normalizálva)", value=True)

if st.button("Adatgyűjtés és esélyek számítása"):
    current_options = [st.session_state.get(f"opcio_{i + 1}", "") for i in range(6)]
    non_empty_count = sum(1 for o in current_options if o.strip())
    if sport in ("Labdarúgás", "Jégkorong", "Kézilabda") and non_empty_count > 3:
        st.warning("A 1X2 modell 3 fő kimenetre épül; a többlet opciók 0%-os alapértéket kapnak.")
    try:
        probs, summary, adj_info = estimate_options_with_ai(
            sport=sport,
            options=current_options,
            home_metric=home_metric,
            away_metric=away_metric,
            mutually_exclusive=mutually_exclusive,
        )
        st.session_state.eselyek = probs
        st.session_state.elemzes = summary
        st.session_state.utolso_mutatok = adj_info
    except Exception as e:
        st.error(f"Hiba: {e}")

st.subheader("Opciók, szorzók és EV")
for i in range(6):
    c1, c2 = st.columns([3, 1])
    with c1:
        st.text_input(f"Opció {i + 1}", key=f"opcio_{i + 1}")
    with c2:
        st.number_input(f"Szorzó {i + 1}", min_value=1.0, step=0.05, value=1.0, key=f"szorzo_{i + 1}")

    opt_text = st.session_state.get(f"opcio_{i + 1}", "").strip()
    odd_val = float(st.session_state.get(f"szorzo_{i + 1}", 1.0))
    esely = st.session_state.eselyek[i] if opt_text else None

    if esely is None:
        st.markdown("Esély: **— %** | EV: **—**")
    else:
        ev = calculate_ev(esely / 100.0, odd_val if odd_val > 1.0 else None)
        ev_str = f"{ev:+.4f}" if ev is not None else "—"
        st.markdown(f"Esély: **{esely:.1f} %** | EV: **{ev_str}**")

if st.session_state.elemzes:
    st.caption(st.session_state.elemzes)
if st.session_state.utolso_mutatok:
    st.caption(
        f"Módosított mutatók — Hazai: {st.session_state.utolso_mutatok.get('adj_home')} | "
        f"Vendég: {st.session_state.utolso_mutatok.get('adj_away')}"
    )

st.divider()
st.subheader("Strukturált meccsrekord rögzítése")
with st.form("match_stat_form"):
    f_league = st.text_input("Bajnokság / sorozat", value="Általános")
    f_home = st.text_input("Hazai csapat / játékos")
    f_away = st.text_input("Vendég csapat / játékos")
    f_hm = st.number_input("Hazai statisztikai mutató", value=1.5, step=0.05)
    f_am = st.number_input("Vendég statisztikai mutató", value=1.2, step=0.05)
    f_inj = st.text_input("Hiányzók / sérülések")
    f_form = st.text_input("Utolsó N meccs formája")
    submitted_stat = st.form_submit_button("Rekord mentése")
    if submitted_stat and f_home.strip() and f_away.strip():
        upsert_match_stat(
            sport=sport,
            league=f_league.strip(),
            home_team=f_home.strip(),
            away_team=f_away.strip(),
            home_metric=f_hm,
            away_metric=f_am,
            injuries=f_inj.strip(),
            form_summary=f_form.strip(),
        )
        st.success("Meccsrekord elmentve a sport_adatok.db adatbázisba.")

st.divider()
st.subheader("Tipp naplózása és pontossági mutatók")
active_opt_pairs = [
    (i, st.session_state.get(f"opcio_{i + 1}", "").strip())
    for i in range(6)
    if st.session_state.get(f"opcio_{i + 1}", "").strip()
]

if active_opt_pairs:
    with st.form("tip_log_form"):
        log_match_name = st.text_input("Mérkőzés megnevezése")
        chosen_idx = st.selectbox(
            "Naplózandó opció",
            options=[idx for idx, _ in active_opt_pairs],
            format_func=lambda idx: st.session_state.get(f"opcio_{idx + 1}", ""),
        )
        log_odd = st.number_input("Megjátszott szorzó", min_value=1.0, value=2.0, step=0.05)
        log_closing = st.number_input("Záró szorzó (CLV-hez)", min_value=1.0, value=1.0, step=0.05)
        log_outcome = st.selectbox("Eredmény (visszateszteléshez)", options=[None, 1, 0], format_func=lambda x: "Ismeretlen" if x is None else ("Nyert (1)" if x == 1 else "Vesztett (0)"))
        submitted_tip = st.form_submit_button("Tipp naplózása")

        if submitted_tip:
            chosen_prob_pct = st.session_state.eselyek[chosen_idx]
            prob_val = (chosen_prob_pct / 100.0) if chosen_prob_pct is not None else 0.5
            odd_clean = log_odd if log_odd > 1.0 else None
            closing_clean = log_closing if log_closing > 1.0 else None
            clv_preview = calculate_clv(odd_clean, closing_clean)
            log_tip({
                "sport": sport,
                "meccs": log_match_name.strip() or f"{sport} tipp",
                "opcio": st.session_state.get(f"opcio_{chosen_idx + 1}", ""),
                "prob": prob_val,
                "szorzo": odd_clean,
                "zaro_szorzo": closing_clean,
                "eredmeny": log_outcome,
            })
            st.success(f"Tipp elmentve. CLV: {clv_preview if clv_preview is not None else '—'}")

logs_df = load_logs()
metrics = compute_accuracy_metrics(logs_df)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Naplózott tippek", metrics["count"])
m2.metric("Brier-score", metrics["brier_score"] if metrics["brier_score"] is not None else "—")
m3.metric("Log-loss", metrics["log_loss"] if metrics["log_loss"] is not None else "—")
m4.metric("Átlag CLV", metrics["avg_clv"] if metrics["avg_clv"] is not None else "—")

if not logs_df.empty:
    st.dataframe(logs_df, use_container_width=True)

import json
import math
import os
import re
import unicodedata
from datetime import datetime, timezone
import streamlit as st
from groq import Groq
from model import (
    apply_context_numeric_adjustments,
    compute_sport_probabilities,
    compute_team_strengths_from_history,
    load_recent_matches,
    matrix_handicap_prob,
    matrix_over_under_prob,
    matrix_team_goals_prob,
    normalize_probabilities,
    poisson_pmf,
)
from web_engine import search_structured_web


CONTEXT_KEYS = (
    "forma_es_psziches_allapot",
    "naptar_utazas_pihenoido",
    "edzoi_taktika_rotacio",
    "oltozoi_es_klub_hatter",
    "helyszin_palya_kornyezet",
    "jatekvezetoi_stilus",
)


def _norm_text(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(value or "").strip().lower())
    decomposed = unicodedata.normalize("NFKD", cleaned)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _contains_team_name(text: str, team_name: str) -> bool:
    t_norm = _norm_text(team_name)
    s_norm = _norm_text(text)
    if len(t_norm) < 2 or not s_norm:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(t_norm)}(?!\w)", s_norm))


def _detect_side_in_text(text: str, home_team: str = "", away_team: str = "") -> str | None:
    low = _norm_text(text)
    has_home_name = _contains_team_name(text, home_team)
    has_away_name = _contains_team_name(text, away_team)
    if has_home_name and not has_away_name:
        return "home"
    if has_away_name and not has_home_name:
        return "away"
    if re.search(r"(?<!\w)(hazai|home|1)(?!\w)", low):
        return "home"
    if re.search(r"(?<!\w)(vendeg|away|2)(?!\w)", low):
        return "away"
    return None


def _is_meaningful_option(text: str, home_team: str = "", away_team: str = "") -> bool:
    low = _norm_text(text)
    if not low or len(low) < 2:
        return False
    if re.fullmatch(r"[\W_]+", low):
        return False
    if re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?", low):
        return False
    if _detect_side_in_text(text, home_team=home_team, away_team=away_team) is not None:
        return True
    if re.search(r"(?<!\w)(dontetlen|x|draw|1x2|over|under|hendikep|handicap|btts|gg|btts_yes|btts_no)(?!\w)", low):
        return True
    if any(k in low for k in ("gol", "lo", "szerez", "score", "pont", "tobb", "kevesebb", "felett", "alatt", "nyer", "gyozelem", "win")):
        return True
    return len(re.findall(r"[a-z0-9]", low)) >= 3


def _heuristic_surreal_flags(sport: str, active_texts: list[str]) -> list[bool]:
    flags: list[bool] = []
    for txt in active_texts:
        low = _norm_text(txt)
        nums = [abs(float(m.group(1).replace(",", "."))) for m in re.finditer(r"(?<![a-z0-9])([+-]?\d+(?:[.,]\d+)?)", low)]
        is_sur = False
        if sport == "Labdarúgás":
            if any(n > 20.0 for n in nums):
                is_sur = True
        elif sport == "Kosárlabda":
            if any(n > 250.0 for n in nums):
                is_sur = True
        else:
            if any(n > 500.0 for n in nums):
                is_sur = True
        flags.append(is_sur)
    return flags


def get_current_time_context() -> dict[str, str]:
    now_local = datetime.now().astimezone()
    now_utc = datetime.now(timezone.utc)
    return {
        "iso_local": now_local.isoformat(timespec="seconds"),
        "date_local": now_local.strftime("%Y-%m-%d"),
        "time_local": now_local.strftime("%H:%M:%S %Z"),
        "year_local": str(now_local.year),
        "iso_utc": now_utc.isoformat(timespec="seconds"),
        "date_utc": now_utc.strftime("%Y-%m-%d"),
    }


def get_groq_client(api_key: str | None = None) -> Groq:
    secret_key = ""
    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", ""))
    except Exception:
        secret_key = ""

    resolved_key = (
        (api_key or "").strip()
        or secret_key.strip()
        or os.getenv("GROQ_API_KEY", "").strip()
    )
    return Groq(api_key=resolved_key)


def normalize_match_context(match_context: dict[str, str] | None) -> dict[str, str]:
    src = match_context or {}
    return {key: str(src.get(key, "") or "").strip() for key in CONTEXT_KEYS}


def _format_db_recent_matches(
    recent_matches: list[dict],
    home_team: str = "",
    away_team: str = "",
) -> list[str]:
    lines: list[str] = []
    for m in recent_matches[:10]:
        dt = str(m.get("match_date", "") or "").strip()
        ht = str(m.get("home_team", "") or "").strip()
        at = str(m.get("away_team", "") or "").strip()
        hm = m.get("home_metric", "")
        am = m.get("away_metric", "")
        form_txt = str(m.get("form_summary", "") or "").strip()
        side_tags: list[str] = []
        if home_team.strip():
            if _contains_team_name(ht, home_team):
                side_tags.append("Hazai csapat hazaiként")
            elif _contains_team_name(at, home_team):
                side_tags.append("Hazai csapat vendégként")
        if away_team.strip():
            if _contains_team_name(ht, away_team):
                side_tags.append("Vendég csapat hazaiként")
            elif _contains_team_name(at, away_team):
                side_tags.append("Vendég csapat vendégként")
        side_tag = f" [{' | '.join(side_tags)}]" if side_tags else ""
        extra = f" | Forma: {form_txt}" if form_txt else ""
        lines.append(
            f"- Dátum: {dt or 'ismeretlen'} | Hazai: {ht} - Vendég: {at} | Eredmény/mutató: {hm} - {am}{side_tag}{extra}"
        )
    return lines


def _format_web_recent_matches(
    web_records: list[dict],
    home_team: str = "",
    away_team: str = "",
) -> list[str]:
    lines: list[str] = []
    for r in web_records[:10]:
        dt = str(r.get("timestamp", "") or "").strip()
        src = str(r.get("source", "") or "").strip()
        txt = str(r.get("text", "") or "").strip()
        score_match = re.search(
            r"\b([A-Za-zÁÉÍÓÖŐÚÜŰ0-9 .'-]{2,28}?)\s+(\d{1,3})\s*[-:]\s*(\d{1,3})\s+([A-Za-zÁÉÍÓÖŐÚÜŰ0-9 .'-]{2,28})\b",
            txt,
        )
        if score_match:
            t1, s1, s2, t2 = (
                score_match.group(1).strip(),
                score_match.group(2).strip(),
                score_match.group(3).strip(),
                score_match.group(4).strip(),
            )
            role_note = ""
            if _contains_team_name(t1, home_team) or _contains_team_name(t2, away_team):
                role_note = " [Hazai/Vendég sorrend egyezik]"
            elif _contains_team_name(t2, home_team) or _contains_team_name(t1, away_team):
                role_note = " [Fordított sorrend a találatban]"
            lines.append(
                f"- Dátum: {dt or 'forrás szerint'} | {t1} vs {t2} | Eredmény: {s1}-{s2}{role_note} | Forrás: {src}"
            )
        else:
            lines.append(
                f"- Dátum: {dt or 'forrás szerint'} | Forrás: {src} | Részlet: {txt[:220]}"
            )
    return lines


def _detect_market_type(active_texts: list[str]) -> str:
    joined = " ".join(_norm_text(t) for t in active_texts)
    if re.search(r"(?<!\w)(dontetlen|x|draw|1x2)(?!\w)", joined):
        return "1x2"
    if any(k in joined for k in ("over", "under", "tobb mint", "kevesebb mint", "felett", "alatt", "osszes gol", "osszes pont")):
        return "over_under"
    if any(k in joined for k in ("hendikep", "handicap")):
        return "handicap"
    return "general"


def _parse_threshold(text: str) -> float | None:
    m = re.search(r"(?<![a-z0-9])([+-]?\d+(?:[.,]\d+)?)", text.lower())
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", "."))
    except Exception:
        return None


def _poisson_at_least(k_threshold: float, lam: float) -> float:
    k_int = max(1, int(math.ceil(k_threshold - 1e-9)))
    le_prob = sum(poisson_pmf(i, lam) for i in range(k_int))
    return max(0.0, min(1.0, 1.0 - le_prob))


def _option_occurrence_probs(
    sport: str,
    active_texts: list[str],
    adj_home: float,
    adj_away: float,
    mutually_exclusive: bool,
    home_team: str = "",
    away_team: str = "",
    rho: float | None = None,
    surreal_flags: list[bool] | None = None,
) -> list[float]:
    flags = surreal_flags if surreal_flags and len(surreal_flags) == len(active_texts) else [False] * len(active_texts)

    if mutually_exclusive:
        raw_probs = compute_sport_probabilities(
            sport=sport,
            home_strength=adj_home,
            away_strength=adj_away,
            num_options=len(active_texts),
            rho=rho,
        )
        adjusted = [0.0 if is_surreal else float(p) for p, is_surreal in zip(raw_probs, flags)]
        return normalize_probabilities(adjusted, mutually_exclusive=True)

    market = _detect_market_type(active_texts)
    eff_rho = -0.10 if rho is None else rho

    if sport == "Labdarúgás":
        base_1x2 = compute_sport_probabilities(
            sport="Labdarúgás",
            home_strength=adj_home,
            away_strength=adj_away,
            num_options=3,
            rho=eff_rho,
        )
        p_h, p_d, p_v = base_1x2[0], base_1x2[1], base_1x2[2]
    else:
        base_2w = compute_sport_probabilities(
            sport=sport,
            home_strength=adj_home,
            away_strength=adj_away,
            num_options=2,
            rho=eff_rho,
        )
        p_h, p_d, p_v = base_2w[0], 0.0, base_2w[1]

    out: list[float] = []
    total_expected = adj_home + adj_away
    margin_diff = adj_home - adj_away

    for idx, (txt, is_surreal) in enumerate(zip(active_texts, flags)):
        if is_surreal:
            out.append(0.0)
            continue

        low = _norm_text(txt)
        side_detected = _detect_side_in_text(txt, home_team=home_team, away_team=away_team)
        has_team_goal = any(k in low for k in ("gol", "lo", "szerez", "score")) and (
            side_detected in ("home", "away")
        )
        if has_team_goal and sport == "Labdarúgás":
            line = _parse_threshold(low)
            if line is None:
                line = 1.0
            side = "away" if side_detected == "away" else "home"
            if any(k in low for k in ("kevesebb", "alatt", "under", "nem lo")):
                p = matrix_team_goals_prob(adj_home, adj_away, team=side, line=abs(line), at_least=False, rho=eff_rho)
            else:
                p = matrix_team_goals_prob(adj_home, adj_away, team=side, line=abs(line), at_least=True, rho=eff_rho)
        elif market == "over_under" or any(k in low for k in ("over", "under", "tobb mint", "kevesebb mint", "felett", "alatt")):
            line = _parse_threshold(low)
            if line is None:
                line = 2.5 if sport == "Labdarúgás" else 215.0
            is_under = any(k in low for k in ("under", "kevesebb", "alatt"))
            if sport == "Labdarúgás":
                p = matrix_over_under_prob(adj_home, adj_away, line=abs(line), over=not is_under, rho=eff_rho)
            else:
                scale = 14.0
                p_over = 1.0 / (1.0 + math.exp(-(total_expected - abs(line)) / max(0.1, scale)))
                p = (1.0 - p_over) if is_under else p_over
        elif market == "handicap" or any(k in low for k in ("hendikep", "handicap")):
            line = _parse_threshold(low) or 0.0
            side = "away" if side_detected == "away" else "home"
            if sport == "Labdarúgás":
                p = matrix_handicap_prob(adj_home, adj_away, line=line, side=side, rho=eff_rho)
            else:
                scale = 10.0
                eff_margin = ((-margin_diff) + line) if side == "away" else (margin_diff + line)
                p = 1.0 / (1.0 + math.exp(-eff_margin / max(0.1, scale)))
        else:
            if re.search(r"(?<!\w)(dontetlen|x|draw)(?!\w)", low):
                p = p_d if sport == "Labdarúgás" else 0.0
            elif side_detected == "home":
                p = p_h
            elif side_detected == "away":
                p = p_v
            elif any(k in low for k in ("nyer", "gyozelem", "win")):
                p = p_h if idx == 0 else p_v
            else:
                p = p_h if idx == 0 else (p_v if idx == 1 else max(0.05, min(0.95, 0.5 + margin_diff * 0.06)))
        out.append(max(0.0, min(1.0, float(p))))

    return normalize_probabilities(out, mutually_exclusive=False)


def _compute_data_confidence(
    history_matches_used: int,
    home_matches_used: int,
    away_matches_used: int,
    live_records_count: int,
) -> float:
    team_samples = min(home_matches_used, away_matches_used)
    evidence_score = (
        min(1.0, max(0, history_matches_used) / 30.0) * 0.35
        + min(1.0, max(0, team_samples) / 8.0) * 0.45
        + min(1.0, max(0, live_records_count) / 6.0) * 0.20
    )
    return round(max(0.0, min(1.0, evidence_score)), 4)


def _compute_dynamic_model_weight(
    history_matches_used: int,
    home_matches_used: int,
    away_matches_used: int,
    live_records_count: int,
) -> float:
    evidence_score = _compute_data_confidence(
        history_matches_used=history_matches_used,
        home_matches_used=home_matches_used,
        away_matches_used=away_matches_used,
        live_records_count=live_records_count,
    )
    weight = 0.32 - (0.08 * evidence_score)
    return round(max(0.20, min(0.35, weight)), 4)


def _blend_with_llm_estimates(
    model_probs: list[float],
    raw_llm_pcts: object,
    mutually_exclusive: bool,
    model_weight: float = 0.28,
    max_llm_shift: float = 0.45,
    delta_home: float = 0.0,
    delta_away: float = 0.0,
    active_texts: list[str] | None = None,
    home_team: str = "",
    away_team: str = "",
    data_confidence: float = 0.0,
    surreal_flags: list[bool] | None = None,
) -> list[float]:
    flags = surreal_flags if surreal_flags and len(surreal_flags) == len(model_probs) else [False] * len(model_probs)

    if not isinstance(raw_llm_pcts, list) or len(raw_llm_pcts) != len(model_probs):
        forced = [0.0 if s else float(mp) for mp, s in zip(model_probs, flags)]
        return normalize_probabilities(forced, mutually_exclusive=mutually_exclusive)

    llm_probs: list[float] = []
    for item, is_surreal in zip(raw_llm_pcts, flags):
        if is_surreal:
            llm_probs.append(0.0)
            continue
        try:
            val = float(item)
            if val > 1.0:
                val = val / 100.0
            llm_probs.append(max(0.0, min(1.0, val)))
        except Exception:
            forced = [0.0 if s else float(mp) for mp, s in zip(model_probs, flags)]
            return normalize_probabilities(forced, mutually_exclusive=mutually_exclusive)

    if mutually_exclusive:
        llm_sum = sum(llm_probs)
        if llm_sum > 0:
            llm_probs = [p / llm_sum for p in llm_probs]

    w_model = max(0.20, min(0.45, float(model_weight)))
    w_llm = 1.0 - w_model
    cap = max(0.20, min(0.75, float(max_llm_shift)))

    net_margin_shift = float(delta_home) - float(delta_away)
    texts = active_texts or [""] * len(model_probs)

    blended: list[float] = []
    for mp, lp, txt, is_surreal in zip(model_probs, llm_probs, texts, flags):
        if is_surreal:
            blended.append(0.0)
            continue

        side = _detect_side_in_text(txt, home_team=home_team, away_team=away_team)
        dir_hint = 0.0
        if side == "home":
            dir_hint = 1.0 if net_margin_shift >= 0 else -1.0
        elif side == "away":
            dir_hint = -1.0 if net_margin_shift >= 0 else 1.0

        adjusted_lp = lp
        if abs(net_margin_shift) > 1e-6 and dir_hint != 0.0:
            smooth_nudging = max(-0.10, min(0.10, net_margin_shift * 0.06 * dir_hint))
            adjusted_lp = max(0.0, min(1.0, lp + smooth_nudging))

        raw_mix = w_model * mp + w_llm * adjusted_lp
        clamped_mix = max(mp - cap, min(mp + cap, raw_mix))
        blended.append(max(0.0, min(1.0, clamped_mix)))

    return normalize_probabilities(blended, mutually_exclusive=mutually_exclusive)


def _align_summary_with_probabilities(
    client: Groq,
    model_name: str,
    temperature: float,
    sport: str,
    active_texts: list[str],
    final_probs: list[float],
    initial_summary: str,
    adj_home: float,
    adj_away: float,
    home_team: str = "",
    away_team: str = "",
    surreal_flags: list[bool] | None = None,
) -> str:
    flags = surreal_flags if surreal_flags and len(surreal_flags) == len(active_texts) else [False] * len(active_texts)
    prob_lines = [
        f"- {opt}: {round(p * 100.0, 1)} %{' [SZÜRREÁLIS / IRREÁLIS]' if is_surreal else ''}"
        for opt, p, is_surreal in zip(active_texts, final_probs, flags)
    ]
    prompt = f"""
Sportág: {sport}
Hazai csapat (home_team): {home_team or "nincs megadva"}
Vendég csapat (away_team): {away_team or "nincs megadva"}
Módosított alapmutatók: hazai={adj_home}, vendég={adj_away}
Kiszámolt végleges valószínűségek:
{chr(10).join(prob_lines)}

Eredeti elemzés:
{initial_summary}

Feladat: Írd át vagy finomítsd úgy az elemzést (1-3 mondatban, magyarul), hogy teljes összhangban legyen a fenti végleges százalékokkal, ne cserélje fel a hazai és a vendég csapatot, és ha van szürreális/irreális opció, egyértelműen mondja ki, hogy sportági szempontból irreális és 0% esélyű. Ne írjon ellentmondó következtetést a százalékokhoz képest.
Válaszolj pontosan ilyen JSON formátumban:
{{
  "elemzes": "összehangolt rövid összefoglaló"
}}
"""
    try:
        resp = client.chat.completions.create(
            model=model_name,
            temperature=max(0.0, min(1.0, float(temperature))),
            max_tokens=300,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "Olyan sportelemző vagy, aki az elemzés szövegét szigorúan összhangban tartja a kiszámolt százalékos valószínűségekkel, felismeri a szürreális sporteseményeket, és pontosan megkülönbözteti a hazai és a vendég csapatot. Csak JSON-t adj vissza.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        aligned = str(data.get("elemzes", "")).strip()
        return aligned or initial_summary
    except Exception:
        return initial_summary


def extract_hybrid_adjustments(
    sport: str,
    active_texts: list[str],
    base_home_metric: float,
    base_away_metric: float,
    web_records: list[dict],
    time_ctx: dict[str, str],
    match_context: dict[str, str] | None = None,
    db_recent_matches: list[dict] | None = None,
    home_team: str = "",
    away_team: str = "",
    mutually_exclusive: bool = False,
    api_key: str | None = None,
    model_name: str = "qwen/qwen3.8-27b",
    temperature: float = 0.1,
    has_numeric_context_shift: bool = False,
    data_confidence: float = 0.0,
) -> tuple[float, float, str, dict[str, float], list[float] | None, list[bool]]:
    ctx = normalize_match_context(match_context)
    db_lines = _format_db_recent_matches(
        db_recent_matches or [],
        home_team=home_team,
        away_team=away_team,
    )
    web_match_lines = _format_web_recent_matches(
        web_records,
        home_team=home_team,
        away_team=away_team,
    )
    web_lines = [f"[{r['source']} @ {r.get('timestamp', '')}] {r['text']}" for r in web_records[:10]]
    delta_scale = 0.90 if has_numeric_context_shift else 1.0
    max_delta = (0.75 if sport == "Labdarúgás" else 9.0) * delta_scale
    factor_cap = (0.20 if sport == "Labdarúgás" else 2.5) * delta_scale
    safe_temp = max(0.0, min(1.5, float(temperature)))
    mode_label = "Kölcsönösen kizáró (összegük 100%)" if mutually_exclusive else "Önálló opciók"
    indexed_options = "\n".join(f"{i + 1}. {opt}" for i, opt in enumerate(active_texts))
    default_surreal = _heuristic_surreal_flags(sport, active_texts)

    prompt = f"""
Aktuális pontos idő: {time_ctx["iso_local"]} (Dátum: {time_ctx["date_local"]}, Idő: {time_ctx["time_local"]})
Sportág: {sport}
Hazai csapat (home_team): {home_team or "Hazai"}
Vendég csapat (away_team): {away_team or "Vendég"}
Párosítás: Hazai={home_team or "Hazai"} vs Vendég={away_team or "Vendég"}
Piaci mód: {mode_label}
Opciók:
{indexed_options}
Alap mutatók: hazai={base_home_metric}, vendég={base_away_metric}
Adat-megbízhatóság (0.0-1.0): {round(data_confidence, 3)}

Rendszerezett előző 10 meccs adatok (helyi adatbázis - load_recent_matches):
{chr(10).join(db_lines) if db_lines else "- Nincs releváns helyi adatbázis-bejegyzés."}

Rendszerezett előző 10 meccs / eredmény adatok (webes források - web_records):
{chr(10).join(web_match_lines) if web_match_lines else "- Nincs külön kinyert webes meccs-sor."}

Kötelezően értékelendő meccs előtti és környezeti tényezők:
1. Forma és pszichés állapot: {ctx["forma_es_psziches_allapot"] or "A fenti rendszerezett előző 10 meccs adatok és a külső források alapján értékeld."}
2. Naptár, utazás és pihenőidő: {ctx["naptar_utazas_pihenoido"] or "Az internetes források alapján értékeld."}
3. Edzői taktika és rotáció: {ctx["edzoi_taktika_rotacio"] or "Az internetes források alapján értékeld."}
4. Öltözői és klubon belüli háttér: {ctx["oltozoi_es_klub_hatter"] or "Az internetes források alapján értékeld."}
5. Helyszín, pálya és környezet: {ctx["helyszin_palya_kornyezet"] or "Az internetes források alapján értékeld."}
6. Játékvezetői stílus: {ctx["jatekvezetoi_stilus"] or "Az internetes források alapján értékeld."}

Internetről beolvasott nyers források:
{chr(10).join(web_lines) if web_lines else "Nincs külső találat."}

Feladat:
- Vizsgáld meg minden egyes opciót, hogy sportági szempontból szürreális/irreális-e (például több tucat vagy több száz/tízezer gól/pont egy meccsen, fizikai/sportági képtelenség). Ha egy opció szürreális, a `szurrealis_opciok` listában az adott indexnél `true` legyen, és a `becsult_szazalek` listában `0.0` szerepeljen hozzá.
- Használd a rendszerezett előző 10 meccs sorokat és a 6 tényezőt a `home_delta` és `away_delta` meghatározásához (legfeljebb ±{round(max_delta, 4)}). A `home_delta` a hazai csapatra ({home_team or "Hazai"}), az `away_delta` a vendég csapatra ({away_team or "Vendég"}) vonatkozzon.
- Add meg a reális opciókra a saját becslésedet a `becsult_szazalek` listában (pontosan {len(active_texts)} elemű tömb, {mode_label}), és adj rövid összefoglalót.
Válaszolj pontosan ilyen JSON formátumban:
{{
  "szurrealis_opciok": [false],
  "tenyezo_hatasok": {{
    "forma_es_psziches_allapot": 0.0,
    "naptar_utazas_pihenoido": 0.0,
    "edzoi_taktika_rotacio": 0.0,
    "oltozoi_es_klub_hatter": 0.0,
    "helyszin_palya_kornyezet": 0.0,
    "jatekvezetoi_stilus": 0.0
  }},
  "home_delta": 0.0,
  "away_delta": 0.0,
  "becsult_szazalek": [50.0],
  "elemzes": "rövid indoklás"
}}
"""
    try:
        client = get_groq_client(api_key=api_key)
        resp = client.chat.completions.create(
            model=model_name,
            temperature=safe_temp,
            max_tokens=700,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "Strukturált sportelemző vagy, aki felismeri a szürreális/irreális sporteseményeket, pontosan megkülönbözteti a hazai és vendég csapatot, és alapos, önálló becslést ad. Csak JSON-t adj vissza.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        raw_surreal = data.get("szurrealis_opciok")
        surreal_flags: list[bool] = []
        if isinstance(raw_surreal, list) and len(raw_surreal) == len(active_texts):
            for item, h_flag in zip(raw_surreal, default_surreal):
                surreal_flags.append(bool(item) or bool(h_flag))
        else:
            surreal_flags = list(default_surreal)

        raw_factors = data.get("tenyezo_hatasok") if isinstance(data.get("tenyezo_hatasok"), dict) else {}
        factor_impacts: dict[str, float] = {}
        for key in CONTEXT_KEYS:
            val = raw_factors.get(key, 0.0)
            try:
                fval = max(-factor_cap, min(factor_cap, float(val or 0.0)))
            except Exception:
                fval = 0.0
            factor_impacts[key] = round(fval, 4)

        net_from_factors = sum(factor_impacts.values())
        if "home_delta" in data and data.get("home_delta") is not None:
            h_delta = max(-max_delta, min(max_delta, float(data.get("home_delta") or 0.0)))
        else:
            h_delta = max(-max_delta, min(max_delta, net_from_factors * 0.6))

        if "away_delta" in data and data.get("away_delta") is not None:
            a_delta = max(-max_delta, min(max_delta, float(data.get("away_delta") or 0.0)))
        else:
            a_delta = max(-max_delta, min(max_delta, -net_from_factors * 0.4))

        min_floor = 0.20 if sport == "Labdarúgás" else 20.0
        summary = str(data.get("elemzes", "")).strip() or "Modellalapú és LLM-támogatott becslés az elérhető adatok alapján."
        raw_pcts = data.get("becsult_szazalek")
        return (
            max(min_floor, round(base_home_metric + h_delta, 4)),
            max(min_floor, round(base_away_metric + a_delta, 4)),
            summary,
            factor_impacts,
            raw_pcts if isinstance(raw_pcts, list) else None,
            surreal_flags,
        )
    except Exception as e:
        empty_impacts = {key: 0.0 for key in CONTEXT_KEYS}
        return (
            base_home_metric,
            base_away_metric,
            f"Alapmodell aktív (LLM-módosító kihagyva: {type(e).__name__}).",
            empty_impacts,
            None,
            default_surreal,
        )


def estimate_options_with_ai(
    sport: str,
    options: list[str],
    home_metric: float | None = None,
    away_metric: float | None = None,
    mutually_exclusive: bool = False,
    match_context: dict[str, str] | None = None,
    home_team: str = "",
    away_team: str = "",
    as_of_date: str | None = None,
    api_key: str | None = None,
    model_name: str = "qwen/qwen3.8-27b",
    temperature: float = 0.1,
    feed_urls: list[str] | None = None,
) -> tuple[list[float | None], str, dict[str, object]]:
    time_ctx = get_current_time_context()
    eff_date = as_of_date or time_ctx["date_local"]
    norm_ctx = normalize_match_context(match_context)
    non_empty_items = [(idx, opt.strip()) for idx, opt in enumerate(options[:6]) if opt.strip()]
    valid_items = [
        (idx, opt)
        for idx, opt in non_empty_items
        if _is_meaningful_option(opt, home_team=home_team, away_team=away_team)
    ]
    ignored_count = len(non_empty_items) - len(valid_items)
    result: list[float | None] = [None] * 6

    strength_info = compute_team_strengths_from_history(
        sport=sport,
        home_team=home_team,
        away_team=away_team,
        as_of_date=eff_date,
    )
    resolved_home = float(home_metric) if home_metric is not None else float(strength_info["home_metric"])
    resolved_away = float(away_metric) if away_metric is not None else float(strength_info["away_metric"])

    missing_both_teams = not home_team.strip() and not away_team.strip()
    missing_team_note = (
        " Megjegyzés: nem adtál meg hazai és vendég csapatot, ezért a becslés általános/alapértelmezett mutatókra épül, nem tényleges csapatadatokra."
        if missing_both_teams
        else ""
    )
    invalid_opt_note = (
        f" {ignored_count} db túl rövid vagy általános/értelmezhetetlen opcióra nem számoltam esélyt."
        if ignored_count > 0
        else ""
    )

    num_home, num_away, numeric_ctx_deltas = apply_context_numeric_adjustments(
        sport=sport,
        home_metric=resolved_home,
        away_metric=resolved_away,
        match_context=norm_ctx,
    )
    has_num_shift = any(abs(v) > 1e-9 for v in numeric_ctx_deltas.values())

    if not valid_items:
        base_msg = (
            "Nem adtál meg értelmezhető opciót."
            if non_empty_items
            else "Nem adtál meg kitöltött opciót."
        )
        return result, f"{base_msg}{invalid_opt_note}{missing_team_note}", {
            "base_home": resolved_home,
            "base_away": resolved_away,
            "adj_home": num_home,
            "adj_away": num_away,
            "checked_at": time_ctx["iso_local"],
            "match_context": norm_ctx,
            "tenyezo_hatasok": numeric_ctx_deltas,
            "history_matches_used": strength_info["matches_used"],
            "home_matches_used": strength_info.get("home_matches_used", 0),
            "away_matches_used": strength_info.get("away_matches_used", 0),
            "missing_both_teams": missing_both_teams,
            "ignored_options_count": ignored_count,
            "data_confidence": 0.0,
        }

    active_texts = [text for _, text in valid_items]
    search_parts = [home_team.strip(), away_team.strip()] + active_texts
    db_recent_matches = load_recent_matches(
        sport=sport,
        options=[home_team.strip(), away_team.strip()] + active_texts,
        days_lookback=90,
        limit=10,
        as_of_date=eff_date,
    )
    web_records = search_structured_web(
        query=" ".join(p for p in search_parts if p).strip(),
        sport=sport,
        as_of_date=eff_date,
        as_of_iso=time_ctx["iso_local"],
        max_results=10,
        feed_urls=feed_urls,
    )

    hist_used = int(strength_info.get("matches_used", 0) or 0)
    home_used = int(strength_info.get("home_matches_used", 0) or 0)
    away_used = int(strength_info.get("away_matches_used", 0) or 0)
    live_cnt = len(web_records)

    data_confidence = _compute_data_confidence(
        history_matches_used=hist_used,
        home_matches_used=home_used,
        away_matches_used=away_used,
        live_records_count=live_cnt,
    )

    adj_home, adj_away, summary, factor_impacts, raw_llm_pcts, surreal_flags = extract_hybrid_adjustments(
        sport=sport,
        active_texts=active_texts,
        base_home_metric=num_home,
        base_away_metric=num_away,
        web_records=web_records,
        time_ctx=time_ctx,
        match_context=norm_ctx,
        db_recent_matches=db_recent_matches,
        home_team=home_team,
        away_team=away_team,
        mutually_exclusive=mutually_exclusive,
        api_key=api_key,
        model_name=model_name,
        temperature=temperature,
        has_numeric_context_shift=has_num_shift,
        data_confidence=data_confidence,
    )

    model_probs = _option_occurrence_probs(
        sport=sport,
        active_texts=active_texts,
        adj_home=adj_home,
        adj_away=adj_away,
        mutually_exclusive=mutually_exclusive,
        home_team=home_team,
        away_team=away_team,
        surreal_flags=surreal_flags,
    )

    model_weight = _compute_dynamic_model_weight(
        history_matches_used=hist_used,
        home_matches_used=home_used,
        away_matches_used=away_used,
        live_records_count=live_cnt,
    )

    final_probs = _blend_with_llm_estimates(
        model_probs=model_probs,
        raw_llm_pcts=raw_llm_pcts,
        mutually_exclusive=mutually_exclusive,
        model_weight=model_weight,
        max_llm_shift=0.45,
        delta_home=adj_home - num_home,
        delta_away=adj_away - num_away,
        active_texts=active_texts,
        home_team=home_team,
        away_team=away_team,
        data_confidence=data_confidence,
        surreal_flags=surreal_flags,
    )

    try:
        client = get_groq_client(api_key=api_key)
        summary = _align_summary_with_probabilities(
            client=client,
            model_name=model_name,
            temperature=temperature,
            sport=sport,
            active_texts=active_texts,
            final_probs=final_probs,
            initial_summary=summary,
            adj_home=adj_home,
            adj_away=adj_away,
            home_team=home_team,
            away_team=away_team,
            surreal_flags=surreal_flags,
        )
    except Exception:
        pass

    for note in (invalid_opt_note, missing_team_note):
        if note and note.strip() not in summary:
            summary = f"{summary.rstrip()}{note}".strip()

    for pos, (orig_idx, is_surreal) in enumerate(( (idx, surreal_flags[p]) for p, (idx, _) in enumerate(valid_items) )):
        result[orig_idx] = 0.0 if is_surreal else round(final_probs[pos] * 100.0, 1)

    combined_factors = {
        k: round(numeric_ctx_deltas.get(k, 0.0) + factor_impacts.get(k, 0.0), 4)
        for k in CONTEXT_KEYS
    }

    return result, summary, {
        "base_home": resolved_home,
        "base_away": resolved_away,
        "adj_home": adj_home,
        "adj_away": adj_away,
        "checked_at": time_ctx["iso_local"],
        "match_context": norm_ctx,
        "tenyezo_hatasok": combined_factors,
        "live_records_count": live_cnt,
        "db_recent_matches_count": len(db_recent_matches),
        "history_matches_used": hist_used,
        "home_matches_used": home_used,
        "away_matches_used": away_used,
        "model_weight": model_weight,
        "data_confidence": data_confidence,
        "missing_both_teams": missing_both_teams,
        "ignored_options_count": ignored_count,
        "surreal_options": surreal_flags,
    }

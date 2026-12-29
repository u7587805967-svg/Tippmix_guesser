import json
import os
import re
import unicodedata
from datetime import datetime, timezone
import streamlit as st
from groq import APIStatusError, Groq
from model import (
    apply_context_numeric_adjustments,
    compute_team_strengths_from_history,
    load_recent_matches,
    normalize_probabilities,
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


def _llm_driven_probabilities(
    raw_llm_pcts: object,
    surreal_flags: list[bool],
    mutually_exclusive: bool,
) -> list[float] | None:
    if not isinstance(raw_llm_pcts, list) or len(raw_llm_pcts) != len(surreal_flags):
        return None

    probs: list[float] = []
    for item, is_surreal in zip(raw_llm_pcts, surreal_flags):
        if is_surreal:
            probs.append(0.0)
            continue
        try:
            val = float(item)
            if val > 1.0:
                val = val / 100.0
            probs.append(max(0.0, min(1.0, val)))
        except Exception:
            return None

    return normalize_probabilities(probs, mutually_exclusive=mutually_exclusive)


def extract_llm_estimation(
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
    temperature: float = 0.25,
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
    safe_temp = max(0.0, min(1.5, float(temperature)))
    mode_label = "Kölcsönösen kizáró (összegük 100%)" if mutually_exclusive else "Önálló opciók"
    indexed_options = "\n".join(f"{i + 1}. {opt}" for i, opt in enumerate(active_texts))
    default_surreal = [False] * len(active_texts)

    prompt = f"""
Aktuális pontos idő: {time_ctx["iso_local"]} (Dátum: {time_ctx["date_local"]}, Idő: {time_ctx["time_local"]})
Sportág: {sport}
Hazai csapat (home_team): {home_team or "Hazai"}
Vendég csapat (away_team): {away_team or "Vendég"}
Párosítás: Hazai={home_team or "Hazai"} vs Vendég={away_team or "Vendég"}
Piaci mód: {mode_label}
Opciók:
{indexed_options}
Tájékoztató alap mutatók: hazai={base_home_metric}, vendég={base_away_metric}

Rendszerezett előző 10 meccs adatok (helyi adatbázis):
{chr(10).join(db_lines) if db_lines else "- Nincs releváns helyi adatbázis-bejegyzés."}

Rendszerezett előző 10 meccs / eredmény adatok (webes források):
{chr(10).join(web_match_lines) if web_match_lines else "- Nincs külön kinyert webes meccs-sor."}

Kötelezően értékelendő meccs előtti és környezeti tényezők:
1. Forma és pszichés állapot: {ctx["forma_es_psziches_allapot"] or "A fenti adatok és külső források alapján értékeld."}
2. Naptár, utazás és pihenőidő: {ctx["naptar_utazas_pihenoido"] or "Az internetes források alapján értékeld."}
3. Edzői taktika és rotáció: {ctx["edzoi_taktika_rotacio"] or "Az internetes források alapján értékeld."}
4. Öltözői és klubon belüli háttér: {ctx["oltozoi_es_klub_hatter"] or "Az internetes források alapján értékeld."}
5. Helyszín, pálya és környezet: {ctx["helyszin_palya_kornyezet"] or "Az internetes források alapján értékeld."}
6. Játékvezetői stílus: {ctx["jatekvezetoi_stilus"] or "Az internetes források alapján értékeld."}

Internetről beolvasott nyers források:
{chr(10).join(web_lines) if web_lines else "Nincs külső találat."}

Feladat:
- Te becslöd meg közvetlenül az egyes opciók százalékos esélyét (`becsult_szazalek`, pontosan {len(active_texts)} szám 0.0 és 100.0 között, {mode_label}). Ne egy sablonos képletből indulj ki, hanem mérlegeld a csapatok erejét, a sportág realitásait, az opció pontos megfogalmazását és a rendelkezésre álló tényezőket.
- Ha egy opció a sportágban szürreális vagy irreális (például túl magas gól-/pontszám vagy sportágilag lehetetlen kimenetel), jelöld `true`-nak a `szurrealis_opciok` listában az adott indexnél, és a `becsult_szazalek` listában `0.0` szerepeljen hozzá.
- Add meg a becsült `home_delta` és `away_delta` értékeket is, valamint egy 1-3 mondatos, összhangban lévő magyar elemzést.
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
  "becsult_szazalek": [25.0],
  "elemzes": "rövid indoklás"
}}
"""
    try:
        client = get_groq_client(api_key=api_key)
        resp = client.chat.completions.create(
            model=model_name,
            temperature=safe_temp,
            max_tokens=750,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "Önálló sportelemző és valószínűség-becslő vagy. Közvetlenül te határozod meg az opciók százalékos esélyeit a sportági realitások, a csapatok, a meccs-előzmények és a környezeti tényezők alapján, felismerve a szürreális opciókat. Csak JSON-t adj vissza.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        raw_surreal = data.get("szurrealis_opciok")
        if isinstance(raw_surreal, list) and len(raw_surreal) == len(active_texts):
            surreal_flags = [bool(item) for item in raw_surreal]
        else:
            surreal_flags = list(default_surreal)

        raw_factors = data.get("tenyezo_hatasok") if isinstance(data.get("tenyezo_hatasok"), dict) else {}
        factor_impacts: dict[str, float] = {}
        for key in CONTEXT_KEYS:
            val = raw_factors.get(key, 0.0)
            try:
                fval = float(val or 0.0)
            except Exception:
                fval = 0.0
            factor_impacts[key] = round(fval, 4)

        try:
            h_delta = float(data.get("home_delta") or 0.0)
        except Exception:
            h_delta = 0.0
        try:
            a_delta = float(data.get("away_delta") or 0.0)
        except Exception:
            a_delta = 0.0

        min_floor = 0.20 if sport == "Labdarúgás" else 20.0
        summary = str(data.get("elemzes", "")).strip() or "Az AI becslése alapján készült összefoglaló."
        raw_pcts = data.get("becsult_szazalek")
        return (
            max(min_floor, round(base_home_metric + h_delta, 4)),
            max(min_floor, round(base_away_metric + a_delta, 4)),
            summary,
            factor_impacts,
            raw_pcts if isinstance(raw_pcts, list) else None,
            surreal_flags,
        )
    except APIStatusError as e:
        empty_impacts = {key: 0.0 for key in CONTEXT_KEYS}
        return (
            base_home_metric,
            base_away_metric,
            f"Az AI-becslés nem volt elérhető (APIStatusError {e.status_code}: {e}).",
            empty_impacts,
            None,
            default_surreal,
        )
    except Exception as e:
        empty_impacts = {key: 0.0 for key in CONTEXT_KEYS}
        return (
            base_home_metric,
            base_away_metric,
            f"Az AI-becslés nem volt elérhető ({type(e).__name__}: {e}).",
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
    temperature: float = 0.25,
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

    adj_home, adj_away, summary, factor_impacts, raw_llm_pcts, surreal_flags = extract_llm_estimation(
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
    )

    llm_probs = _llm_driven_probabilities(
        raw_llm_pcts=raw_llm_pcts,
        surreal_flags=surreal_flags,
        mutually_exclusive=mutually_exclusive,
    )

    if llm_probs is None:
        final_probs = [0.0 if s else 0.0 for s in surreal_flags]
        if not summary.startswith("Az AI-becslés"):
            summary = "Az AI nem adott érvényes százalékos becslést az opciókra."
    else:
        final_probs = llm_probs

    for note in (invalid_opt_note, missing_team_note):
        if note and note.strip() not in summary:
            summary = f"{summary.rstrip()}{note}".strip()

    for pos, (orig_idx, is_surreal) in enumerate(((idx, surreal_flags[p]) for p, (idx, _) in enumerate(valid_items))):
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
        "live_records_count": len(web_records),
        "db_recent_matches_count": len(db_recent_matches),
        "history_matches_used": strength_info["matches_used"],
        "home_matches_used": strength_info.get("home_matches_used", 0),
        "away_matches_used": strength_info.get("away_matches_used", 0),
        "missing_both_teams": missing_both_teams,
        "ignored_options_count": ignored_count,
        "surreal_options": surreal_flags,
    }

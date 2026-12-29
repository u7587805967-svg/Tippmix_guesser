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


DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"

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
    if not resolved_key:
        raise ValueError("Hiányzik a GROQ_API_KEY beállítás.")
    return Groq(api_key=resolved_key)


def normalize_match_context(match_context: dict[str, str] | None) -> dict[str, str]:
    src = match_context or {}
    return {key: str(src.get(key, "") or "").strip() for key in CONTEXT_KEYS}


def _extract_verified_match_records(
    db_recent_matches: list[dict] | None,
    web_records: list[dict] | None,
    home_team: str = "",
    away_team: str = "",
) -> list[dict[str, str]]:
    verified: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str, str]] = set()

    for m in (db_recent_matches or [])[:5]:
        dt = str(m.get("match_date", "") or "").strip()[:10]
        ht = str(m.get("home_team", "") or "").strip()
        at = str(m.get("away_team", "") or "").strip()
        hm = str(m.get("home_metric", "") or "").strip()
        am = str(m.get("away_metric", "") or "").strip()
        if ht and at and hm and am:
            key = (dt, _norm_text(ht), _norm_text(at), hm, am)
            if key not in seen:
                seen.add(key)
                verified.append({
                    "date": dt or "ismeretlen dátum",
                    "home": ht,
                    "away": at,
                    "score": f"{hm}-{am}",
                    "source": "DB",
                })

    for r in (web_records or [])[:5]:
        src = re.sub(r"\s+", " ", str(r.get("source", "") or "").strip())[:45]
        txt = re.sub(r"\s+", " ", str(r.get("text", "") or "").strip())
        dt = str(r.get("timestamp", "") or "").strip()[:10]
        if not dt:
            m_dt = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", txt)
            dt = m_dt.group(1) if m_dt else ""
        score_match = re.search(
            r"\b([A-Za-zÁÉÍÓÖŐÚÜŰ0-9 .'-]{2,28}?)\s+(\d{1,3})\s*[-:]\s*(\d{1,3})\s+([A-Za-zÁÉÍÓÖŐÚÜŰ0-9 .'-]{2,28})\b",
            txt,
        )
        if score_match:
            t1 = score_match.group(1).strip()
            s1 = score_match.group(2).strip()
            s2 = score_match.group(3).strip()
            t2 = score_match.group(4).strip()
            if _contains_team_name(t1 + " " + t2, home_team) or _contains_team_name(t1 + " " + t2, away_team):
                key = (dt, _norm_text(t1), _norm_text(t2), s1, s2)
                if key not in seen:
                    seen.add(key)
                    verified.append({
                        "date": dt or "ismeretlen dátum",
                        "home": t1,
                        "away": t2,
                        "score": f"{s1}-{s2}",
                        "source": src or "Web",
                    })

    return verified[:5]


def _format_verified_stats_block(verified_matches: list[dict[str, str]]) -> str:
    if not verified_matches:
        return "Ellenőrzött meccseredmények (max. 5, időszakhoz kötött): nincs igazolt eredmény a forrásokban."
    lines = ["Ellenőrzött meccseredmények (max. 5, időszakhoz kötött):"]
    for item in verified_matches:
        lines.append(
            f"- [{item['date']}] {item['home']} {item['score']} {item['away']} (forrás: {item['source']})"
        )
    return "\n".join(lines)


def _format_db_recent_matches(
    recent_matches: list[dict],
    home_team: str = "",
    away_team: str = "",
) -> list[str]:
    lines: list[str] = []
    for m in recent_matches[:6]:
        dt = str(m.get("match_date", "") or "").strip()
        ht = str(m.get("home_team", "") or "").strip()
        at = str(m.get("away_team", "") or "").strip()
        hm = m.get("home_metric", "")
        am = m.get("away_metric", "")
        form_txt = str(m.get("form_summary", "") or "").strip()[:80]
        side_tags: list[str] = []
        if home_team.strip():
            if _contains_team_name(ht, home_team):
                side_tags.append("H hazai")
            elif _contains_team_name(at, home_team):
                side_tags.append("H vendég")
        if away_team.strip():
            if _contains_team_name(ht, away_team):
                side_tags.append("V hazai")
            elif _contains_team_name(at, away_team):
                side_tags.append("V vendég")
        side_tag = f" [{' | '.join(side_tags)}]" if side_tags else ""
        extra = f" | {form_txt}" if form_txt else ""
        lines.append(f"- {dt or '?'}: {ht} - {at} ({hm}-{am}){side_tag}{extra}")
    return lines


def _format_web_recent_matches(
    web_records: list[dict],
    home_team: str = "",
    away_team: str = "",
) -> list[str]:
    lines: list[str] = []
    for r in web_records[:5]:
        src = re.sub(r"\s+", " ", str(r.get("source", "") or "").strip())[:45]
        txt = re.sub(r"\s+", " ", str(r.get("text", "") or "").strip())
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
                role_note = " [ok]"
            elif _contains_team_name(t2, home_team) or _contains_team_name(t1, away_team):
                role_note = " [fordított]"
            lines.append(f"- {t1} vs {t2}: {s1}-{s2}{role_note} ({src})")
        else:
            lines.append(f"- ({src}) {txt[:140]}")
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


def _build_grounded_summary(
    raw_summary: str,
    verified_matches: list[dict[str, str]],
    eff_date: str,
) -> str:
    cleaned = re.sub(r"\s+", " ", str(raw_summary or "").strip())
    if not cleaned:
        cleaned = "Az AI becslése alapján készült összefoglaló."

    if verified_matches:
        sample_str = ", ".join(
            f"{m['date']}: {m['home']} {m['score']} {m['away']} ({m['source']})"
            for m in verified_matches[:5]
        )
        stats_line = f"Ellenőrzött meccsek ({eff_date} előtti, max. 5): {sample_str}."
    else:
        stats_line = f"Ellenőrzött meccsek ({eff_date} előtti, max. 5): nincs igazolt eredmény a forrásokban."

    if stats_line not in cleaned:
        cleaned = f"{cleaned} {stats_line}".strip()
    return cleaned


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
    model_name: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.25,
    eff_date: str = "",
) -> tuple[float, float, str, dict[str, float], list[float] | None, list[bool]]:
    ctx = normalize_match_context(match_context)
    effective_date = eff_date or time_ctx["date_local"]
    verified_matches = _extract_verified_match_records(
        db_recent_matches=db_recent_matches,
        web_records=web_records,
        home_team=home_team,
        away_team=away_team,
    )
    verified_block = _format_verified_stats_block(verified_matches)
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
    web_lines = [
        f"[{re.sub(r'\\s+', ' ', str(r.get('source', '')))[:40]}] {re.sub(r'\\s+', ' ', str(r.get('text', '')))[:180]}"
        for r in web_records[:4]
    ]
    safe_temp = max(0.0, min(1.5, float(temperature)))
    mode_label = "Kölcsönösen kizáró (összeg 100%)" if mutually_exclusive else "Önálló opciók"
    indexed_options = "\n".join(f"{i + 1}. {opt[:100]}" for i, opt in enumerate(active_texts))
    default_surreal = [False] * len(active_texts)

    ctx_lines = [
        f"- {k}: {v[:100]}"
        for k, v in ctx.items()
        if v
    ]

    prompt = f"""
Idő: {effective_date} | Sport: {sport}
Hazai: {home_team or "Hazai"} | Vendég: {away_team or "Vendég"}
Mód: {mode_label} | Alap: {base_home_metric} / {base_away_metric}
Opciók:
{indexed_options}

{verified_block}

DB előzmények:
{chr(10).join(db_lines) if db_lines else "- nincs"}

Webes eredmények/hírek:
{chr(10).join(web_match_lines) if web_match_lines else "- nincs"}

Webes kivonatok:
{chr(10).join(web_lines) if web_lines else "- nincs"}

Megadott tényezők:
{chr(10).join(ctx_lines) if ctx_lines else "- nincs külön megadva, értékeld a 6 tényezőt (forma, naptár, taktika, öltöző, helyszín, bíró) a források alapján."}

Feladat: Becsüld meg közvetlenül az opciók százalékát (`becsult_szazalek`, {len(active_texts)} db szám 0.0-100.0). Ha egy opció sportágilag szürreális/irreális, `szurrealis_opciok` adott eleme legyen `true` és a százaléka `0.0`. Az `elemzes` mezőben kizárólag a fenti ellenőrzött meccseredményekre és forrásokra hivatkozz konkrét mérkőzésszámmal vagy gólátlaggal, ne találj ki nem igazolt statisztikákat. Adj `home_delta`, `away_delta`, `tenyezo_hatasok` és 1-3 mondatos `elemzes` mezőt.
JSON:
{{"szurrealis_opciok":[false],"tenyezo_hatasok":{{"forma_es_psziches_allapot":0.0,"naptar_utazas_pihenoido":0.0,"edzoi_taktika_rotacio":0.0,"oltozoi_es_klub_hatter":0.0,"helyszin_palya_kornyezet":0.0,"jatekvezetoi_stilus":0.0}},"home_delta":0.0,"away_delta":0.0,"becsult_szazalek":[25.0],"elemzes":"rövid összefoglaló"}}
"""
    try:
        client = get_groq_client(api_key=api_key)
        resp = client.chat.completions.create(
            model=model_name,
            temperature=safe_temp,
            max_tokens=550,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "Tömör, önálló sportelemző vagy. Közvetlenül becsülöd az opciók esélyét, felismered a szürreális opciókat, nem cseréled fel a hazai és vendég csapatot, és csak a megadott, időszakhoz kötött ellenőrzött meccseredményekből indulsz ki. Csak JSON-t adj vissza.",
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
        summary = _build_grounded_summary(
            raw_summary=str(data.get("elemzes", "")),
            verified_matches=verified_matches,
            eff_date=effective_date,
        )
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
        err_summary = _build_grounded_summary(
            raw_summary=f"Az AI-becslés nem volt elérhető (APIStatusError {e.status_code}: {e}).",
            verified_matches=verified_matches,
            eff_date=effective_date,
        )
        return (
            base_home_metric,
            base_away_metric,
            err_summary,
            empty_impacts,
            None,
            default_surreal,
        )
    except Exception as e:
        empty_impacts = {key: 0.0 for key in CONTEXT_KEYS}
        err_summary = _build_grounded_summary(
            raw_summary=f"Az AI-becslés nem volt elérhető ({type(e).__name__}: {e}).",
            verified_matches=verified_matches,
            eff_date=effective_date,
        )
        return (
            base_home_metric,
            base_away_metric,
            err_summary,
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
    model_name: str = DEFAULT_GROQ_MODEL,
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
        limit=5,
        as_of_date=eff_date,
    )
    web_records = search_structured_web(
        query=" ".join(p for p in search_parts if p).strip(),
        sport=sport,
        as_of_date=eff_date,
        as_of_iso=time_ctx["iso_local"],
        max_results=5,
        feed_urls=feed_urls,
    )

    verified_matches = _extract_verified_match_records(
        db_recent_matches=db_recent_matches,
        web_records=web_records,
        home_team=home_team,
        away_team=away_team,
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
        eff_date=eff_date,
    )

    llm_probs = _llm_driven_probabilities(
        raw_llm_pcts=raw_llm_pcts,
        surreal_flags=surreal_flags,
        mutually_exclusive=mutually_exclusive,
    )

    if llm_probs is None:
        final_probs = [0.0 for _ in surreal_flags]
        if not summary.startswith("Az AI-becslés"):
            summary = _build_grounded_summary(
                raw_summary="Az AI nem adott érvényes százalékos becslést az opciókra.",
                verified_matches=verified_matches,
                eff_date=eff_date,
            )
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
        "verified_matches_count": len(verified_matches),
        "verified_matches": verified_matches,
        "history_matches_used": strength_info["matches_used"],
        "home_matches_used": strength_info.get("home_matches_used", 0),
        "away_matches_used": strength_info.get("away_matches_used", 0),
        "missing_both_teams": missing_both_teams,
        "ignored_options_count": ignored_count,
        "surreal_options": surreal_flags,
    }

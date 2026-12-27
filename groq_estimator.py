import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import streamlit as st
from groq import Groq
from model import (
    DB_PATH,
    compute_sport_probabilities,
    init_db,
    load_recent_matches,
    normalize_probabilities,
)


CONTEXT_KEYS = (
    "forma_es_psziches_allapot",
    "naptar_utazas_pihenoido",
    "edzoi_taktika_rotacio",
    "oltozoi_es_klub_hatter",
    "helyszin_palya_kornyezet",
    "jatekvezetoi_stilus",
)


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


def get_sports_api_config(
    api_url: str | None = None,
    api_key: str | None = None,
) -> tuple[str, str]:
    secret_url = ""
    secret_key = ""
    try:
        secret_url = str(st.secrets.get("SPORTS_API_URL", ""))
        secret_key = str(st.secrets.get("SPORTS_API_KEY", ""))
    except Exception:
        secret_url = ""
        secret_key = ""

    resolved_url = (
        (api_url or "").strip()
        or secret_url.strip()
        or os.getenv("SPORTS_API_URL", "").strip()
    )
    resolved_key = (
        (api_key or "").strip()
        or secret_key.strip()
        or os.getenv("SPORTS_API_KEY", "").strip()
    )
    return resolved_url, resolved_key


def search_structured_web(
    query: str,
    sport: str = "",
    as_of_date: str = "",
    as_of_iso: str = "",
    max_results: int = 10,
    api_url: str | None = None,
    api_key: str | None = None,
) -> list[dict]:
    base_url, resolved_key = get_sports_api_config(api_url=api_url, api_key=api_key)
    if not base_url:
        return []

    time_ctx = get_current_time_context()
    eff_date = as_of_date or time_ctx["date_local"]
    eff_iso = as_of_iso or time_ctx["iso_local"]

    params = {
        "q": f"{query} last 10 matches form results {eff_date}".strip(),
        "sport": sport,
        "date": eff_date,
        "as_of": eff_iso,
        "limit": max_results,
    }
    separator = "&" if "?" in base_url else "?"
    full_url = f"{base_url}{separator}{urlencode(params)}"

    headers = {
        "Accept": "application/json",
        "X-As-Of-Timestamp": eff_iso,
    }
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"
        headers["X-API-Key"] = resolved_key

    req = Request(full_url, headers=headers)
    try:
        with urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    raw_items = (
        payload.get("data")
        if isinstance(payload, dict) and isinstance(payload.get("data"), list)
        else (
            payload.get("results")
            if isinstance(payload, dict) and isinstance(payload.get("results"), list)
            else (payload if isinstance(payload, list) else [])
        )
    )

    records: list[dict] = []
    for item in raw_items[:max_results]:
        if not isinstance(item, dict):
            continue
        summary_text = (
            item.get("summary")
            or item.get("text")
            or item.get("description")
            or item.get("form")
            or f"{item.get('home_team', '')} vs {item.get('away_team', '')} ({item.get('date', '')})"
        )
        cleaned = str(summary_text).strip()
        if cleaned:
            records.append({
                "source": str(item.get("source") or "sports_api"),
                "timestamp": str(item.get("updated_at") or item.get("date") or eff_iso),
                "text": cleaned[:300],
            })
    return records


def load_recent_notes(
    sport: str,
    active_options: list[str],
    days_lookback: int = 30,
    db_path: Path = DB_PATH,
) -> str:
    init_db(db_path)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days_lookback)).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT recorded_at, topic, content FROM notes
            WHERE sport = ? AND recorded_at >= ?
            ORDER BY recorded_at DESC, id DESC
            LIMIT 30
            """,
            (sport, cutoff),
        ).fetchall()

    if not rows:
        return "Nincs friss mentett jegyzet."

    tokens = {w.lower() for o in active_options for w in o.split() if len(w) > 2}
    matched = [
        f"[{rec_at[:16]} | {topic}] {content[:240]}"
        for rec_at, topic, content in rows
        if not tokens or any(t in content.lower() or t in topic.lower() for t in tokens)
    ]
    selected = matched[:10] or [f"[{rec_at[:16]} | {topic}] {content[:240]}" for rec_at, topic, content in rows[:10]]
    return "\n".join(selected)


def build_last_10_form_summary(recent_matches: list[dict], active_texts: list[str]) -> str:
    last_10 = recent_matches[:10]
    if not last_10:
        return "Nincs elérhető utolsó 10 meccses eredmény a helyi adatbázisban."

    tokens = [w.lower() for o in active_texts for w in o.replace("-", " ").split() if len(w) > 2]
    lines: list[str] = []
    for idx, m in enumerate(last_10, start=1):
        home = str(m.get("home_team", ""))
        away = str(m.get("away_team", ""))
        h_val = m.get("home_metric", "")
        a_val = m.get("away_metric", "")
        form_txt = str(m.get("form_summary", "")).strip()
        inj_txt = str(m.get("injuries", "")).strip()
        dt_txt = str(m.get("match_date", ""))
        lines.append(
            f"{idx}. [{dt_txt}] {home} vs {away} | mutatók: {h_val}-{a_val} | forma/eredmény: {form_txt or 'n/a'} | hiányzók: {inj_txt or 'n/a'}"
        )

    matched_form = [
        str(m.get("form_summary", "")).strip()
        for m in last_10
        if str(m.get("form_summary", "")).strip()
        and (
            not tokens
            or any(
                t in f"{m.get('home_team', '')} {m.get('away_team', '')} {m.get('form_summary', '')}".lower()
                for t in tokens
            )
        )
    ]
    header = (
        f"Utolsó {len(last_10)} rögzített meccs alapján (érintett formajegyek: {', '.join(matched_form[:10]) if matched_form else 'lásd alább'}):"
    )
    return header + "\n" + "\n".join(lines)


def normalize_match_context(match_context: dict[str, str] | None) -> dict[str, str]:
    src = match_context or {}
    return {key: str(src.get(key, "") or "").strip() for key in CONTEXT_KEYS}


def extract_hybrid_adjustments(
    sport: str,
    active_texts: list[str],
    base_home_metric: float,
    base_away_metric: float,
    recent_matches: list[dict],
    notes_text: str,
    web_records: list[dict],
    time_ctx: dict[str, str],
    match_context: dict[str, str] | None = None,
    api_key: str | None = None,
    model_name: str = "qwen/qwen3.8-27b",
) -> tuple[float, float, str, dict[str, float]]:
    ctx = normalize_match_context(match_context)
    last_10_block = build_last_10_form_summary(recent_matches, active_texts)
    web_lines = [f"[{r['source']} @ {r.get('timestamp', '')}] {r['text']}" for r in web_records[:10]]

    prompt = f"""
Aktuális pontos idő: {time_ctx["iso_local"]} (Dátum: {time_ctx["date_local"]}, Idő: {time_ctx["time_local"]})
Sportág: {sport}
Opciók: {", ".join(active_texts)}
Alap mutatók: hazai={base_home_metric}, vendég={base_away_metric}

Legújabb sporteredmények és előző 10 meccs formája:
{last_10_block}

Kötelezően értékelendő meccs előtti és környezeti tényezők:
1. Forma és pszichés állapot (különösen az előző 10 meccs eredményei, győzelmi/vereségi/döntetlen széria, gól-/pontteljesítmény, önbizalom, nyomás, kiesés/bajnoki cím/rangadó/tét nélküli meccs): {ctx["forma_es_psziches_allapot"] or "Az előző 10 meccs eredményei, rekordok, jegyzetek és külső források alapján értékeld."}
2. Naptár, utazás és pihenőidő (meccsek közötti napok, kupaterhelés, utazás, időeltolódás): {ctx["naptar_utazas_pihenoido"] or "A rendelkezésre álló rekordok, jegyzetek és külső források alapján értékeld."}
3. Edzői taktika és rotáció (felállás, letámadás intenzitása, kontra/labdabirtoklás, alapemberek pihentetése): {ctx["edzoi_taktika_rotacio"] or "A rendelkezésre álló rekordok, jegyzetek és külső források alapján értékeld."}
4. Öltözői és klubon belüli háttér (edzőváltás, csapategység/feszültség, átigazolási pletykák, fizetési gondok, szurkolói bojkott): {ctx["oltozoi_es_klub_hatter"] or "A rendelkezésre álló rekordok, jegyzetek és külső források alapján értékeld."}
5. Helyszín, pálya és környezet (hazai pálya/szurkolók, borítás/gyep állapota, magaslati levegő, időjárás): {ctx["helyszin_palya_kornyezet"] or "A rendelkezésre álló rekordok, jegyzetek és külső források alapján értékeld."}
6. Játékvezetői stílus (bírói stáb szigorúsága, lapok gyakorisága, engedékeny testi kontaktus): {ctx["jatekvezetoi_stilus"] or "A rendelkezésre álló rekordok, jegyzetek és külső források alapján értékeld."}

Friss jegyzetek:
{notes_text}

Külső eredmény- és formafiók (legújabb meccsek / előző 10 meccs):
{chr(10).join(web_lines) if web_lines else "Nincs külső találat."}

Feladat: Használd az előző 10 meccs formáját és a legújabb sporteredményeket a 6 tényező értékeléséhez, határozd meg a home_delta és away_delta értékeket, és adj rövid összefoglalót, amelyben utalsz az előző 10 meccses formára is. Ne találj ki valószínűségeket.
Válaszolj pontosan ilyen JSON formátumban:
{{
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
  "elemzes": "rövid indoklás az előző 10 meccs formájával"
}}
"""
    try:
        client = get_groq_client(api_key=api_key)
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0.1,
            max_tokens=600,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "Strukturált sportelemző paraméter-kinyerő vagy, aki a legújabb sporteredményeket és különösen az előző 10 meccs formáját, valamint mind a hat tényezőt figyelembe veszi. Csak JSON-t adj vissza.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        raw_factors = data.get("tenyezo_hatasok") if isinstance(data.get("tenyezo_hatasok"), dict) else {}
        factor_impacts: dict[str, float] = {}
        for key in CONTEXT_KEYS:
            val = raw_factors.get(key, 0.0)
            try:
                fval = max(-1.5, min(1.5, float(val or 0.0)))
            except Exception:
                fval = 0.0
            factor_impacts[key] = round(fval, 4)

        net_from_factors = sum(factor_impacts.values())
        if "home_delta" in data and data.get("home_delta") is not None:
            h_delta = max(-2.5, min(2.5, float(data.get("home_delta") or 0.0)))
        else:
            h_delta = max(-2.5, min(2.5, net_from_factors * 0.6))

        if "away_delta" in data and data.get("away_delta") is not None:
            a_delta = max(-2.5, min(2.5, float(data.get("away_delta") or 0.0)))
        else:
            a_delta = max(-2.5, min(2.5, -net_from_factors * 0.4))

        summary = str(data.get("elemzes", "")).strip() or "Modellalapú becslés az előző 10 meccs formájával."
        return (
            round(base_home_metric + h_delta, 4),
            round(base_away_metric + a_delta, 4),
            summary,
            factor_impacts,
        )
    except Exception as e:
        empty_impacts = {key: 0.0 for key in CONTEXT_KEYS}
        return (
            base_home_metric,
            base_away_metric,
            f"Alapmodell aktív (LLM-módosító kihagyva: {type(e).__name__}).",
            empty_impacts,
        )


def estimate_options_with_ai(
    sport: str,
    options: list[str],
    home_metric: float,
    away_metric: float,
    mutually_exclusive: bool = True,
    match_context: dict[str, str] | None = None,
    api_key: str | None = None,
    model_name: str = "qwen/qwen3.8-27b",
) -> tuple[list[float | None], str, dict[str, object]]:
    time_ctx = get_current_time_context()
    norm_ctx = normalize_match_context(match_context)
    active_items = [(idx, opt.strip()) for idx, opt in enumerate(options[:6]) if opt.strip()]
    result: list[float | None] = [None] * 6

    if not active_items:
        return result, "Nem adtál meg kitöltött opciót.", {
            "adj_home": home_metric,
            "adj_away": away_metric,
            "checked_at": time_ctx["iso_local"],
            "match_context": norm_ctx,
            "tenyezo_hatasok": {key: 0.0 for key in CONTEXT_KEYS},
        }

    active_texts = [text for _, text in active_items]
    recent_matches = load_recent_matches(sport, active_texts, days_lookback=90, limit=10)
    notes_text = load_recent_notes(sport, active_texts, days_lookback=30)
    web_records = search_structured_web(
        query=" ".join(active_texts).strip(),
        sport=sport,
        as_of_date=time_ctx["date_local"],
        as_of_iso=time_ctx["iso_local"],
        max_results=10,
    )

    adj_home, adj_away, summary, factor_impacts = extract_hybrid_adjustments(
        sport=sport,
        active_texts=active_texts,
        base_home_metric=home_metric,
        base_away_metric=away_metric,
        recent_matches=recent_matches,
        notes_text=notes_text,
        web_records=web_records,
        time_ctx=time_ctx,
        match_context=norm_ctx,
        api_key=api_key,
        model_name=model_name,
    )

    raw_probs = compute_sport_probabilities(
        sport=sport,
        home_strength=adj_home,
        away_strength=adj_away,
        num_options=len(active_texts),
    )
    final_probs = normalize_probabilities(raw_probs, mutually_exclusive=mutually_exclusive)

    for pos, (orig_idx, _) in enumerate(active_items):
        result[orig_idx] = round(final_probs[pos] * 100.0, 1)

    return result, summary, {
        "adj_home": adj_home,
        "adj_away": adj_away,
        "checked_at": time_ctx["iso_local"],
        "match_context": norm_ctx,
        "tenyezo_hatasok": factor_impacts,
        "last_10_matches_count": len(recent_matches[:10]),
    }

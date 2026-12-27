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
    max_results: int = 5,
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
        "q": f"{query} {eff_date}".strip(),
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
    days_lookback: int = 14,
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
            LIMIT 15
            """,
            (sport, cutoff),
        ).fetchall()

    if not rows:
        return "Nincs friss mentett jegyzet."

    tokens = {w.lower() for o in active_options for w in o.split() if len(w) > 2}
    matched = [
        f"[{rec_at[:16]} | {topic}] {content[:180]}"
        for rec_at, topic, content in rows
        if not tokens or any(t in content.lower() or t in topic.lower() for t in tokens)
    ]
    selected = matched[:5] or [f"[{rec_at[:16]} | {topic}] {content[:180]}" for rec_at, topic, content in rows[:3]]
    return "\n".join(selected)


def extract_hybrid_adjustments(
    sport: str,
    active_texts: list[str],
    base_home_metric: float,
    base_away_metric: float,
    recent_matches: list[dict],
    notes_text: str,
    web_records: list[dict],
    time_ctx: dict[str, str],
    api_key: str | None = None,
    model_name: str = "qwen/qwen3.8-27b",
) -> tuple[float, float, str]:
    match_lines = [
        f"{m['match_date']} | {m['league']} | {m['home_team']} ({m['home_metric']}) vs {m['away_team']} ({m['away_metric']}) | hiányzók: {m['injuries']} | forma: {m['form_summary']}"
        for m in recent_matches
    ]
    web_lines = [f"[{r['source']} @ {r.get('timestamp', '')}] {r['text']}" for r in web_records]

    prompt = f"""
Aktuális pontos idő: {time_ctx["iso_local"]} (Dátum: {time_ctx["date_local"]}, Idő: {time_ctx["time_local"]})
Sportág: {sport}
Opciók: {", ".join(active_texts)}
Alap mutatók: hazai={base_home_metric}, vendég={base_away_metric}

Friss strukturált meccsrekordok:
{chr(10).join(match_lines) if match_lines else "Nincs rekord."}

Friss jegyzetek:
{notes_text}

Külső források:
{chr(10).join(web_lines) if web_lines else "Nincs külső találat."}

Feladat: Számolj reális módosítókat az aktuális időponthoz viszonyított hírek, hiányzók és forma alapján a hazai és vendég mutatóra, valamint adj rövid összefoglalót. Ne találj ki valószínűségeket.
Válaszolj pontosan ilyen JSON formátumban:
{{"home_delta": 0.0, "away_delta": 0.0, "elemzes": "rövid indoklás"}}
"""
    try:
        client = get_groq_client(api_key=api_key)
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0.1,
            max_tokens=300,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": "Strukturált sportelemző paraméter-kinyerő vagy. Csak JSON-t adj vissza.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        h_delta = max(-2.5, min(2.5, float(data.get("home_delta", 0.0) or 0.0)))
        a_delta = max(-2.5, min(2.5, float(data.get("away_delta", 0.0) or 0.0)))
        summary = str(data.get("elemzes", "")).strip() or "Modellalapú becslés friss paraméterekkel."
        return round(base_home_metric + h_delta, 4), round(base_away_metric + a_delta, 4), summary
    except Exception as e:
        return base_home_metric, base_away_metric, f"Alapmodell aktív (LLM-módosító kihagyva: {type(e).__name__})."


def estimate_options_with_ai(
    sport: str,
    options: list[str],
    home_metric: float,
    away_metric: float,
    mutually_exclusive: bool = True,
    api_key: str | None = None,
    model_name: str = "qwen/qwen3.8-27b",
) -> tuple[list[float | None], str, dict[str, object]]:
    time_ctx = get_current_time_context()
    active_items = [(idx, opt.strip()) for idx, opt in enumerate(options[:6]) if opt.strip()]
    result: list[float | None] = [None] * 6

    if not active_items:
        return result, "Nem adtál meg kitöltött opciót.", {
            "adj_home": home_metric,
            "adj_away": away_metric,
            "checked_at": time_ctx["iso_local"],
        }

    active_texts = [text for _, text in active_items]
    recent_matches = load_recent_matches(sport, active_texts)
    notes_text = load_recent_notes(sport, active_texts)
    web_records = search_structured_web(
        query=" ".join(active_texts).strip(),
        sport=sport,
        as_of_date=time_ctx["date_local"],
        as_of_iso=time_ctx["iso_local"],
    )

    adj_home, adj_away, summary = extract_hybrid_adjustments(
        sport=sport,
        active_texts=active_texts,
        base_home_metric=home_metric,
        base_away_metric=away_metric,
        recent_matches=recent_matches,
        notes_text=notes_text,
        web_records=web_records,
        time_ctx=time_ctx,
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
    }

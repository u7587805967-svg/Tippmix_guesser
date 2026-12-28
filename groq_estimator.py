import json
import os
from datetime import datetime, timezone
import streamlit as st
from groq import Groq
from model import compute_sport_probabilities, normalize_probabilities
from web_engine import search_structured_web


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


def normalize_match_context(match_context: dict[str, str] | None) -> dict[str, str]:
    src = match_context or {}
    return {key: str(src.get(key, "") or "").strip() for key in CONTEXT_KEYS}


def _option_occurrence_probs(
    sport: str,
    active_texts: list[str],
    adj_home: float,
    adj_away: float,
    mutually_exclusive: bool,
) -> list[float]:
    if mutually_exclusive:
        raw_probs = compute_sport_probabilities(
            sport=sport,
            home_strength=adj_home,
            away_strength=adj_away,
            num_options=len(active_texts),
        )
        return normalize_probabilities(raw_probs, mutually_exclusive=True)

    if sport == "Labdarúgás":
        base_1x2 = compute_sport_probabilities(
            sport="Labdarúgás",
            home_strength=adj_home,
            away_strength=adj_away,
            num_options=3,
        )
        p_h, p_d, p_v = base_1x2[0], base_1x2[1], base_1x2[2]
    else:
        base_2w = compute_sport_probabilities(
            sport="Kosárlabda",
            home_strength=adj_home,
            away_strength=adj_away,
            num_options=2,
        )
        p_h, p_d, p_v = base_2w[0], 0.0, base_2w[1]

    out: list[float] = []
    for idx, txt in enumerate(active_texts):
        low = txt.lower()
        if any(k in low for k in ("döntetlen", "x", "draw")):
            p = p_d if sport == "Labdarúgás" else 0.15
        elif any(k in low for k in ("hazai", "1", "home", "nyer")):
            p = p_h
        elif any(k in low for k in ("vendég", "2", "away")):
            p = p_v
        else:
            p = p_h if idx == 0 else (p_v if idx == 1 else max(0.05, min(0.95, 0.5 + (adj_home - adj_away) * 0.1)))
        out.append(max(0.0, min(1.0, float(p))))
    return normalize_probabilities(out, mutually_exclusive=False)


def extract_hybrid_adjustments(
    sport: str,
    active_texts: list[str],
    base_home_metric: float,
    base_away_metric: float,
    web_records: list[dict],
    time_ctx: dict[str, str],
    match_context: dict[str, str] | None = None,
    api_key: str | None = None,
    model_name: str = "qwen/qwen3.8-27b",
) -> tuple[float, float, str, dict[str, float]]:
    ctx = normalize_match_context(match_context)
    web_lines = [f"[{r['source']} @ {r.get('timestamp', '')}] {r['text']}" for r in web_records[:10]]

    prompt = f"""
Aktuális pontos idő: {time_ctx["iso_local"]} (Dátum: {time_ctx["date_local"]}, Idő: {time_ctx["time_local"]})
Sportág: {sport}
Opciók: {", ".join(active_texts)}
Alap mutatók: hazai={base_home_metric}, vendég={base_away_metric}

Kötelezően értékelendő meccs előtti és környezeti tényezők:
1. Forma és pszichés állapot (különösen az előző 10 meccs eredményei, győzelmi/vereségi/döntetlen széria, gól-/pontteljesítmény, önbizalom, nyomás, kiesés/bajnoki cím/rangadó/tét nélküli meccs): {ctx["forma_es_psziches_allapot"] or "Az internetes forrásokból beolvasott legújabb eredmények és az előző 10 meccs formája alapján értékeld."}
2. Naptár, utazás és pihenőidő (meccsek közötti napok, kupaterhelés, utazás, időeltolódás): {ctx["naptar_utazas_pihenoido"] or "Az internetes források alapján értékeld."}
3. Edzői taktika és rotáció (felállás, letámadás intenzitása, kontra/labdabirtoklás, alapemberek pihentetése): {ctx["edzoi_taktika_rotacio"] or "Az internetes források alapján értékeld."}
4. Öltözői és klubon belüli háttér (edzőváltás, csapategység/feszültség, átigazolási pletykák, fizetési gondok, szurkolói bojkott): {ctx["oltozoi_es_klub_hatter"] or "Az internetes források alapján értékeld."}
5. Helyszín, pálya és környezet (hazai pálya/szurkolók, borítás/gyep állapota, magaslati levegő, időjárás): {ctx["helyszin_palya_kornyezet"] or "Az internetes források alapján értékeld."}
6. Játékvezetői stílus (bírói stáb szigorúsága, lapok gyakorisága, engedékeny testi kontaktus): {ctx["jatekvezetoi_stilus"] or "Az internetes források alapján értékeld."}

Internetről beolvasott élő források (legújabb sporteredmények / előző 10 meccs / nyílt adatforrások / weblapadatok):
{chr(10).join(web_lines) if web_lines else "Nincs külső találat."}

Feladat: Használd az internetről beolvasott legújabb sporteredményeket és az előző 10 meccs formáját a 6 tényező értékeléséhez, határozd meg a home_delta és away_delta értékeket, és adj rövid összefoglalót, amelyben utalsz az előző 10 meccses formára is. Ne találj ki valószínűségeket.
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
                    "content": "Strukturált sportelemző paraméter-kinyerő vagy, aki az internetről beolvasott legújabb sporteredményeket és különösen az előző 10 meccs formáját, valamint mind a hat tényezőt figyelembe veszi. Csak JSON-t adj vissza.",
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

        summary = str(data.get("elemzes", "")).strip() or "Modellalapú becslés az elérhető adatok alapján."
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
    mutually_exclusive: bool = False,
    match_context: dict[str, str] | None = None,
    api_key: str | None = None,
    model_name: str = "qwen/qwen3.8-27b",
    feed_urls: list[str] | None = None,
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
    web_records = search_structured_web(
        query=" ".join(active_texts).strip(),
        sport=sport,
        as_of_date=time_ctx["date_local"],
        as_of_iso=time_ctx["iso_local"],
        max_results=10,
        feed_urls=feed_urls,
    )

    adj_home, adj_away, summary, factor_impacts = extract_hybrid_adjustments(
        sport=sport,
        active_texts=active_texts,
        base_home_metric=home_metric,
        base_away_metric=away_metric,
        web_records=web_records,
        time_ctx=time_ctx,
        match_context=norm_ctx,
        api_key=api_key,
        model_name=model_name,
    )

    final_probs = _option_occurrence_probs(
        sport=sport,
        active_texts=active_texts,
        adj_home=adj_home,
        adj_away=adj_away,
        mutually_exclusive=mutually_exclusive,
    )

    for pos, (orig_idx, _) in enumerate(active_items):
        result[orig_idx] = round(final_probs[pos] * 100.0, 1)

    return result, summary, {
        "adj_home": adj_home,
        "adj_away": adj_away,
        "checked_at": time_ctx["iso_local"],
        "match_context": norm_ctx,
        "tenyezo_hatasok": factor_impacts,
        "live_records_count": len(web_records),
    }

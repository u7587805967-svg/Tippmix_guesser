import concurrent.futures
import csv
import io
import json
import os
import re
import urllib.parse
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from bs4 import BeautifulSoup
import httpx
from rank_bm25 import BM25Okapi
import streamlit as st
from groq import Groq
from model import compute_sport_probabilities, normalize_probabilities

try:
    from duckduckgo_search import DDGS
    HAS_DDGS = True
except Exception:
    HAS_DDGS = False

try:
    import trafilatura
    HAS_TRAFILATURA = True
except Exception:
    HAS_TRAFILATURA = False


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


def get_live_feed_urls(feed_urls: list[str] | None = None) -> list[str]:
    if feed_urls:
        return [str(u).strip() for u in feed_urls if str(u).strip()]

    raw_sources: list[str] = []
    for env_key in ("SPORTS_FEED_URLS", "SPORTS_WEB_URLS", "SPORTS_DATA_URL"):
        try:
            sec_val = st.secrets.get(env_key, "")
            if isinstance(sec_val, (list, tuple)):
                raw_sources.extend(str(x).strip() for x in sec_val if str(x).strip())
            elif str(sec_val).strip():
                raw_sources.extend(part.strip() for part in str(sec_val).split(",") if part.strip())
        except Exception:
            pass
        env_val = os.getenv(env_key, "").strip()
        if env_val:
            raw_sources.extend(part.strip() for part in env_val.split(",") if part.strip())

    seen: set[str] = set()
    ordered: list[str] = []
    for u in raw_sources:
        if u not in seen:
            seen.add(u)
            ordered.append(u)
    return ordered


def _fetch_raw_url(url: str, eff_iso: str, api_key: str = "") -> str:
    headers = {
        "Accept": "application/json, text/csv, text/plain, text/html, */*",
        "User-Agent": "Mozilla/5.0",
        "X-As-Of-Timestamp": eff_iso,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-API-Key"] = api_key

    req = Request(url, headers=headers)
    with urlopen(req, timeout=8) as resp:
        raw_bytes = resp.read()
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw_bytes.decode(charset, errors="replace")


def _parse_payload_records(raw_text: str, source_label: str, eff_iso: str, max_results: int) -> list[dict]:
    stripped = raw_text.lstrip()
    if not stripped:
        return []

    if stripped.startswith("{") or stripped.startswith("["):
        try:
            payload = json.loads(stripped)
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
                        "source": str(item.get("source") or source_label),
                        "timestamp": str(item.get("updated_at") or item.get("date") or eff_iso),
                        "text": cleaned[:300],
                    })
            if records:
                return records
        except Exception:
            pass

    if "<html" in stripped.lower() or "<!doctype html" in stripped.lower() or "<body" in stripped.lower():
        no_script = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", stripped, flags=re.S | re.I)
        plain = re.sub(r"<[^>]+>", " ", no_script)
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in plain.splitlines()]
        meaningful = [ln for ln in lines if len(ln) >= 8]
        return [
            {
                "source": source_label,
                "timestamp": eff_iso,
                "text": ln[:300],
            }
            for ln in meaningful[:max_results]
        ]

    if "," in stripped or ";" in stripped:
        delimiter = ";" if stripped.splitlines()[0].count(";") > stripped.splitlines()[0].count(",") else ","
        try:
            reader = csv.DictReader(io.StringIO(stripped), delimiter=delimiter)
            csv_records: list[dict] = []
            for row in reader:
                if not isinstance(row, dict):
                    continue
                vals = [f"{k}: {str(v).strip()}" for k, v in row.items() if k and str(v or "").strip()]
                if vals:
                    csv_records.append({
                        "source": source_label,
                        "timestamp": str(row.get("date") or row.get("updated_at") or eff_iso),
                        "text": " | ".join(vals)[:300],
                    })
                if len(csv_records) >= max_results:
                    break
            if csv_records:
                return csv_records
        except Exception:
            pass

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in stripped.splitlines() if ln.strip()]
    return [
        {
            "source": source_label,
            "timestamp": eff_iso,
            "text": ln[:300],
        }
        for ln in lines[:max_results]
    ]


def _sport_keresesi_kifejezesek(query: str, sport: str = "") -> list[str]:
    base = query.strip()
    if sport == "Labdarúgás":
        sport_tag = "football soccer results last 10 matches form"
    elif sport == "Kosárlabda":
        sport_tag = "basketball results last 10 games form"
    else:
        sport_tag = "sports results last 10 matches form"

    variants = [
        f"{base} {sport_tag}".strip(),
        f"{base} latest scores standings form".strip(),
    ]
    seen: list[str] = []
    for v in variants:
        if v and v not in seen:
            seen.append(v)
    return seen


def _bing_ingyenes_kereses(query: str, max_results: int = 5) -> list[dict]:
    results: list[dict] = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept-Language": "hu-HU,hu;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    encoded_query = urllib.parse.quote(query)
    search_url = f"https://www.bing.com/search?q={encoded_query}"

    try:
        with httpx.Client(timeout=5, follow_redirects=True, headers=headers) as client:
            resp = client.get(search_url)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                items = soup.find_all("li", class_="b_algo")
                for item in items[:max_results]:
                    h2 = item.find("h2")
                    if not h2:
                        continue
                    a_tag = h2.find("a")
                    if not a_tag or not a_tag.get("href"):
                        continue

                    title = a_tag.get_text(strip=True)
                    link = a_tag["href"]
                    snippet_elem = item.find("p") or item.find("div", class_="b_caption")
                    snippet = snippet_elem.get_text(strip=True) if snippet_elem else ""

                    if link.startswith("http"):
                        results.append({
                            "title": title,
                            "url": link,
                            "snippet": snippet,
                        })
    except Exception:
        pass
    return results


def _letolt_es_tisztit_html(url: str, timeout: int = 6) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "hu-HU,hu;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers, verify=False) as http_client:
            resp = http_client.get(url)
            content_type = resp.headers.get("content-type", "").lower()
            if "text/html" not in content_type and "text/plain" not in content_type:
                return ""
            if resp.status_code != 200:
                return ""

            html_content = resp.text
            if HAS_TRAFILATURA:
                extracted = trafilatura.extract(
                    html_content,
                    include_comments=False,
                    include_tables=True,
                    favor_precision=True,
                )
                if extracted and len(extracted.strip()) > 120:
                    return extracted.strip()

            soup = BeautifulSoup(html_content, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "iframe", "noscript", "svg"]):
                tag.extract()

            main_content = soup.find("main") or soup.find("article") or soup.find("body")
            if main_content:
                paragraphs = [elem.get_text(" ", strip=True) for elem in main_content.find_all(["p", "h1", "h2", "h3", "li", "td"])]
                return "\n".join([p for p in paragraphs if len(p) > 20])
    except Exception:
        pass
    return ""


def _bm25_pontszam(query: str, szoveg: str) -> float:
    tokens = [w for w in szoveg.lower().split() if w]
    q_tokens = [w for w in query.lower().split() if w]
    if not tokens or not q_tokens:
        return 0.0
    bm25 = BM25Okapi([tokens])
    scores = bm25.get_scores(q_tokens)
    return float(scores[0]) if len(scores) > 0 else 0.0


def _kiemel_relevans_ablakokat(query: str, full_text: str, max_chars: int = 1800) -> str:
    sentences = re.split(r"(?<=[.!?])\s+|\n+", full_text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]
    if not sentences:
        return full_text[:max_chars]

    windows: list[str] = []
    window_size = 2
    for i in range(0, max(1, len(sentences) - window_size + 1)):
        chunk = " ".join(sentences[i : i + window_size])
        if len(chunk) > 30:
            windows.append(chunk)

    if not windows:
        return full_text[:max_chars]

    q_words = {w.lower() for w in query.split() if len(w) > 2}
    scored_windows: list[tuple[float, str]] = []
    for chunk in windows:
        c_low = chunk.lower()
        overlap = sum(1 for w in q_words if w in c_low)
        score = _bm25_pontszam(query, chunk) + (overlap * 1.5)
        scored_windows.append((score, chunk))

    scored_windows.sort(key=lambda x: x[0], reverse=True)
    selected: list[str] = []
    total_len = 0
    seen: set[str] = set()

    for _, chunk in scored_windows:
        if chunk in seen:
            continue
        if total_len + len(chunk) > max_chars:
            break
        selected.append(chunk)
        seen.add(chunk)
        total_len += len(chunk)

    return "\n\n[...] ".join(selected) if selected else full_text[:max_chars]


def _sport_web_kereses(query: str, sport: str, eff_iso: str, max_sources: int = 10) -> list[dict]:
    search_queries = _sport_keresesi_kifejezesek(query, sport=sport)
    raw_results: list[dict] = []
    seen_urls: set[str] = set()

    for q_idx, sq in enumerate(search_queries):
        if HAS_DDGS:
            try:
                with DDGS() as ddgs:
                    for rank, r in enumerate(ddgs.text(sq, max_results=4)):
                        url = r.get("href")
                        if url and url not in seen_urls:
                            seen_urls.add(url)
                            raw_results.append({
                                "title": r.get("title", ""),
                                "url": url,
                                "snippet": r.get("body", ""),
                                "initial_rank": rank,
                                "query_idx": q_idx,
                            })
            except Exception:
                pass

        if len(raw_results) < 8:
            for rank, b_item in enumerate(_bing_ingyenes_kereses(sq, max_results=4)):
                url = b_item["url"]
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    raw_results.append({
                        "title": b_item["title"],
                        "url": url,
                        "snippet": b_item["snippet"],
                        "initial_rank": rank + 1,
                        "query_idx": q_idx,
                    })

    if not raw_results:
        return []

    fetched_data: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        future_to_item = {
            executor.submit(_letolt_es_tisztit_html, item["url"]): item
            for item in raw_results[:8]
        }
        for future in concurrent.futures.as_completed(future_to_item):
            item = future_to_item[future]
            try:
                page_text = future.result()
            except Exception:
                page_text = ""

            if len(page_text) > 100:
                content = _kiemel_relevans_ablakokat(query, page_text, max_chars=1800)
            else:
                content = item["snippet"]

            bm25_score = _bm25_pontszam(query, f"{item['title']} {content}")
            rrf_score = 1.0 / (60 + item["initial_rank"])
            fetched_data.append({
                "source": item["title"] or item["url"],
                "timestamp": eff_iso,
                "text": content[:300],
                "score": bm25_score + (rrf_score * 15.0),
            })

    fetched_data.sort(key=lambda x: x["score"], reverse=True)
    return [
        {
            "source": item["source"],
            "timestamp": item["timestamp"],
            "text": item["text"],
        }
        for item in fetched_data[:max_sources]
    ]


def search_structured_web(
    query: str,
    sport: str = "",
    as_of_date: str = "",
    as_of_iso: str = "",
    max_results: int = 10,
    api_url: str | None = None,
    api_key: str | None = None,
    feed_urls: list[str] | None = None,
) -> list[dict]:
    base_url, resolved_key = get_sports_api_config(api_url=api_url, api_key=api_key)
    extra_urls = get_live_feed_urls(feed_urls=feed_urls)

    time_ctx = get_current_time_context()
    eff_date = as_of_date or time_ctx["date_local"]
    eff_iso = as_of_iso or time_ctx["iso_local"]

    target_urls: list[tuple[str, str]] = []
    if base_url:
        params = {
            "q": f"{query} last 10 matches form results {eff_date}".strip(),
            "sport": sport,
            "date": eff_date,
            "as_of": eff_iso,
            "limit": max_results,
        }
        separator = "&" if "?" in base_url else "?"
        target_urls.append((f"{base_url}{separator}{urlencode(params)}", "sports_api"))

    for idx, u in enumerate(extra_urls, start=1):
        target_urls.append((u, f"web_feed_{idx}"))

    records: list[dict] = []
    for full_url, src_name in target_urls:
        try:
            raw_text = _fetch_raw_url(full_url, eff_iso=eff_iso, api_key=resolved_key)
            parsed = _parse_payload_records(raw_text, source_label=src_name, eff_iso=eff_iso, max_results=max_results)
            records.extend(parsed)
        except Exception:
            continue
        if len(records) >= max_results:
            break

    if len(records) < max_results and query.strip():
        web_fallback = _sport_web_kereses(
            query=query,
            sport=sport,
            eff_iso=eff_iso,
            max_sources=max_results - len(records),
        )
        records.extend(web_fallback)

    return records[:max_results]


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

Internetről beolvasott élő források (legújabb sporteredmények / előző 10 meccs / weblapadatok):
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

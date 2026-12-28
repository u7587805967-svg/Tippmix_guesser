import concurrent.futures
import csv
import io
import json
import os
import re
import urllib.parse
from datetime import datetime
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from bs4 import BeautifulSoup
import httpx
from rank_bm25 import BM25Okapi
import streamlit as st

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


def _aktualis_szezon_infok(now: datetime | None = None) -> dict[str, str]:
    dt = now or datetime.now()
    year = dt.year
    if dt.month >= 7:
        start_y, end_y = year, year + 1
    else:
        start_y, end_y = year - 1, year

    return {
        "current_year": str(year),
        "prev_year": str(year - 1),
        "season_short": f"{str(start_y)[-2:]}{str(end_y)[-2:]}",
        "season_dash": f"{start_y}-{str(end_y)[-2:]}",
        "nba_season_year": str(end_y),
    }


def _get_football_urls(now: datetime | None = None) -> tuple[str, ...]:
    s = _aktualis_szezon_infok(now)
    return (
        f"https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data/ENG_1_premier-league/results_{s['season_short']}.csv",
        f"https://cdn.jsdelivr.net/gh/oladeeayo/open-matchday@master/data/ENG_1_premier-league/results_{s['season_short']}.csv",
        "https://fbref.com/en/comps/9/schedule/Premier-League-Scores-and-Fixtures",
        "https://fbref.com/en/comps/9/Premier-League-Stats",
        f"https://www.football-data.co.uk/mmz4281/{s['season_short']}/E0.csv",
        f"https://www.football-data.co.uk/mmz4281/{s['season_short']}/SP1.csv",
    )


def _get_basketball_urls(now: datetime | None = None) -> tuple[str, ...]:
    s = _aktualis_szezon_infok(now)
    return (
        f"https://www.basketball-reference.com/leagues/NBA_{s['nba_season_year']}_games.html",
        f"https://www.basketball-reference.com/leagues/NBA_{s['nba_season_year']}_standings.html",
        f"https://www.basketball-reference.com/leagues/NBA_{s['nba_season_year']}_ratings.html",
        f"https://www.basketball-reference.com/leagues/NBA_{s['nba_season_year']}_games-december.html",
    )


def _get_archive_urls(sport: str = "") -> tuple[str, ...]:
    extra: list[str] = []
    for key in ("SPORTS_ARCHIVE_URLS", "SPORTS_FEED_URLS", "SPORTS_WEB_URLS"):
        try:
            val = st.secrets.get(key, "")
            if isinstance(val, (list, tuple)):
                extra.extend(str(x).strip() for x in val if str(x).strip())
            elif str(val).strip():
                extra.extend(p.strip() for p in str(val).split(",") if p.strip())
        except Exception:
            pass
        env_val = os.getenv(key, "").strip()
        if env_val:
            extra.extend(p.strip() for p in env_val.split(",") if p.strip())

    fb_urls = list(_get_football_urls())
    bb_urls = list(_get_basketball_urls())

    if sport == "Labdarúgás":
        defaults = fb_urls
    elif sport == "Kosárlabda":
        defaults = bb_urls
    else:
        defaults = fb_urls + bb_urls

    combined: list[str] = []
    for u in extra + defaults:
        if u and u not in combined:
            combined.append(u)
    return tuple(combined)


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
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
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


def _extract_query_terms(query: str) -> list[str]:
    cleaned = re.sub(
        r"\b(hazai|vendég|vendeg|döntetlen|dontetlen|nyer|győzelem|gyozelem|opció|opcio|1x2|win|draw|home|away)\b",
        " ",
        query.lower(),
        flags=re.I,
    )
    tokens = [w.strip(" ,.;:!?()[]{}\"'") for w in cleaned.split()]
    return [t for t in tokens if len(t) > 1]


def _recency_key(record: dict) -> str:
    ts = str(record.get("timestamp", "") or "")
    m = re.search(r"\b(20\d{2}[-/]\d{2}[-/]\d{2})\b", ts)
    if m:
        return m.group(1).replace("/", "-")
    m2 = re.search(r"\b(20\d{2}[-/]\d{2}[-/]\d{2})\b", str(record.get("text", "") or ""))
    if m2:
        return m2.group(1).replace("/", "-")
    return ts


def _filter_records_by_query(records: list[dict], query: str, max_results: int) -> list[dict]:
    terms = _extract_query_terms(query)
    if not terms:
        ordered = sorted(records, key=_recency_key, reverse=True)
        return ordered[:max_results]
    matched = [
        r for r in records
        if any(term in f"{r.get('source', '')} {r.get('text', '')}".lower() for term in terms)
    ]
    pool = matched if matched else records
    ordered = sorted(pool, key=_recency_key, reverse=True)
    return ordered[:max_results]


def _parse_payload_records(
    raw_text: str,
    source_label: str,
    eff_iso: str,
    max_results: int,
    query: str = "",
) -> list[dict]:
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
                    else (
                        payload.get("matches")
                        if isinstance(payload, dict) and isinstance(payload.get("matches"), list)
                        else (payload if isinstance(payload, list) else [])
                    )
                )
            )
            records: list[dict] = []
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                summary_text = (
                    item.get("summary")
                    or item.get("text")
                    or item.get("description")
                    or item.get("form")
                    or f"{item.get('home_team', '')} vs {item.get('away_team', '')} {item.get('score', '')} ({item.get('date', '')})"
                )
                cleaned = str(summary_text).strip()
                if cleaned:
                    records.append({
                        "source": str(item.get("source") or source_label),
                        "timestamp": str(item.get("updated_at") or item.get("date") or eff_iso),
                        "text": cleaned[:300],
                    })
            if records:
                return _filter_records_by_query(records, query, max_results)
        except Exception:
            pass

    if "," in stripped or ";" in stripped:
        first_line = stripped.splitlines()[0]
        delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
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
                        "timestamp": str(row.get("Date") or row.get("date") or row.get("updated_at") or eff_iso),
                        "text": " | ".join(vals)[:300],
                    })
            if csv_records:
                return _filter_records_by_query(csv_records, query, max_results)
        except Exception:
            pass

    if "<html" in stripped.lower() or "<!doctype html" in stripped.lower() or "<body" in stripped.lower():
        soup = BeautifulSoup(stripped, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "iframe", "noscript", "svg"]):
            tag.extract()

        html_records: list[dict] = []
        for tr in soup.find_all("tr"):
            cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)).strip() for td in tr.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if len(cells) >= 2:
                line = " | ".join(cells)
                if len(line) >= 8:
                    html_records.append({
                        "source": source_label,
                        "timestamp": eff_iso,
                        "text": line[:300],
                    })

        if not html_records:
            main_content = soup.find("main") or soup.find("article") or soup.find("body")
            if main_content:
                for elem in main_content.find_all(["p", "h1", "h2", "h3", "li"]):
                    line = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
                    if len(line) >= 12:
                        html_records.append({
                            "source": source_label,
                            "timestamp": eff_iso,
                            "text": line[:300],
                        })

        return _filter_records_by_query(html_records, query, max_results)

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in stripped.splitlines() if ln.strip()]
    text_records = [
        {
            "source": source_label,
            "timestamp": eff_iso,
            "text": ln[:300],
        }
        for ln in lines
    ]
    return _filter_records_by_query(text_records, query, max_results)


def _sport_keresesi_kifejezesek(query: str, sport: str = "", as_of_date: str = "") -> list[str]:
    terms = _extract_query_terms(query)
    subject = " ".join(terms).strip() or query.strip()
    s = _aktualis_szezon_infok()
    date_tag = as_of_date.strip() or s["current_year"]
    period_tag = f"{s['prev_year']} {s['current_year']} {s['season_dash']} {date_tag}".strip()

    if sport == "Labdarúgás":
        sport_terms = f"football soccer {period_tag} results last 10 matches form"
    elif sport == "Kosárlabda":
        sport_terms = f"basketball {period_tag} results last 10 games form"
    else:
        sport_terms = f"sports {period_tag} results last 10 matches form"

    variants = [
        f"{subject} {sport_terms}".strip(),
        f"{subject} latest scores standings form {date_tag}".strip(),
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
            if resp.status_code != 200:
                return ""
            if not any(t in content_type for t in ("text/html", "text/plain", "text/csv", "application/json")):
                return ""

            raw_text = resp.text
            if "text/csv" in content_type or "application/json" in content_type:
                lines = raw_text.splitlines()
                tail_text = "\n".join(lines[:1] + lines[-250:]) if len(lines) > 251 else raw_text
                return tail_text[:6000]

            if HAS_TRAFILATURA:
                extracted = trafilatura.extract(
                    raw_text,
                    include_comments=False,
                    include_tables=True,
                    favor_precision=True,
                )
                if extracted and len(extracted.strip()) > 100:
                    return extracted.strip()

            soup = BeautifulSoup(raw_text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "iframe", "noscript", "svg"]):
                tag.extract()

            parts: list[str] = []
            for tr in soup.find_all("tr"):
                cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)).strip() for td in tr.find_all(["th", "td"])]
                cells = [c for c in cells if c]
                if len(cells) >= 2:
                    parts.append(" | ".join(cells))

            main_content = soup.find("main") or soup.find("article") or soup.find("body")
            if main_content:
                for elem in main_content.find_all(["p", "h1", "h2", "h3", "li"]):
                    txt = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
                    if len(txt) > 20:
                        parts.append(txt)

            return "\n".join(parts)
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
    sentences = [s.strip() for s in sentences if len(s.strip()) > 12]
    if not sentences:
        return full_text[:max_chars]

    windows: list[str] = []
    window_size = 2
    for i in range(0, max(1, len(sentences) - window_size + 1)):
        chunk = " ".join(sentences[i : i + window_size])
        if len(chunk) > 25:
            windows.append(chunk)

    if not windows:
        return full_text[:max_chars]

    s = _aktualis_szezon_infok()
    recent_years = {s["current_year"], s["prev_year"], s["nba_season_year"]}
    q_words = set(_extract_query_terms(query)) or {w.lower() for w in query.split() if len(w) > 2}
    scored_windows: list[tuple[float, str]] = []
    for chunk in windows:
        c_low = chunk.lower()
        overlap = sum(1 for w in q_words if w in c_low)
        recency_bonus = 2.5 if any(yr in c_low for yr in recent_years) else 0.0
        score = _bm25_pontszam(query, chunk) + (overlap * 2.0) + recency_bonus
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


def _nyilt_sport_adattar_kereses(query: str, sport: str, eff_iso: str, max_sources: int = 6) -> list[dict]:
    candidates = list(_get_archive_urls(sport=sport))

    records: list[dict] = []
    for idx, url in enumerate(candidates, start=1):
        try:
            raw_text = _fetch_raw_url(url, eff_iso=eff_iso)
            parsed = _parse_payload_records(
                raw_text=raw_text,
                source_label=f"open_sport_archive_{idx}",
                eff_iso=eff_iso,
                max_results=max_sources,
                query=query,
            )
            records.extend(parsed)
        except Exception:
            continue
        if len(records) >= max_sources:
            break

    return records[:max_sources]


def _sport_web_kereses(query: str, sport: str, eff_date: str, eff_iso: str, max_sources: int = 10) -> list[dict]:
    search_queries = _sport_keresesi_kifejezesek(query, sport=sport, as_of_date=eff_date)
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

    fetched_data: list[dict] = []
    if raw_results:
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

    results = [
        {
            "source": item["source"],
            "timestamp": item["timestamp"],
            "text": item["text"],
        }
        for item in fetched_data[:max_sources]
        if str(item.get("text", "")).strip()
    ]

    if len(results) < max_sources:
        archive_records = _nyilt_sport_adattar_kereses(
            query=query,
            sport=sport,
            eff_iso=eff_iso,
            max_sources=max_sources - len(results),
        )
        results.extend(archive_records)

    return results[:max_sources]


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

    eff_date = as_of_date or ""
    eff_iso = as_of_iso or ""

    target_urls: list[tuple[str, str]] = []
    if base_url:
        params = {
            "q": f"{query} {sport} last 10 matches form results {eff_date}".strip(),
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
            parsed = _parse_payload_records(
                raw_text=raw_text,
                source_label=src_name,
                eff_iso=eff_iso,
                max_results=max_results,
                query=query,
            )
            records.extend(parsed)
        except Exception:
            continue
        if len(records) >= max_results:
            break

    if len(records) < max_results and query.strip():
        web_fallback = _sport_web_kereses(
            query=query,
            sport=sport,
            eff_date=eff_date,
            eff_iso=eff_iso,
            max_sources=max_results - len(records),
        )
        records.extend(web_fallback)

    return records[:max_results]

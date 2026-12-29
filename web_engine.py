import concurrent.futures
import csv
import io
import json
import os
import re
import time
import unicodedata
import urllib.parse
from datetime import datetime
from urllib.parse import urlencode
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


CACHE_TTL_SECONDS = 900
MAX_CACHE_ENTRIES = 512
_MEMORY_CACHE: dict[str, tuple[float, object]] = {}


def _cache_get(key: str) -> tuple[bool, object]:
    now = time.monotonic()
    entry = _MEMORY_CACHE.get(key)
    if entry is not None:
        exp_ts, val = entry
        if now < exp_ts:
            return True, val
        _MEMORY_CACHE.pop(key, None)
    return False, None


def _cache_set(key: str, value: object, ttl_seconds: int = CACHE_TTL_SECONDS) -> None:
    now = time.monotonic()
    expired = [k for k, (exp_ts, _) in _MEMORY_CACHE.items() if exp_ts <= now]
    for k in expired:
        _MEMORY_CACHE.pop(k, None)
    while len(_MEMORY_CACHE) >= MAX_CACHE_ENTRIES:
        oldest_key = next(iter(_MEMORY_CACHE))
        _MEMORY_CACHE.pop(oldest_key, None)
    _MEMORY_CACHE[key] = (now + max(1, int(ttl_seconds)), value)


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
        f"https://www.football-data.co.uk/mmz4281/{s['season_short']}/E0.csv",
        f"https://www.football-data.co.uk/mmz4281/{s['season_short']}/SP1.csv",
        "https://fbref.com/en/comps/9/schedule/Premier-League-Scores-and-Fixtures",
        "https://fbref.com/en/comps/9/Premier-League-Stats",
    )


def _get_basketball_urls(now: datetime | None = None) -> tuple[str, ...]:
    s = _aktualis_szezon_infok(now)
    return (
        f"https://www.basketball-reference.com/leagues/NBA_{s['nba_season_year']}_games.html",
        f"https://www.basketball-reference.com/leagues/NBA_{s['nba_season_year']}_standings.html",
        f"https://www.basketball-reference.com/leagues/NBA_{s['nba_season_year']}_ratings.html",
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

    if sport == "Kosárlabda":
        defaults = bb_urls
    else:
        defaults = fb_urls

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
    cache_key = f"raw_url:{url}:{bool(api_key)}"
    hit, cached = _cache_get(cache_key)
    if hit and isinstance(cached, str):
        return cached

    headers = {
        "Accept": "application/json, text/csv, text/plain, text/html, */*",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "X-As-Of-Timestamp": eff_iso,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-API-Key"] = api_key

    with httpx.Client(timeout=8.0, follow_redirects=True, headers=headers) as client:
        resp = client.get(url)
        resp.raise_for_status()
        decoded = resp.text

    _cache_set(cache_key, decoded, ttl_seconds=CACHE_TTL_SECONDS)
    return decoded


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _normalize_team_variants(raw_name: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", str(raw_name or "").strip())
    if not cleaned:
        return []
    no_acc = _strip_accents(cleaned).lower()
    low = cleaned.lower()

    affixes = {
        "fc", "sc", "cf", "fk", "sk", "ac", "as", "afc", "ssc", "rc", "cd", "ud", "sd",
        "united", "utd", "city", "real", "inter", "sporting", "athletic", "atletico",
        "dynamo", "dinamo", "lokomotiv", "spartak", "slavia", "sparta", "olympique",
        "club", "deportivo", "calcio", "fútbol", "futbol", "team", "bc", "kk", "vsc", "tc",
    }

    variants: list[str] = []
    for cand in (cleaned, _strip_accents(cleaned), low, no_acc):
        c = cand.strip(" ,.;:!?()[]{}\"'")
        if len(c) >= 2 and c not in variants:
            variants.append(c)

    words_no_acc = [w.strip(" ,.;:!?()[]{}\"'") for w in no_acc.split() if w.strip(" ,.;:!?()[]{}\"'")]
    core_words = [w for w in words_no_acc if w not in affixes and len(w) > 1]
    if core_words:
        core_joined = " ".join(core_words)
        if core_joined not in variants:
            variants.append(core_joined)
        for cw in core_words:
            if len(cw) >= 3 and cw not in variants:
                variants.append(cw)
        if len(core_words) >= 2:
            initials = "".join(w[0] for w in core_words if w)
            if len(initials) >= 2 and initials not in variants:
                variants.append(initials)

    return variants


def _extract_team_candidates(query: str) -> list[str]:
    cleaned = re.sub(
        r"\b(hazai|vendég|vendeg|döntetlen|dontetlen|nyer|győzelem|gyozelem|opció|opcio|1x2|win|draw|home|away|over|under|hendikep|handicap|gól|gol|pont|több|kevesebb|alatt|felett|meccs|mérkőzés|merkozes)\b",
        " ",
        query.lower(),
        flags=re.I,
    )
    parts = re.split(r"\s+(?:vs\.?|v|-|–|—|/| ellen )\s+", cleaned)
    candidates: list[str] = []
    for p in parts:
        tok = re.sub(r"[^\w\sáéíóöőúüű-]", " ", p).strip()
        tok = re.sub(r"\s+", " ", tok)
        if len(tok) >= 2 and tok not in candidates:
            candidates.append(tok)
    return candidates


def _team_match_score(blob_norm: str, team_candidates: list[str]) -> tuple[int, int]:
    if not team_candidates:
        return 0, 0
    matched_teams = 0
    total_hits = 0
    for cand in team_candidates:
        vars_list = _normalize_team_variants(cand)
        hits = sum(1 for v in vars_list if len(v) >= 2 and re.search(rf"(?<!\w){re.escape(v)}(?!\w)", blob_norm))
        if hits > 0:
            matched_teams += 1
            total_hits += hits
    return matched_teams, total_hits


def _extract_query_terms(query: str) -> list[str]:
    cleaned = re.sub(
        r"\b(hazai|vendég|vendeg|döntetlen|dontetlen|nyer|győzelem|gyozelem|opció|opcio|1x2|win|draw|home|away|over|under|hendikep|handicap|gól|gol|pont|több|kevesebb|alatt|felett)\b",
        " ",
        query.lower(),
        flags=re.I,
    )
    tokens = [w.strip(" ,.;:!?()[]{}\"'") for w in cleaned.split()]
    base = [t for t in tokens if len(t) > 1]
    expanded: list[str] = []
    for t in base:
        for var in _normalize_team_variants(t):
            if len(var) > 1 and var not in expanded:
                expanded.append(var)
    return expanded


def _parse_iso_date(value: str) -> str:
    s = str(value or "").strip()
    if not s:
        return ""
    m_iso = re.search(r"\b(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b", s)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m_eu = re.search(r"\b(\d{1,2})[./-](\d{1,2})[./-](20\d{2})\b", s)
    if m_eu:
        d, mo, y = int(m_eu.group(1)), int(m_eu.group(2)), int(m_eu.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    months = {
        "jan": 1, "january": 1, "január": 1,
        "feb": 2, "february": 2, "február": 2,
        "mar": 3, "march": 3, "március": 3,
        "apr": 4, "april": 4, "április": 4,
        "may": 5, "május": 5,
        "jun": 6, "june": 6, "június": 6,
        "jul": 7, "july": 7, "július": 7,
        "aug": 8, "august": 8, "augusztus": 8,
        "sep": 9, "sept": 9, "september": 9, "szeptember": 9,
        "oct": 10, "october": 10, "október": 10,
        "nov": 11, "november": 11,
        "dec": 12, "december": 12,
    }
    m_txt = re.search(
        r"\b(jan(?:uary|uár)?|feb(?:ruary|ruár)?|mar(?:ch|cius)?|apr(?:il|ilis)?|may|május|jun(?:e|ius)?|jul(?:y|ius)?|aug(?:ust|usztus)?|sep(?:t|tember)?|oct(?:ober|óber)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2}),?\s+(20\d{2})\b",
        s,
        flags=re.I,
    )
    if m_txt:
        mo = months.get(m_txt.group(1).lower(), 0)
        d = int(m_txt.group(2))
        y = int(m_txt.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    return ""


def _recency_key(record: dict) -> str:
    ts_parsed = _parse_iso_date(str(record.get("timestamp", "") or ""))
    if ts_parsed:
        return ts_parsed
    txt_parsed = _parse_iso_date(str(record.get("text", "") or ""))
    if txt_parsed:
        return txt_parsed
    return ""


def _domain_signal_score(text: str) -> float:
    low = _strip_accents(str(text or "").lower())
    score = 0.0
    if re.search(r"\b\d{1,2}\s*[-:]\s*\d{1,2}\b", low):
        score += 2.5
    for kw, pts in (
        ("form", 1.5), ("last 10", 2.0), ("last 5", 1.5), ("results", 1.5),
        ("fixtures", 1.2), ("standings", 1.5), ("table", 1.2), ("injur", 2.0),
        ("suspended", 1.5), ("squad", 1.2), ("lineup", 1.2), ("xg", 1.5),
        ("forma", 1.5), ("eredmeny", 1.5), ("tabella", 1.5), ("serul", 2.0),
        ("eltilt", 1.5), ("keret", 1.2), ("meccs", 1.0), ("fordulo", 1.2),
    ):
        if kw in low:
            score += pts
    return score


def _filter_records_by_date_and_query(
    records: list[dict],
    query: str,
    max_results: int,
    as_of_date: str = "",
) -> list[dict]:
    cutoff_date = _parse_iso_date(as_of_date) or (as_of_date[:10] if as_of_date else "")
    strict_dated: list[dict] = []
    undated: list[dict] = []

    for r in records:
        rec_date = _recency_key(r)
        if rec_date and re.match(r"^20\d{2}-\d{2}-\d{2}$", rec_date):
            if cutoff_date and rec_date > cutoff_date:
                continue
            strict_dated.append(r)
        else:
            undated.append(r)

    if cutoff_date:
        pool_base = strict_dated if strict_dated else [r for r in undated if _domain_signal_score(str(r.get("text", ""))) >= 2.0]
    else:
        pool_base = strict_dated + undated

    team_candidates = _extract_team_candidates(query)
    terms = _extract_query_terms(query)
    if not terms and not team_candidates:
        ordered = sorted(
            pool_base,
            key=lambda x: (_domain_signal_score(f"{x.get('source', '')} {x.get('text', '')}"), _recency_key(x)),
            reverse=True,
        )
        return ordered[:max_results]

    scored: list[tuple[float, str, dict]] = []
    for r in pool_base:
        blob_raw = f"{r.get('source', '')} {r.get('text', '')}"
        blob = _strip_accents(blob_raw.lower())
        matched_teams, team_hits = _team_match_score(blob, team_candidates)
        if team_candidates and matched_teams == 0:
            continue
        term_hits = sum(1 for term in terms if term in blob)
        if term_hits > 0 or matched_teams > 0:
            both_bonus = 6.0 if matched_teams >= 2 else (2.5 if matched_teams == 1 else 0.0)
            total_pts = (
                both_bonus
                + float(team_hits) * 2.5
                + float(term_hits) * 1.5
                + _domain_signal_score(blob_raw)
            )
            scored.append((total_pts, _recency_key(r), r))

    if scored:
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:max_results]]

    return []


def _parse_payload_records(
    raw_text: str,
    source_label: str,
    eff_iso: str,
    max_results: int,
    query: str = "",
    as_of_date: str = "",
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
                        "timestamp": str(item.get("updated_at") or item.get("date") or ""),
                        "text": cleaned[:900],
                    })
            if records:
                return _filter_records_by_date_and_query(records, query, max_results, as_of_date=as_of_date)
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
                        "timestamp": "",
                        "text": line[:900],
                    })

        if not html_records:
            main_content = soup.find("main") or soup.find("article") or soup.find("body")
            if main_content:
                for elem in main_content.find_all(["p", "h1", "h2", "h3", "li"]):
                    line = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
                    if len(line) >= 12:
                        html_records.append({
                            "source": source_label,
                            "timestamp": "",
                            "text": line[:900],
                        })

        return _filter_records_by_date_and_query(html_records, query, max_results, as_of_date=as_of_date)

    lines_list = stripped.splitlines()
    if len(lines_list) >= 2 and ("," in lines_list[0] or ";" in lines_list[0]):
        delimiter = ";" if lines_list[0].count(";") > lines_list[0].count(",") else ","
        try:
            reader = csv.DictReader(io.StringIO(stripped), delimiter=delimiter)
            csv_records: list[dict] = []
            for row in reader:
                if not isinstance(row, dict):
                    continue
                vals = [f"{k}: {str(v).strip()}" for k, v in row.items() if k and str(v or "").strip()]
                if vals:
                    dt_val = str(row.get("Date") or row.get("date") or row.get("updated_at") or "").strip()
                    csv_records.append({
                        "source": source_label,
                        "timestamp": dt_val,
                        "text": " | ".join(vals)[:900],
                    })
            if csv_records:
                return _filter_records_by_date_and_query(csv_records, query, max_results, as_of_date=as_of_date)
        except Exception:
            pass

    text_records = [
        {
            "source": source_label,
            "timestamp": "",
            "text": re.sub(r"\s+", " ", ln).strip()[:900],
        }
        for ln in lines_list
        if ln.strip()
    ]
    return _filter_records_by_date_and_query(text_records, query, max_results, as_of_date=as_of_date)


def _sport_keresesi_kifejezesek(query: str, sport: str = "", as_of_date: str = "") -> list[str]:
    team_chunks = _extract_team_candidates(query)
    s = _aktualis_szezon_infok()
    date_tag = _parse_iso_date(as_of_date) or (as_of_date[:10].strip() if as_of_date else s["current_year"])
    season_tag = f"{s['season_dash']} {s['current_year']}"

    sport_kw = "basketball" if sport == "Kosárlabda" else "football soccer"

    variants: list[str] = []
    if team_chunks:
        for t in team_chunks[:2]:
            t_vars = _normalize_team_variants(t)
            primary = t_vars[0] if t_vars else t
            variants.append(f"{primary} {sport_kw} results form last 5 matches {season_tag}".strip())
            variants.append(f"{primary} injury news squad standings {date_tag}".strip())
    else:
        terms = _extract_query_terms(query)
        subject = " ".join(terms[:4]).strip() or query.strip()
        variants.append(f"{subject} {sport_kw} results form last 5 matches {season_tag}".strip())

    seen: list[str] = []
    for v in variants:
        v_clean = re.sub(r"\s+", " ", v).strip()
        if v_clean and v_clean not in seen:
            seen.append(v_clean)
    return seen[:4]


def _bing_ingyenes_kereses(query: str, max_results: int = 5) -> list[dict]:
    cache_key = f"bing:{query}:{max_results}"
    hit, cached = _cache_get(cache_key)
    if hit and isinstance(cached, list):
        return list(cached)

    results: list[dict] = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept-Language": "hu-HU,hu;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    encoded_query = urllib.parse.quote(query)
    search_url = f"https://www.bing.com/search?q={encoded_query}"

    try:
        with httpx.Client(timeout=5.0, follow_redirects=True, headers=headers) as client:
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

    _cache_set(cache_key, results, ttl_seconds=CACHE_TTL_SECONDS)
    return list(results)


def _letolt_es_tisztit_html(url: str, timeout: int = 6) -> str:
    cache_key = f"clean_url:{url}"
    hit, cached = _cache_get(cache_key)
    if hit and isinstance(cached, str):
        return cached

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "hu-HU,hu;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    cleaned_out = ""
    try:
        with httpx.Client(timeout=float(timeout), follow_redirects=True, headers=headers, verify=True) as http_client:
            resp = http_client.get(url)
            content_type = resp.headers.get("content-type", "").lower()
            if resp.status_code == 200 and any(
                t in content_type for t in ("text/html", "text/plain", "text/csv", "application/json")
            ):
                raw_text = resp.text
                if "text/csv" in content_type or "application/json" in content_type:
                    lines = raw_text.splitlines()
                    tail_text = "\n".join(lines[:1] + lines[-250:]) if len(lines) > 251 else raw_text
                    cleaned_out = tail_text[:12000]
                else:
                    if HAS_TRAFILATURA:
                        extracted = trafilatura.extract(
                            raw_text,
                            include_comments=False,
                            include_tables=True,
                            favor_precision=True,
                        )
                        if extracted and len(extracted.strip()) > 100:
                            cleaned_out = extracted.strip()

                    if not cleaned_out:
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

                        cleaned_out = "\n".join(parts)
    except Exception:
        cleaned_out = ""

    _cache_set(cache_key, cleaned_out, ttl_seconds=CACHE_TTL_SECONDS)
    return cleaned_out


def _bm25_pontszam(query: str, szoveg: str) -> float:
    tokens = [_strip_accents(w).lower() for w in szoveg.split() if w]
    q_tokens = _extract_query_terms(query)
    if not tokens or not q_tokens:
        return 0.0
    bm25 = BM25Okapi([tokens])
    scores = bm25.get_scores(q_tokens)
    return float(scores[0]) if len(scores) > 0 else 0.0


def _kiemel_relevans_ablakokat(query: str, full_text: str, max_chars: int = 2400) -> str:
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
        c_low = _strip_accents(chunk.lower())
        overlap = sum(1 for w in q_words if w in c_low)
        recency_bonus = 2.5 if any(yr in c_low for yr in recent_years) else 0.0
        signal_bonus = _domain_signal_score(chunk)
        score = _bm25_pontszam(query, chunk) + (overlap * 2.5) + recency_bonus + signal_bonus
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


def _nyilt_sport_adattar_kereses(
    query: str,
    sport: str,
    eff_iso: str,
    max_sources: int = 5,
    as_of_date: str = "",
) -> list[dict]:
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
                as_of_date=as_of_date,
            )
            records.extend(parsed)
        except Exception:
            continue
        if len(records) >= max_sources:
            break

    return records[:max_sources]


def _sport_web_kereses(
    query: str,
    sport: str,
    eff_date: str,
    eff_iso: str,
    max_sources: int = 5,
) -> list[dict]:
    bounded_max = max(1, min(5, int(max_sources)))
    cache_key = f"web_search:{query}:{sport}:{eff_date}:{bounded_max}"
    hit, cached = _cache_get(cache_key)
    if hit and isinstance(cached, list):
        return [dict(item) for item in cached[:bounded_max]]

    search_queries = _sport_keresesi_kifejezesek(query, sport=sport, as_of_date=eff_date)
    raw_results: list[dict] = []
    seen_urls: set[str] = set()

    for q_idx, sq in enumerate(search_queries):
        if HAS_DDGS:
            ddgs_key = f"ddgs:{sq}:5"
            ddgs_hit, ddgs_cached = _cache_get(ddgs_key)
            if ddgs_hit and isinstance(ddgs_cached, list):
                ddgs_items = ddgs_cached
            else:
                ddgs_items = []
                try:
                    with DDGS() as ddgs:
                        ddgs_items = list(ddgs.text(sq, max_results=5))
                except Exception:
                    ddgs_items = []
                _cache_set(ddgs_key, ddgs_items, ttl_seconds=CACHE_TTL_SECONDS)

            for rank, r in enumerate(ddgs_items):
                url = r.get("href") or r.get("url")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    raw_results.append({
                        "title": r.get("title", ""),
                        "url": url,
                        "snippet": r.get("body") or r.get("snippet", ""),
                        "initial_rank": rank,
                        "query_idx": q_idx,
                    })

        if len(raw_results) < 5:
            for rank, b_item in enumerate(_bing_ingyenes_kereses(sq, max_results=5)):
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
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            future_to_item = {
                executor.submit(_letolt_es_tisztit_html, item["url"]): item
                for item in raw_results[:5]
            }
            for future in concurrent.futures.as_completed(future_to_item):
                item = future_to_item[future]
                try:
                    page_text = future.result()
                except Exception:
                    page_text = ""

                if len(page_text) > 100:
                    content = _kiemel_relevans_ablakokat(query, page_text, max_chars=2400)
                else:
                    content = item["snippet"]

                combined_txt = f"{item['title']} {content}"
                bm25_score = _bm25_pontszam(query, combined_txt)
                rrf_score = 1.0 / (60 + item["initial_rank"])
                signal_score = _domain_signal_score(combined_txt)
                fetched_data.append({
                    "source": item["title"] or item["url"],
                    "timestamp": "",
                    "text": content[:900],
                    "score": bm25_score + (rrf_score * 15.0) + signal_score,
                })

        fetched_data.sort(key=lambda x: x["score"], reverse=True)

    results = [
        {
            "source": item["source"],
            "timestamp": item["timestamp"],
            "text": item["text"],
        }
        for item in fetched_data[:bounded_max]
        if str(item.get("text", "")).strip()
    ]

    filtered = _filter_records_by_date_and_query(results, query, bounded_max, as_of_date=eff_date)[:bounded_max]
    _cache_set(cache_key, filtered, ttl_seconds=CACHE_TTL_SECONDS)
    return [dict(item) for item in filtered]


def search_structured_web(
    query: str,
    sport: str = "",
    as_of_date: str = "",
    as_of_iso: str = "",
    max_results: int = 5,
    api_url: str | None = None,
    api_key: str | None = None,
    feed_urls: list[str] | None = None,
) -> list[dict]:
    bounded_max = max(1, min(5, int(max_results)))
    base_url, resolved_key = get_sports_api_config(api_url=api_url, api_key=api_key)
    extra_urls = get_live_feed_urls(feed_urls=feed_urls)

    eff_date = as_of_date or ""
    eff_iso = as_of_iso or ""

    target_urls: list[tuple[str, str]] = []
    if base_url:
        params = {
            "q": f"{query} {sport} last 5 matches form results before {eff_date}".strip(),
            "sport": sport,
            "date": eff_date,
            "as_of": eff_iso,
            "limit": bounded_max,
        }
        separator = "&" if "?" in base_url else "?"
        target_urls.append((f"{base_url}{separator}{urlencode(params)}", "sports_api"))

    for idx, u in enumerate(extra_urls, start=1):
        target_urls.append((u, f"web_feed_{idx}"))

    for idx, u in enumerate(_get_archive_urls(sport=sport), start=1):
        target_urls.append((u, f"open_sport_archive_{idx}"))

    records: list[dict] = []
    for full_url, src_name in target_urls:
        try:
            raw_text = _fetch_raw_url(full_url, eff_iso=eff_iso, api_key=resolved_key)
            parsed = _parse_payload_records(
                raw_text=raw_text,
                source_label=src_name,
                eff_iso=eff_iso,
                max_results=bounded_max,
                query=query,
                as_of_date=eff_date,
            )
            records.extend(parsed)
        except Exception:
            continue
        if len(records) >= bounded_max:
            break

    if len(records) < bounded_max and query.strip():
        web_fallback = _sport_web_kereses(
            query=query,
            sport=sport,
            eff_date=eff_date,
            eff_iso=eff_iso,
            max_sources=bounded_max - len(records),
        )
        records.extend(web_fallback)

    return _filter_records_by_date_and_query(records, query, bounded_max, as_of_date=eff_date)[:bounded_max]

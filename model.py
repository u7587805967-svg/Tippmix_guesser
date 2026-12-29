import math
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd

DB_PATH = Path("sport_adatok.db")


def _norm_key(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(value or "").strip().lower())
    decomposed = unicodedata.normalize("NFKD", cleaned)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _parse_ref_dt(as_of_date: str | None) -> datetime:
    if as_of_date:
        try:
            return datetime.fromisoformat(str(as_of_date)[:10]).replace(tzinfo=timezone.utc)
        except Exception:
            pass
    return datetime.now(timezone.utc)


def poisson_pmf(k: int, lam: float) -> float:
    lam_safe = max(1e-6, float(lam))
    return (math.exp(-lam_safe) * (lam_safe ** k)) / math.factorial(k)


def dixon_coles_tau(h: int, a: int, lam_h: float, lam_a: float, rho: float = -0.10) -> float:
    if h == 0 and a == 0:
        return max(0.0, 1.0 - lam_h * lam_a * rho)
    if h == 0 and a == 1:
        return max(0.0, 1.0 + lam_h * rho)
    if h == 1 and a == 0:
        return max(0.0, 1.0 + lam_a * rho)
    if h == 1 and a == 1:
        return max(0.0, 1.0 - rho)
    return 1.0


def build_score_matrix_dixon_coles(
    xg_home: float, xg_away: float, rho: float = -0.10, max_goals: int = 8
) -> np.ndarray:
    lam_h = max(0.05, float(xg_home))
    lam_a = max(0.05, float(xg_away))
    matrix = np.zeros((max_goals + 1, max_goals + 1), dtype=float)
    for h in range(max_goals + 1):
        ph = poisson_pmf(h, lam_h)
        for a in range(max_goals + 1):
            pa = poisson_pmf(a, lam_a)
            matrix[h, a] = max(0.0, ph * pa * dixon_coles_tau(h, a, lam_h, lam_a, rho))
    total = float(np.sum(matrix))
    if total <= 0.0:
        return np.full((max_goals + 1, max_goals + 1), 1.0 / ((max_goals + 1) ** 2))
    return matrix / total


def match_1x2_dixon_coles(
    xg_home: float, xg_away: float, rho: float = -0.10, max_goals: int = 8
) -> dict[str, float]:
    mat = build_score_matrix_dixon_coles(xg_home, xg_away, rho=rho, max_goals=max_goals)
    h_idx = np.arange(max_goals + 1)[:, None]
    a_idx = np.arange(max_goals + 1)[None, :]
    p_h = float(np.sum(mat[h_idx > a_idx]))
    p_d = float(np.sum(mat[h_idx == a_idx]))
    p_v = float(np.sum(mat[h_idx < a_idx]))
    total = p_h + p_d + p_v
    if total <= 0.0:
        return {"H": 1.0 / 3.0, "D": 1.0 / 3.0, "V": 1.0 / 3.0}
    return {"H": p_h / total, "D": p_d / total, "V": p_v / total}


def matrix_over_under_prob(
    xg_home: float,
    xg_away: float,
    line: float,
    over: bool = True,
    rho: float = -0.10,
    max_goals: int = 8,
) -> float:
    mat = build_score_matrix_dixon_coles(xg_home, xg_away, rho=rho, max_goals=max_goals)
    h_idx = np.arange(max_goals + 1)[:, None]
    a_idx = np.arange(max_goals + 1)[None, :]
    tot = h_idx + a_idx
    if over:
        prob = float(np.sum(mat[tot > line]))
    else:
        prob = float(np.sum(mat[tot < line]))
    return max(0.0, min(1.0, prob))


def matrix_team_goals_prob(
    xg_home: float,
    xg_away: float,
    team: str,
    line: float,
    at_least: bool = True,
    rho: float = -0.10,
    max_goals: int = 8,
) -> float:
    mat = build_score_matrix_dixon_coles(xg_home, xg_away, rho=rho, max_goals=max_goals)
    if team == "away":
        marginal = np.sum(mat, axis=0)
    else:
        marginal = np.sum(mat, axis=1)
    goals = np.arange(max_goals + 1)
    if at_least:
        k_req = max(1, int(math.ceil(line - 1e-9)))
        prob = float(np.sum(marginal[goals >= k_req]))
    else:
        prob = float(np.sum(marginal[goals < line]))
    return max(0.0, min(1.0, prob))


def matrix_handicap_prob(
    xg_home: float,
    xg_away: float,
    line: float,
    side: str = "home",
    rho: float = -0.10,
    max_goals: int = 8,
) -> float:
    mat = build_score_matrix_dixon_coles(xg_home, xg_away, rho=rho, max_goals=max_goals)
    h_idx = np.arange(max_goals + 1)[:, None]
    a_idx = np.arange(max_goals + 1)[None, :]
    if side == "away":
        adj_diff = (a_idx - h_idx) + float(line)
    else:
        adj_diff = (h_idx - a_idx) + float(line)
    prob = float(np.sum(mat[adj_diff > 1e-9]))
    return max(0.0, min(1.0, prob))


def two_way_rating_prob(rating_a: float, rating_b: float, scale: float = 12.0) -> tuple[float, float]:
    diff = (float(rating_a) - float(rating_b)) / max(1e-6, float(scale))
    p_a = 1.0 / (1.0 + math.exp(-diff))
    return p_a, 1.0 - p_a


def compute_sport_probabilities(
    sport: str,
    home_strength: float,
    away_strength: float,
    num_options: int,
    rho: float | None = None,
) -> list[float]:
    if sport == "Labdarúgás":
        eff_rho = -0.10 if rho is None else rho
        base = match_1x2_dixon_coles(home_strength, away_strength, rho=eff_rho)
        ordered = [base["H"], base["D"], base["V"]]
    else:
        pa, pb = two_way_rating_prob(home_strength, away_strength, scale=12.0)
        ordered = [pa, pb]

    if num_options <= len(ordered):
        selected = ordered[:num_options]
    else:
        extra = [0.0] * (num_options - len(ordered))
        selected = ordered + extra

    total = sum(selected)
    if total <= 0.0:
        return [1.0 / max(1, num_options)] * num_options
    return [x / total for x in selected]


def normalize_probabilities(probs: list[float], mutually_exclusive: bool = True) -> list[float]:
    clamped = [max(0.0, min(1.0, float(p))) for p in probs]
    if not mutually_exclusive:
        return clamped
    s = sum(clamped)
    if s <= 0.0:
        return [1.0 / len(clamped)] * len(clamped) if clamped else []
    return [p / s for p in clamped]


def calculate_ev(prob: float, odd: float | None) -> float | None:
    if odd is None or odd <= 1.0:
        return None
    return round(float(prob) * float(odd) - 1.0, 4)


def calculate_clv(odd: float | None, closing_odd: float | None) -> float | None:
    if odd is None or closing_odd is None or closing_odd <= 1.0 or odd <= 1.0:
        return None
    return round((float(odd) / float(closing_odd)) - 1.0, 4)


def init_db(db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                match_date TEXT NOT NULL,
                sport TEXT NOT NULL,
                league TEXT NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                home_metric REAL NOT NULL,
                away_metric REAL NOT NULL,
                injuries TEXT DEFAULT '',
                form_summary TEXT DEFAULT ''
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_at TEXT NOT NULL,
                sport TEXT NOT NULL,
                topic TEXT NOT NULL,
                content TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                sport TEXT NOT NULL,
                meccs TEXT NOT NULL,
                opcio TEXT NOT NULL,
                prob REAL NOT NULL,
                szorzo REAL,
                zaro_szorzo REAL,
                ev REAL,
                clv REAL,
                eredmeny INTEGER
            )
            """
        )


def upsert_match_stat(
    sport: str,
    league: str,
    home_team: str,
    away_team: str,
    home_metric: float,
    away_metric: float,
    injuries: str = "",
    form_summary: str = "",
    match_date: str | None = None,
    db_path: Path = DB_PATH,
) -> None:
    init_db(db_path)
    dt = match_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO matches (
                match_date, sport, league, home_team, away_team,
                home_metric, away_metric, injuries, form_summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dt, sport, league, home_team, away_team,
                float(home_metric), float(away_metric), injuries, form_summary,
            ),
        )


def load_recent_matches(
    sport: str,
    options: list[str],
    days_lookback: int = 90,
    limit: int = 10,
    as_of_date: str | None = None,
    db_path: Path = DB_PATH,
) -> list[dict]:
    init_db(db_path)
    ref_dt = _parse_ref_dt(as_of_date)
    cutoff = (ref_dt - timedelta(days=days_lookback)).strftime("%Y-%m-%d")
    upper_bound = ref_dt.strftime("%Y-%m-%d")
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT * FROM matches
            WHERE sport = ? AND match_date >= ? AND match_date <= ?
            ORDER BY match_date DESC, id DESC
            LIMIT ?
            """,
            (sport, cutoff, upper_bound, limit * 5),
        ).fetchall()

    tokens = {
        _norm_key(w)
        for opt in options
        for w in opt.replace("-", " ").split()
        if len(_norm_key(w)) > 2
    }
    scored: list[tuple[int, dict]] = []
    for r in rows:
        d = dict(r)
        haystack = _norm_key(f"{d['home_team']} {d['away_team']} {d['league']}")
        score = sum(1 for t in tokens if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", haystack))
        if score > 0:
            scored.append((score, d))

    scored.sort(key=lambda item: (item[0], item[1]["match_date"]), reverse=True)
    return [d for _, d in scored[:limit]]


def compute_team_strengths_from_history(
    sport: str,
    home_team: str = "",
    away_team: str = "",
    days_lookback: int = 180,
    as_of_date: str | None = None,
    half_life_days: float = 45.0,
    home_advantage: float | None = None,
    prior_weight: float = 4.0,
    db_path: Path = DB_PATH,
) -> dict[str, object]:
    init_db(db_path)
    ref_dt = _parse_ref_dt(as_of_date)
    cutoff = (ref_dt - timedelta(days=days_lookback)).strftime("%Y-%m-%d")
    upper_bound = ref_dt.strftime("%Y-%m-%d")

    default_home_metric = 1.45 if sport == "Labdarúgás" else 110.0
    default_away_metric = 1.15 if sport == "Labdarúgás" else 107.0
    default_ha = 0.12 if sport == "Labdarúgás" else 2.5
    ha = default_ha if home_advantage is None else float(home_advantage)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT * FROM matches
            WHERE sport = ? AND match_date >= ? AND match_date <= ?
            ORDER BY match_date ASC, id ASC
            """,
            (sport, cutoff, upper_bound),
        ).fetchall()

    if not rows:
        return {
            "home_metric": default_home_metric,
            "away_metric": default_away_metric,
            "matches_used": 0,
            "home_matches_used": 0,
            "away_matches_used": 0,
            "team_ratings": {},
        }

    weighted_home_for = 0.0
    weighted_home_against = 0.0
    weighted_away_for = 0.0
    weighted_away_against = 0.0
    w_h_sum = 0.0
    w_a_sum = 0.0

    team_attack_w: dict[str, float] = {}
    team_attack_val: dict[str, float] = {}
    team_defense_w: dict[str, float] = {}
    team_defense_val: dict[str, float] = {}
    team_match_counts: dict[str, int] = {}
    elo_ratings: dict[str, float] = {}

    for r in rows:
        d = dict(r)
        try:
            m_dt = datetime.fromisoformat(str(d["match_date"])[:10]).replace(tzinfo=timezone.utc)
            age_days = max(0.0, (ref_dt - m_dt).days)
        except Exception:
            age_days = 30.0
        weight = math.exp(-math.log(2.0) * age_days / max(1.0, half_life_days))

        h_team = _norm_key(d["home_team"])
        a_team = _norm_key(d["away_team"])
        h_val = float(d["home_metric"])
        a_val = float(d["away_metric"])

        weighted_home_for += weight * h_val
        weighted_home_against += weight * a_val
        w_h_sum += weight

        weighted_away_for += weight * a_val
        weighted_away_against += weight * h_val
        w_a_sum += weight

        if h_team:
            team_match_counts[h_team] = team_match_counts.get(h_team, 0) + 1
            team_attack_w[h_team] = team_attack_w.get(h_team, 0.0) + weight
            team_attack_val[h_team] = team_attack_val.get(h_team, 0.0) + weight * h_val
            team_defense_w[h_team] = team_defense_w.get(h_team, 0.0) + weight
            team_defense_val[h_team] = team_defense_val.get(h_team, 0.0) + weight * a_val

        if a_team:
            team_match_counts[a_team] = team_match_counts.get(a_team, 0) + 1
            team_attack_w[a_team] = team_attack_w.get(a_team, 0.0) + weight
            team_attack_val[a_team] = team_attack_val.get(a_team, 0.0) + weight * a_val
            team_defense_w[a_team] = team_defense_w.get(a_team, 0.0) + weight
            team_defense_val[a_team] = team_defense_val.get(a_team, 0.0) + weight * h_val

        if h_team and a_team:
            eh = elo_ratings.get(h_team, 1500.0)
            ea = elo_ratings.get(a_team, 1500.0)
            exp_h = 1.0 / (1.0 + 10.0 ** ((ea - (eh + 60.0)) / 400.0))
            if h_val > a_val:
                act_h = 1.0
            elif h_val < a_val:
                act_h = 0.0
            else:
                act_h = 0.5
            k_factor = 24.0 * weight
            elo_ratings[h_team] = eh + k_factor * (act_h - exp_h)
            elo_ratings[a_team] = ea + k_factor * ((1.0 - act_h) - (1.0 - exp_h))

    avg_h = (weighted_home_for / w_h_sum) if w_h_sum > 0 else default_home_metric
    avg_a = (weighted_away_for / w_a_sum) if w_a_sum > 0 else default_away_metric
    prior_w = max(0.0, float(prior_weight))

    h_key = _norm_key(home_team)
    a_key = _norm_key(away_team)

    if h_key and h_key in team_attack_w and team_attack_w[h_key] > 0:
        w_h = team_attack_w[h_key]
        h_att = (team_attack_val[h_key] + prior_w * avg_h) / (w_h + prior_w)
        h_def = (team_defense_val[h_key] + prior_w * avg_a) / (w_h + prior_w)
    else:
        h_att = avg_h
        h_def = avg_a

    if a_key and a_key in team_attack_w and team_attack_w[a_key] > 0:
        w_a = team_attack_w[a_key]
        a_att = (team_attack_val[a_key] + prior_w * avg_a) / (w_a + prior_w)
        a_def = (team_defense_val[a_key] + prior_w * avg_h) / (w_a + prior_w)
    else:
        a_att = avg_a
        a_def = avg_h

    if sport == "Labdarúgás":
        league_avg = max(0.2, (avg_h + avg_a) / 2.0)
        home_metric = max(0.25, (h_att * (a_def / league_avg)) + ha)
        away_metric = max(0.20, a_att * (h_def / league_avg))
    else:
        league_avg = max(10.0, (avg_h + avg_a) / 2.0)
        home_metric = max(20.0, (h_att * (a_def / league_avg)) + ha)
        away_metric = max(20.0, a_att * (h_def / league_avg))

    return {
        "home_metric": round(home_metric, 3),
        "away_metric": round(away_metric, 3),
        "matches_used": len(rows),
        "home_matches_used": team_match_counts.get(h_key, 0),
        "away_matches_used": team_match_counts.get(a_key, 0),
        "team_ratings": {k: round(v, 1) for k, v in elo_ratings.items()},
    }


def apply_context_numeric_adjustments(
    sport: str,
    home_metric: float,
    away_metric: float,
    match_context: dict[str, str] | None = None,
) -> tuple[float, float, dict[str, float]]:
    ctx = match_context or {}
    scale = 0.06 if sport == "Labdarúgás" else 1.2
    max_shift = 0.35 if sport == "Labdarúgás" else 6.0
    min_val = 0.20 if sport == "Labdarúgás" else 20.0

    h_shift = 0.0
    a_shift = 0.0
    breakdown: dict[str, float] = {}

    for key, text in ctx.items():
        low = str(text or "").lower()
        if not low.strip():
            breakdown[key] = 0.0
            continue
        delta = 0.0
        if any(w in low for w in ("sérülés", "eltiltás", "hiányzik", "injury", "out", "b2b", "back-to-back", "fáradt", "utazás")):
            if any(w in low for w in ("hazai", "home")):
                delta -= scale
            if any(w in low for w in ("vendég", "away")):
                delta += scale
        if any(w in low for w in ("friss", "pihent", "rest", "hazai pálya", "home court")):
            if any(w in low for w in ("hazai", "home")):
                delta += scale * 0.75
            if any(w in low for w in ("vendég", "away")):
                delta -= scale * 0.75
        delta = max(-max_shift, min(max_shift, delta))
        breakdown[key] = round(delta, 4)
        h_shift += delta
        a_shift -= delta * 0.6

    adj_h = max(min_val, round(float(home_metric) + max(-max_shift, min(max_shift, h_shift)), 3))
    adj_a = max(min_val, round(float(away_metric) + max(-max_shift, min(max_shift, a_shift)), 3))
    return adj_h, adj_a, breakdown


def log_tip(record: dict, db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    prob = float(record["prob"])
    odd = record.get("szorzo")
    closing_odd = record.get("zaro_szorzo")
    ev = calculate_ev(prob, odd)
    clv = calculate_clv(odd, closing_odd)
    outcome = record.get("eredmeny")
    outcome_val = int(outcome) if outcome in (0, 1) else None
    created_at = record.get("created_at") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO bets (
                created_at, sport, meccs, opcio, prob,
                szorzo, zaro_szorzo, ev, clv, eredmeny
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                str(record["sport"]),
                str(record["meccs"]),
                str(record["opcio"]),
                prob,
                float(odd) if odd is not None and odd > 1.0 else None,
                float(closing_odd) if closing_odd is not None and closing_odd > 1.0 else None,
                ev,
                clv,
                outcome_val,
            ),
        )


def load_logs(db_path: Path = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM bets ORDER BY id DESC", conn)


def compute_accuracy_metrics(df_logs: pd.DataFrame, bins: int = 5) -> dict[str, object]:
    if df_logs.empty:
        return {
            "count": 0,
            "settled_count": 0,
            "brier_score": None,
            "log_loss": None,
            "avg_clv": None,
            "avg_ev": None,
            "calibration": [],
        }

    settled = df_logs.dropna(subset=["prob", "eredmeny"]).copy()
    settled = settled[settled["eredmeny"].isin([0, 1])]
    brier: float | None = None
    logloss: float | None = None
    calibration: list[dict[str, float | int]] = []

    if not settled.empty:
        raw_p = settled["prob"].astype(float).to_numpy()
        p_norm = np.where(raw_p > 1.0, raw_p / 100.0, raw_p)
        p = np.clip(p_norm, 1e-6, 1.0 - 1e-6)
        y = settled["eredmeny"].astype(float).to_numpy()
        brier = round(float(np.mean((p - y) ** 2)), 4)
        logloss = round(float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))), 4)

        edges = np.linspace(0.0, 1.0, bins + 1)
        for i in range(bins):
            lo, hi = edges[i], edges[i + 1]
            mask = (p >= lo) & (p <= hi if i == bins - 1 else p < hi)
            if np.any(mask):
                calibration.append({
                    "bin_low": round(float(lo), 2),
                    "bin_high": round(float(hi), 2),
                    "count": int(np.sum(mask)),
                    "avg_pred": round(float(np.mean(p[mask])), 4),
                    "actual_rate": round(float(np.mean(y[mask])), 4),
                })

    clv_series = df_logs["clv"].dropna().astype(float)
    avg_clv = round(float(clv_series.mean()), 4) if not clv_series.empty else None

    ev_series = df_logs["ev"].dropna().astype(float) if "ev" in df_logs.columns else pd.Series(dtype=float)
    if ev_series.empty and {"prob", "szorzo"}.issubset(df_logs.columns):
        valid_odds = df_logs.dropna(subset=["prob", "szorzo"])
        valid_odds = valid_odds[valid_odds["szorzo"].astype(float) > 1.0]
        if not valid_odds.empty:
            ev_vals = [
                calculate_ev(float(r["prob"]), float(r["szorzo"]))
                for _, r in valid_odds.iterrows()
            ]
            ev_series = pd.Series([v for v in ev_vals if v is not None], dtype=float)
    avg_ev = round(float(ev_series.mean()), 4) if not ev_series.empty else None

    return {
        "count": int(len(df_logs)),
        "settled_count": int(len(settled)),
        "brier_score": brier,
        "log_loss": logloss,
        "avg_clv": avg_clv,
        "avg_ev": avg_ev,
        "calibration": calibration,
    }


def backtest_out_of_sample(
    df_matches: pd.DataFrame,
    sport: str,
    half_life_days: float = 45.0,
    rho: float | None = None,
    prior_weight: float = 4.0,
) -> dict[str, object]:
    if df_matches.empty or len(df_matches) < 2:
        return {"evaluated": 0, "brier_score": None, "log_loss": None, "hit_rate": None}

    ordered = df_matches.sort_values(by=["match_date", "id"] if "id" in df_matches.columns else ["match_date"]).reset_index(drop=True)
    preds: list[float] = []
    actuals: list[float] = []

    for idx in range(1, len(ordered)):
        row = ordered.iloc[idx]
        as_of = str(row["match_date"])
        past_slice = ordered.iloc[:idx]
        if past_slice.empty:
            continue

        ref_dt = _parse_ref_dt(as_of)
        h_for = a_for = w_sum = 0.0
        for _, pr in past_slice.iterrows():
            try:
                p_dt = datetime.fromisoformat(str(pr["match_date"])[:10]).replace(tzinfo=timezone.utc)
                age = max(0.0, (ref_dt - p_dt).days)
            except Exception:
                age = 30.0
            w = math.exp(-math.log(2.0) * age / max(1.0, half_life_days))
            h_for += w * float(pr["home_metric"])
            a_for += w * float(pr["away_metric"])
            w_sum += w

        avg_h = (h_for / w_sum) if w_sum > 0 else (1.45 if sport == "Labdarúgás" else 110.0)
        avg_a = (a_for / w_sum) if w_sum > 0 else (1.15 if sport == "Labdarúgás" else 107.0)
        base_h = (avg_h * len(past_slice) + prior_weight * avg_h) / max(1.0, len(past_slice) + prior_weight)
        base_a = (avg_a * len(past_slice) + prior_weight * avg_a) / max(1.0, len(past_slice) + prior_weight)

        probs = compute_sport_probabilities(
            sport=sport,
            home_strength=base_h,
            away_strength=base_a,
            num_options=2 if sport == "Kosárlabda" else 3,
            rho=rho,
        )
        p_home = max(1e-6, min(1.0 - 1e-6, float(probs[0])))
        actual_home = 1.0 if float(row["home_metric"]) > float(row["away_metric"]) else 0.0
        preds.append(p_home)
        actuals.append(actual_home)

    if not preds:
        return {"evaluated": 0, "brier_score": None, "log_loss": None, "hit_rate": None}

    p_arr = np.array(preds, dtype=float)
    y_arr = np.array(actuals, dtype=float)
    brier = round(float(np.mean((p_arr - y_arr) ** 2)), 4)
    logloss = round(float(-np.mean(y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr))), 4)
    hit_rate = round(float(np.mean((p_arr >= 0.5) == (y_arr >= 0.5))), 4)

    return {
        "evaluated": len(preds),
        "brier_score": brier,
        "log_loss": logloss,
        "hit_rate": hit_rate,
    }


def tune_decay_and_prior_grid(
    df_matches: pd.DataFrame,
    sport: str,
    half_life_candidates: tuple[float, ...] = (30.0, 45.0, 60.0),
    prior_weight_candidates: tuple[float, ...] = (2.0, 4.0, 6.0),
    rho: float | None = None,
) -> dict[str, object]:
    results: list[dict[str, object]] = []
    best_entry: dict[str, object] | None = None
    best_key: tuple[float, float] | None = None

    for hl in half_life_candidates:
        for pw in prior_weight_candidates:
            res = backtest_out_of_sample(
                df_matches=df_matches,
                sport=sport,
                half_life_days=float(hl),
                rho=rho,
                prior_weight=float(pw),
            )
            entry: dict[str, object] = {
                "half_life_days": float(hl),
                "prior_weight": float(pw),
                "evaluated": res["evaluated"],
                "brier_score": res["brier_score"],
                "log_loss": res["log_loss"],
                "hit_rate": res["hit_rate"],
            }
            results.append(entry)

            brier_val = res["brier_score"]
            logloss_val = res["log_loss"]
            if brier_val is not None and logloss_val is not None:
                score_key = (float(brier_val), float(logloss_val))
                if best_key is None or score_key < best_key:
                    best_key = score_key
                    best_entry = entry

    return {
        "best": best_entry,
        "grid": results,
    }

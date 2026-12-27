import math
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

DB_PATH = Path("sport_adatok.db")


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


def match_1x2_dixon_coles(
    xg_home: float, xg_away: float, rho: float = -0.10, max_goals: int = 8
) -> dict[str, float]:
    p_h = p_d = p_a = 0.0
    for h in range(max_goals + 1):
        ph = poisson_pmf(h, xg_home)
        for a in range(max_goals + 1):
            pa = poisson_pmf(a, xg_away)
            p = ph * pa * dixon_coles_tau(h, a, xg_home, xg_away, rho)
            if h > a:
                p_h += p
            elif h == a:
                p_d += p
            else:
                p_a += p
    total = p_h + p_d + p_a
    if total <= 0.0:
        return {"H": 1.0 / 3.0, "D": 1.0 / 3.0, "V": 1.0 / 3.0}
    return {"H": p_h / total, "D": p_d / total, "V": p_a / total}


def two_way_rating_prob(rating_a: float, rating_b: float, scale: float = 10.0) -> tuple[float, float]:
    diff = (float(rating_a) - float(rating_b)) / max(1e-6, float(scale))
    p_a = 1.0 / (1.0 + math.exp(-diff))
    return p_a, 1.0 - p_a


def compute_sport_probabilities(
    sport: str,
    home_strength: float,
    away_strength: float,
    num_options: int,
    rho: float = -0.10,
) -> list[float]:
    if sport in ("Labdarúgás", "Jégkorong", "Kézilabda"):
        base = match_1x2_dixon_coles(home_strength, away_strength, rho=rho)
        ordered = [base["H"], base["D"], base["V"]]
    elif sport in ("Kosárlabda", "Tenisz", "E-sport"):
        scale = 12.0 if sport == "Kosárlabda" else (0.25 if sport == "Tenisz" else 15.0)
        pa, pb = two_way_rating_prob(home_strength, away_strength, scale=scale)
        ordered = [pa, pb]
    else:
        pa, pb = two_way_rating_prob(home_strength, away_strength, scale=10.0)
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
    dt = match_date or datetime.utcnow().strftime("%Y-%m-%d")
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
    db_path: Path = DB_PATH,
) -> list[dict]:
    init_db(db_path)
    cutoff = (datetime.utcnow() - timedelta(days=days_lookback)).strftime("%Y-%m-%d")
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT * FROM matches
            WHERE sport = ? AND match_date >= ?
            ORDER BY match_date DESC, id DESC
            LIMIT ?
            """,
            (sport, cutoff, limit * 5),
        ).fetchall()

    tokens = {
        w.lower()
        for opt in options
        for w in opt.replace("-", " ").split()
        if len(w) > 2
    }
    scored: list[tuple[int, dict]] = []
    for r in rows:
        d = dict(r)
        haystack = f"{d['league']} {d['home_team']} {d['away_team']} {d['injuries']} {d['form_summary']}".lower()
        score = sum(1 for t in tokens if t in haystack)
        scored.append((score, d))

    scored.sort(key=lambda item: (item[0], item[1]["match_date"]), reverse=True)
    matched = [d for s, d in scored if s > 0][:limit]
    return matched if matched else [dict(r) for r in rows[:limit]]


def log_tip(record: dict, db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    prob = float(record["prob"])
    odd = record.get("szorzo")
    closing_odd = record.get("zaro_szorzo")
    ev = calculate_ev(prob, odd)
    clv = calculate_clv(odd, closing_odd)
    outcome = record.get("eredmeny")
    outcome_val = int(outcome) if outcome in (0, 1) else None
    created_at = record.get("created_at") or datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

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


def compute_accuracy_metrics(df_logs: pd.DataFrame) -> dict[str, float | int | None]:
    if df_logs.empty:
        return {"count": 0, "settled_count": 0, "brier_score": None, "log_loss": None, "avg_clv": None}

    settled = df_logs.dropna(subset=["prob", "eredmeny"]).copy()
    settled = settled[settled["eredmeny"].isin([0, 1])]
    brier: float | None = None
    logloss: float | None = None

    if not settled.empty:
        p = np.clip(settled["prob"].astype(float).to_numpy(), 1e-6, 1.0 - 1e-6)
        y = settled["eredmeny"].astype(float).to_numpy()
        brier = round(float(np.mean((p - y) ** 2)), 4)
        logloss = round(float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))), 4)

    clv_series = df_logs["clv"].dropna().astype(float)
    avg_clv = round(float(clv_series.mean()), 4) if not clv_series.empty else None

    return {
        "count": int(len(df_logs)),
        "settled_count": int(len(settled)),
        "brier_score": brier,
        "log_loss": logloss,
        "avg_clv": avg_clv,
    }

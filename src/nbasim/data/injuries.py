"""Official NBA injury report: find the latest one, download, parse, and match players.

The league posts PDFs at
    https://ak-static.cms.nba.com/referee/injury/Injury-Report_<YYYY-MM-DD>_<HH>_<MM><AM|PM>.pdf
(Eastern time; every 15-30 minutes on game days). Statuses are turned into play
probabilities, so the slate can sample availability per simulation instead of guessing.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from nbasim import config

BASE = "https://ak-static.cms.nba.com/referee/injury/"
ET = ZoneInfo("America/New_York")
HEADERS = {"User-Agent": "Mozilla/5.0"}

# Probability a player with this status plays. Rough priors, replaced by rates learned from
# past reports vs. box scores (scripts/learn_injury_probs.py) when that file exists.
PLAY_PROB = {"Available": 1.0, "Probable": 0.93, "Questionable": 0.55, "Doubtful": 0.07, "Out": 0.0}


def play_probs() -> dict:
    import json
    path = config.DATA_DIR / "models" / "injury_play_probs.json"
    if path.exists():
        return {**PLAY_PROB, **json.loads(path.read_text())["play_prob"]}
    return PLAY_PROB

COL_ORDER = ["date", "time", "matchup", "team", "player", "status", "reason"]


def _columns(words) -> tuple[float, list[tuple[str, float, float]]] | None:
    """Find the header row on a page and derive column x-ranges from it. Handles both the
    current layout ('GameDate', 'PlayerName', ...) and the older one ('Game Date', ...)."""
    hdr = next((w for w in words if w["text"] == "Matchup"), None)
    if hdr is None:
        return None
    row = sorted((w for w in words if abs(w["top"] - hdr["top"]) < 3), key=lambda w: w["x0"])
    starts = {}
    games = [w for w in row if w["text"].startswith("Game")]
    if len(games) >= 2 and games[0]["text"] == "Game":  # old layout: 'Game Date' 'Game Time'
        games = [w for w in games if w["text"] == "Game"]
    starts["date"], starts["time"] = games[0]["x0"], games[1]["x0"]
    for col, label in (("matchup", "Matchup"), ("team", "Team"), ("player", "Player"),
                       ("status", "Current"), ("reason", "Reason")):
        starts[col] = next(w["x0"] for w in row if w["text"].startswith(label))
    edges = [starts[c] - 3 for c in COL_ORDER] + [1e9]
    edges[0] = 0
    return hdr["top"] + 3, [(c, edges[i], edges[i + 1]) for i, c in enumerate(COL_ORDER)]


def report_urls(t: dt.datetime) -> list[str]:
    """Current naming (..._05_30PM.pdf), plus the older hourly naming (..._05PM.pdf)."""
    urls = [BASE + f"Injury-Report_{t:%Y-%m-%d}_{t:%I}_{t:%M}{t:%p}.pdf"]
    if t.minute == 0:
        urls.append(BASE + f"Injury-Report_{t:%Y-%m-%d}_{t:%I}{t:%p}.pdf")
    return urls


def find_latest(now: dt.datetime | None = None, lookback_hours: int = 30) -> tuple[str, dt.datetime] | None:
    """Most recent report at or before `now` (ET), checking every 15 minutes back."""
    now = (now or dt.datetime.now(ET)).astimezone(ET)
    t = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    for _ in range(lookback_hours * 4):
        for url in report_urls(t):
            try:
                if requests.head(url, headers=HEADERS, timeout=15).status_code == 200:
                    return url, t
            except requests.RequestException:
                pass
        t -= dt.timedelta(minutes=15)
    return None


def download(url: str) -> Path:
    path = config.RAW_DIR / "injuries" / url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, headers=HEADERS, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def parse(path: Path) -> pd.DataFrame:
    """One row per listed player: game date, matchup, team name, player, status, reason."""
    import pdfplumber

    rows, carry = [], {"date": None, "time": None, "matchup": None, "team": None}
    cols = None
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = page.extract_words()
            found = _columns(words)
            if found is not None:
                header_bottom, cols = found
            elif cols is not None:  # continuation page without a header: skip only the title
                header_bottom = 65
            else:
                continue
            lines: dict[int, dict[str, list[str]]] = {}
            for w in words:
                if w["top"] <= header_bottom or re.fullmatch(r"Page\s?\d+\s?of\s?\d+", w["text"]) \
                        or w["text"] in ("Page", "of") or w["top"] > page.height - 25:
                    continue
                key = round(w["top"])
                col = next(c for c, lo, hi in cols if lo <= w["x0"] < hi)
                lines.setdefault(key, {}).setdefault(col, []).append(w["text"])
            for top in sorted(lines):
                ln = {k: " ".join(v) for k, v in lines[top].items()}
                for k in carry:
                    if k in ln and not (k == "date" and not re.match(r"\d\d/\d\d/\d{4}", ln[k])):
                        carry[k] = ln[k]
                if "status" in ln and "player" in ln:
                    rows.append({**carry, "player": ln["player"], "status": ln["status"],
                                 "reason": ln.get("reason", "")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df.status.isin(PLAY_PROB)]
    df["play_prob"] = df.status.map(play_probs())
    df["key"] = df.player.map(_key_from_report)
    return df.reset_index(drop=True)


def _norm(s: str) -> str:
    """Lowercase letters only, accents removed ('Nurkić' -> 'nurkic')."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())


def _key_from_report(name: str) -> str:
    """'HollandII,Ronald' -> 'ronaldhollandii' (spaces are stripped in the PDF)."""
    last, _, first = name.partition(",")
    return _norm(first) + _norm(last)


def match_players(report: pd.DataFrame, directory: pd.DataFrame) -> pd.DataFrame:
    """Attach player_id and team_id. directory: player_id index with 'name' and 'team_id'."""
    from nba_api.stats.static import teams as static_teams

    nick = {_norm(t["nickname"]): t["id"] for t in static_teams.get_teams()}
    # Report uses names like 'LAClippers'; the team nickname at the end is unambiguous.
    team_of = lambda name: next((tid for n, tid in nick.items() if _norm(name).endswith(n)), None)
    keys = {}
    for pid, name in directory.name.items():
        keys.setdefault(_norm(name), pid)
    rep = report.copy()
    rep["team_id"] = rep.team.map(team_of)
    rep["player_id"] = rep.key.map(keys)
    return rep


def latest_report(directory: pd.DataFrame, now: dt.datetime | None = None) -> tuple[pd.DataFrame, str] | None:
    found = find_latest(now)
    if not found:
        return None
    url, _ = found
    return match_players(parse(download(url)), directory), url

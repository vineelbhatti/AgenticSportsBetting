"""Live game state (score, period, clock) from stats.nba.com's scoreboard (v3; v2's live fields
lag by many minutes).

Player-level live stats aren't available here: stats.nba.com's box score and play-by-play stay
empty until a game ends, and the NBA's live CDN feed refuses this app. So a live re-simulation
knows the score and time left, and estimates minutes played from each player's expected minutes.
"""
from __future__ import annotations

import re

from nbasim import config

STATUS = {1: "scheduled", 2: "live", 3: "final"}


def _clock_seconds(clock: str | None) -> float:
    """'PT05M38.00S' or '5:38' -> 338.0; '' / None -> 0 (between periods)."""
    c = clock or ""
    m = re.match(r"^PT(\d+)M(\d+(?:\.\d+)?)S$", c) or re.match(r"^\s*(\d+):(\d+(?:\.\d+)?)\s*$", c)
    return int(m.group(1)) * 60 + float(m.group(2)) if m else 0.0


def live_state(game_id: str, date: str) -> dict:
    from nba_api.stats.library.http import NBAStatsHTTP
    d = NBAStatsHTTP().send_api_request(endpoint="scoreboardv3", parameters={"GameDate": date, "LeagueID": "00"},
                                        timeout=config.REQUEST_TIMEOUT).get_dict()
    g = next((x for x in d["scoreboard"]["games"] if x["gameId"] == game_id), None)
    if g is None:
        raise ValueError(f"game {game_id} not on the {date} scoreboard")
    text = str(g.get("gameStatusText") or "").strip()
    clock = _clock_seconds(g.get("gameClock"))
    if re.search(r"half|end of", text, re.I):
        clock = 0.0  # between periods
    return dict(game_id=game_id, status=STATUS.get(int(g.get("gameStatus") or 0), "unknown"), status_text=text,
                period=int(g.get("period") or 0), clock=clock,
                score=(int(g["homeTeam"].get("score") or 0), int(g["awayTeam"].get("score") or 0)))  # (home, away)

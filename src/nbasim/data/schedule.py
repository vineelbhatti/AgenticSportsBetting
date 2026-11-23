"""Schedule-derived pre-game conditions: rest days and back-to-backs."""
from __future__ import annotations

import pandas as pd


def rest_table(games: pd.DataFrame) -> pd.DataFrame:
    """One row per (game_id, team_id): days since that team's previous game (capped at 4)."""
    g = games.copy()
    g["date"] = pd.to_datetime(g.date)
    long = pd.concat([g[["game_id", "date", "home_id"]].rename(columns={"home_id": "team_id"}),
                      g[["game_id", "date", "away_id"]].rename(columns={"away_id": "team_id"})])
    long = long.sort_values(["team_id", "date"])
    long["rest"] = long.groupby("team_id").date.diff().dt.days.clip(upper=4).fillna(4)
    long["b2b"] = long.rest.eq(1)
    return long[["game_id", "team_id", "rest", "b2b"]]


def add_rest(actions: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Adds off_b2b / def_b2b columns to an actions-like table."""
    r = rest_table(games).set_index(["game_id", "team_id"]).b2b
    a = actions.copy()
    a["off_b2b"] = [bool(r.get((g, t), False)) for g, t in zip(a.game_id, a.off_team)]
    a["def_b2b"] = [bool(r.get((g, t), False)) for g, t in zip(a.game_id, a.def_team)]
    return a

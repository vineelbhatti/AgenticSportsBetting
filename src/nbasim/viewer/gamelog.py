"""Player game logs from the local box scores (data/raw/<season>/box), for the viewer's
"last N games" chart. Only games before the requested date are returned (no look-ahead)."""
from __future__ import annotations

import functools

import pandas as pd

from nbasim import config
from nbasim.data.minutes import parse_minutes

COLS = {"gameId": "game_id", "teamTricode": "team", "personId": "player_id", "firstName": "first",
        "familyName": "last", "minutes": "minutes", "comment": "comment", "points": "pts",
        "reboundsTotal": "reb", "assists": "ast", "threePointersMade": "fg3m", "threePointersAttempted": "fg3a",
        "fieldGoalsMade": "fgm", "fieldGoalsAttempted": "fga", "steals": "stl", "blocks": "blk",
        "turnovers": "tov", "plusMinusPoints": "pm", "teamId": "team_id", "homeTeamId": "home_id"}


@functools.lru_cache(maxsize=4)
def season_log(season: str) -> pd.DataFrame:
    games = pd.read_parquet(config.PROCESSED_DIR / season / "games.parquet")
    frames = []
    for gid in games.game_id:
        p = config.RAW_DIR / season / "box" / f"{gid}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p, columns=list(COLS)))
    b = pd.concat(frames, ignore_index=True).rename(columns=COLS)
    b = b.merge(games[["game_id", "date"]], on="game_id")
    b["min"] = b.minutes.map(parse_minutes)
    b["home"] = b.team_id == b.home_id
    # Opponent tricode: the other team in the same game.
    teams = b.groupby(["game_id", "team"]).size().reset_index()[["game_id", "team"]]
    opp = teams.merge(teams, on="game_id", suffixes=("", "_opp"))
    opp = opp[opp.team != opp.team_opp]
    b = b.merge(opp, on=["game_id", "team"], how="left").rename(columns={"team_opp": "opp"})
    b["pra"] = b.pts + b.reb + b.ast
    return b.drop(columns=["minutes", "team_id", "home_id"])


def player_log(player_id: int, before: str, n: int = 20, seasons: tuple[str, ...] = ("2026-27", "2025-26")) -> dict:
    """The player's last `n` games before `before` (YYYY-MM-DD), newest first, and averages."""
    rows = []
    for s in seasons:
        try:
            log = season_log(s)
        except FileNotFoundError:
            continue
        rows.append(log[(log.player_id == player_id) & (log.date < before)])
    df = pd.concat(rows).sort_values("date", ascending=False) if rows else pd.DataFrame()
    if df.empty:
        return {"player_id": player_id, "games": [], "averages": {}}
    played = df[df["min"] > 0]
    stats = ["pts", "reb", "ast", "fg3m", "pra", "min"]
    games = df.head(n).assign(dnp=lambda d: d["min"] <= 0)
    out_cols = ["date", "game_id", "team", "opp", "home", "dnp", "comment", "min", "pts", "reb", "ast", "fg3m", "pra",
                "fg3a", "fgm", "fga", "stl", "blk", "tov", "pm"]
    cur = played[played.date >= f"{seasons[0][:4]}-10-01"]
    return {
        "player_id": player_id, "name": f"{df.iloc[0]['first']} {df.iloc[0]['last']}", "team": df.iloc[0].team,
        "before": before,
        "games": games[out_cols].assign(min=lambda d: d["min"].round(1)).to_dict("records"),
        "averages": {k: {"l5": round(float(played.head(5)[k].mean()), 1) if len(played) else None,
                         "l10": round(float(played.head(10)[k].mean()), 1) if len(played) else None,
                         "season": round(float(cur[k].mean()), 1) if len(cur) else None} for k in stats},
        "season_games": int(len(cur)),
    }

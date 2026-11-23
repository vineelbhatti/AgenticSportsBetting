"""Pre-game minutes expectations, built only from games before each game (no leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.sim.games import parse_minutes


def load_box_minutes(season: str) -> pd.DataFrame:
    """One row per player per game: minutes and whether they started."""
    games = pd.read_parquet(config.PROCESSED_DIR / season / "games.parquet")
    rows = []
    for gid in games.game_id:
        p = config.RAW_DIR / season / "box" / f"{gid}.parquet"
        if not p.exists():
            continue
        b = pd.read_parquet(p, columns=["gameId", "teamId", "personId", "position", "minutes"])
        rows.append(b)
    box = pd.concat(rows, ignore_index=True)
    box = box.rename(columns={"gameId": "game_id", "teamId": "team_id", "personId": "player_id"})
    box["min"] = box.minutes.map(parse_minutes)
    box["started"] = box.position.ne("")
    box = box.merge(games[["game_id", "date"]], on="game_id")
    return box.drop(columns=["minutes", "position"]).sort_values(["date", "game_id"])


def expected_minutes(box: pd.DataFrame, window: int = 10, prior_games: float = 3.0,
                     default: float = 10.0) -> pd.DataFrame:
    """Expected minutes per player before each game = recent average of games played,
    shrunk toward their season-to-date average (or a default for unseen players).

    Only games where the player appeared count, so this is "minutes if he plays".
    """
    box = box.sort_values(["player_id", "date"]).copy()
    played = box["min"].where(box["min"] > 0)
    g = played.groupby(box.player_id)
    recent = g.transform(lambda s: s.shift().rolling(window, min_periods=1).mean())
    n_recent = g.transform(lambda s: s.shift().rolling(window, min_periods=1).count())
    season = g.transform(lambda s: s.shift().expanding().mean())
    base = season.fillna(default)
    box["exp_min"] = ((recent.fillna(0) * n_recent.fillna(0) + base * prior_games)
                      / (n_recent.fillna(0) + prior_games))
    box["starter_rate"] = box.groupby("player_id").started.transform(
        lambda s: s.shift().rolling(window, min_periods=1).mean()).fillna(0)
    return box

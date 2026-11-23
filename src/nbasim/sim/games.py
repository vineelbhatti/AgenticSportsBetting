"""Build simulation inputs for a real historical game from its box score."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nbasim import config


def parse_minutes(m) -> float:
    s = str(m or "")
    if not s:
        return 0.0
    if ":" in s:
        mm, ss = s.split(":")
        return float(mm) + float(ss) / 60
    return float(s)


def game_spec(season: str, game_id: str) -> dict:
    """Rosters, starters, and actual minutes for a past game.

    Actual minutes are only appropriate for testing the engine. For real
    predictions, minutes come from the pre-game layer / coach agent instead.
    """
    box = pd.read_parquet(config.RAW_DIR / season / "box" / f"{game_id}.parquet")
    box["min"] = box.minutes.map(parse_minutes)
    box = box[box["min"] > 0]
    home, away = int(box.homeTeamId.iloc[0]), int(box.awayTeamId.iloc[0])
    hb, ab = box[box.teamId == home], box[box.teamId == away]
    n_h = len(hb)
    starters = [np.where(hb.position.ne("").to_numpy())[0][:5],
                n_h + np.where(ab.position.ne("").to_numpy())[0][:5]]
    return dict(
        game_id=game_id, home=home, away=away,
        home_ids=hb.personId.astype(int).tolist(), away_ids=ab.personId.astype(int).tolist(),
        starters=starters,
        target_min=np.concatenate([hb["min"].to_numpy(), ab["min"].to_numpy()]),
        box=box,
    )

"""How well do pre-game expected minutes match actual minutes? (no simulation needed)

Scores every active player (played or coach's-decision DNP) in games on/after --start:
  - old:    10-game average shrunk to season average (the previous method; its injury
            redistribution added ~2 min/player of bias on top, not reproduced here)
  - raw:    exp_raw (2-game half-life average, shrunk to career average)
  - scaled: exp_min (raw, scaled so each team's active players sum to a full game)

    python scripts/validate_pregame_minutes.py --start 2025-10-01
"""
import argparse

import numpy as np
import pandas as pd

from nbasim.data.minutes import expected_minutes, load_box_minutes
from nbasim.pipeline import available_seasons


def old_method(box: pd.DataFrame, window: int = 10, prior_games: float = 3.0, default: float = 10.0):
    box = box.sort_values(["player_id", "date"])
    played = box["min"].where(box["min"] > 0)
    g = played.groupby(box.player_id)
    recent = g.transform(lambda s: s.shift().rolling(window, min_periods=1).mean())
    n = g.transform(lambda s: s.shift().rolling(window, min_periods=1).count())
    season = g.transform(lambda s: s.shift().expanding().mean()).fillna(default)
    return ((recent.fillna(0) * n.fillna(0) + season * prior_games) / (n.fillna(0) + prior_games)).reindex(box.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-10-01")
    a = ap.parse_args()
    box = pd.concat([load_box_minutes(s) for s in available_seasons()], ignore_index=True)
    box["old"] = old_method(box)
    e = expected_minutes(box.drop(columns="old")).merge(box[["game_id", "player_id", "old"]], on=["game_id", "player_id"])
    d = e[(e.date >= a.start) & e.available]
    tier = pd.cut(d.old, [-1, 12, 20, 28, 48], labels=["<12", "12-20", "20-28", "28+"])
    print(f"{len(d)} active player-games since {a.start}  (mean abs error / bias = actual - predicted)")
    for col in ("old", "exp_raw", "exp_min"):
        err = d["min"] - d[col]
        by = " ".join(f"{k}: {v.abs().mean():.2f}/{v.mean():+.2f}" for k, v in err.groupby(tier, observed=True))
        print(f"  {col:8s} MAE {err.abs().mean():.2f} bias {err.mean():+.2f}   by expected-minutes tier  {by}")


if __name__ == "__main__":
    main()

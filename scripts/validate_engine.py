"""Check the engine's mechanics: fit on earlier games, simulate later games using
each player's actual minutes as targets, and compare team-level totals to reality.

    python scripts/validate_engine.py --season 2021-22 --test 60 --sims 20
"""
import argparse
import time

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.model.endgame import fit_endgame_model
from nbasim.model.player import fit_player_model
from nbasim.model.team import fit_team_model
from nbasim.sim.calibrate import calibrate_pace, real_possessions_per_game
from nbasim.sim.games import game_spec
from nbasim.sim.params import GameParams
from nbasim.sim.run import simulate

COLS = {"points": "pts", "fieldGoalsMade": "fgm", "threePointersMade": "fg3m", "freeThrowsMade": "ftm",
        "fieldGoalsAttempted": "fga", "threePointersAttempted": "fg3a", "freeThrowsAttempted": "fta",
        "reboundsOffensive": "oreb", "reboundsDefensive": "dreb", "assists": "ast", "turnovers": "tov",
        "steals": "stl", "blocks": "blk", "foulsPersonal": "pf"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2021-22")
    ap.add_argument("--test", type=int, default=60)
    ap.add_argument("--sims", type=int, default=20)
    ap.add_argument("--calib-games", type=int, default=40)
    a = ap.parse_args()
    d = config.PROCESSED_DIR / a.season
    games = pd.read_parquet(d / "games.parquet").sort_values("date")
    acts, rebs, fouls, poss = (pd.read_parquet(d / f) for f in
                               ("actions.parquet", "rebounds.parquet", "fouls.parquet", "possessions.parquet"))
    test_ids = games.game_id.iloc[-a.test:].tolist()
    train_ids = games.game_id.iloc[:-a.test].tolist()
    train = lambda df: df[df.game_id.isin(train_ids)]
    pm = fit_player_model(train(acts), train(rebs))
    tm = fit_team_model(train(acts), train(fouls))
    em = fit_endgame_model(train(poss), train(acts), train(fouls), dict(zip(pm.players.tolist(), pm.ft)))

    calib = [game_spec(a.season, g) for g in train_ids[-a.calib_games:]]
    f = calibrate_pace(pm, tm, calib, real_possessions_per_game(train(poss)))
    print(f"pace calibration factor: {f:.3f}")

    real, sim, t0 = [], [], time.time()
    for gid in test_ids:
        g = game_spec(a.season, gid)
        gp = GameParams.build(pm, tm, g["home_ids"], g["away_ids"], g["home"], g["away"])
        sb, _ = simulate(gp, g["starters"], g["target_min"], n_sims=a.sims, seed=int(gid) % 2**32,
                         endgame=em)
        sim.append(sb.groupby(["sim", "team"])[list(COLS.values())].sum().groupby("team").mean())
        box = g["box"]
        real.append(box.groupby(box.teamId == g["away"])[list(COLS)].sum().rename(columns=COLS))
    el = time.time() - t0
    s = pd.concat(sim).mean()
    r = pd.concat(real).mean()
    for x in (r, s):
        x["fg%"] = 100 * x.fgm / x.fga
        x["3p%"] = 100 * x.fg3m / x.fg3a
        x["ft%"] = 100 * x.ftm / x.fta
        x["poss"] = x.fga + 0.44 * x.fta + x.tov - x.oreb
    print(f"{len(test_ids)} games x {a.sims} sims in {el:.0f}s ({el / len(test_ids) / a.sims * 1000:.0f} ms/sim)")
    print(pd.DataFrame({"real": r.round(1), "sim": s.round(1), "diff": (s - r).round(1)}).to_string())


if __name__ == "__main__":
    main()

"""Check the learned coach: fit on earlier games, then simulate later games using only
pre-game info (starters + expected minutes) and compare simulated minutes to actual.

    python scripts/validate_minutes.py --season 2021-22 --test 60 --sims 30
"""
import argparse
import time

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.data.minutes import expected_minutes, load_box_minutes
from nbasim.model.coach import fit_coach_model
from nbasim.model.player import fit_player_model
from nbasim.model.team import fit_team_model
from nbasim.sim.calibrate import calibrate_coach
from nbasim.sim.coach import LearnedCoach
from nbasim.sim.games import game_spec
from nbasim.sim.params import GameParams
from nbasim.sim.run import simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2021-22")
    ap.add_argument("--test", type=int, default=60)
    ap.add_argument("--sims", type=int, default=30)
    ap.add_argument("--calib-games", type=int, default=40)
    ap.add_argument("--calib-sims", type=int, default=12)
    a = ap.parse_args()
    d = config.PROCESSED_DIR / a.season
    games = pd.read_parquet(d / "games.parquet").sort_values("date")
    ev, acts, rebs, fouls = (pd.read_parquet(d / f) for f in
                             ("events.parquet", "actions.parquet", "rebounds.parquet", "fouls.parquet"))
    test_ids = games.game_id.iloc[-a.test:].tolist()
    train_ids = set(games.game_id) - set(test_ids)
    tr = lambda df: df[df.game_id.isin(train_ids)]
    pm = fit_player_model(tr(acts), tr(rebs))
    tm = fit_team_model(tr(acts), tr(fouls))
    size = dict(zip(pm.players.tolist(), np.log(pm.reb_def_w)))
    exp = expected_minutes(load_box_minutes(a.season))
    cm = fit_coach_model(tr(ev), tr(exp), size)
    exp_idx = exp.set_index(["game_id", "player_id"])

    def run_games(coach_model, gids, sims):
        rows = []
        for gid in gids:
            g = game_spec(a.season, gid)
            ids = g["home_ids"] + g["away_ids"]
            e = exp_idx.loc[[(gid, p) for p in ids]]
            gp = GameParams.build(pm, tm, g["home_ids"], g["away_ids"], g["home"], g["away"])
            sz = np.array([size.get(p, 0.0) for p in ids])
            factory = lambda gg, rng: LearnedCoach(gg, coach_model, g["starters"], e.exp_min.to_numpy(),
                                                   e.starter_rate.to_numpy(), sz, rng)
            sb, _ = simulate(gp, n_sims=sims, seed=int(gid) % 2**32, coach_factory=factory)
            m = sb.groupby("player_id")["min"].agg(["mean", "std"])
            rows.append(pd.DataFrame({"game_id": gid, "player_id": ids, "actual": g["target_min"],
                                      "exp_min": e.exp_min.to_numpy(), "sim_mean": m.loc[ids, "mean"].to_numpy(),
                                      "sim_sd": m.loc[ids, "std"].to_numpy()}))
        return pd.concat(rows)

    calib_ids = [g for g in games.game_id if g in train_ids][-a.calib_games:]
    t0 = time.time()
    def arrays(c):
        r = run_games(c, calib_ids, a.calib_sims)
        return r.sim_mean.to_numpy(), r.sim_sd.to_numpy(), r.actual.to_numpy(), r.exp_min.to_numpy()
    print("calibrating coach on", len(calib_ids), "training games...")
    cm_cal = calibrate_coach(arrays, cm)
    print(f"done in {time.time() - t0:.0f}s, chosen: {cm_cal.meta['calib']}")

    for label, model in (("uncalibrated", cm), ("calibrated", cm_cal)):
        r = run_games(model, test_ids, a.sims)
        report(label, r)


def report(label, r):
    print(f"\n== {label}: {len(r)} player-games")
    print(f"MAE  pre-game expected minutes: {np.abs(r.exp_min - r.actual).mean():.2f}")
    print(f"MAE  simulated mean minutes:    {np.abs(r.sim_mean - r.actual).mean():.2f}")
    bins = pd.cut(r.exp_min, [0, 10, 20, 28, 34, 48])
    print(r.groupby(bins, observed=True)[["actual", "exp_min", "sim_mean", "sim_sd"]].mean().round(1).to_string())
    print("within 1 sd:", round(((r.actual - r.sim_mean).abs() <= r.sim_sd).mean(), 3))


if __name__ == "__main__":
    main()

"""Does knowing the head coach improve minutes predictions?

Fits two coach models on games before each test window (league-average coach vs. per-coach
tendencies), applies the same calibration to both, and compares simulated minutes with
actual minutes on the window's games. Uses the players who dressed and the actual starters,
so only the rotation decisions differ between the two models.

    python scripts/validate_coaches.py --bundle data/models/bundle_2026-11-16_week.pkl
"""
import argparse

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.data.coaches import coach_map, head_coaches
from nbasim.model.coach import fit_coach_model
from nbasim.pipeline import ModelBundle, load_tables, pregame_inputs, pregame_spec, simulate_game
from nbasim.sim.calibrate import adjusted_coach

WINDOWS = [("2026-03-01", "2026-03-15"), ("2026-11-09", "2026-11-23")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--sims", type=int, default=40)
    ap.add_argument("--coach-games", type=int, default=1200)
    ap.add_argument("--coach-ridge", type=float, default=40.0)
    a = ap.parse_args()
    b = ModelBundle.load(a.bundle)
    seasons = b.meta["seasons"]
    T = load_tables(seasons)
    coach_of = coach_map(seasons, T["games"])
    calib = b.cm.meta.get("calib", {"role_shift": 0.25, "feedback": 0.0})
    names = {**{int(r.coach_id): r.coach_name for s in seasons for r in head_coaches(s).itertuples()}}
    box = b.exp
    rows = []
    for start, end in WINDOWS:
        before = T["games"][T["games"].date < start].sort_values("date").game_id.iloc[-a.coach_games:]
        ev = T["events"][T["events"].game_id.isin(before)]
        ex = box[box.game_id.isin(before)]
        models = {"league coach": fit_coach_model(ev, ex, b.size),
                  "per-coach": fit_coach_model(ev, ex, b.size, coach_of=coach_of, coach_ridge=a.coach_ridge)}
        models = {k: adjusted_coach(m, calib["role_shift"], calib["feedback"]) for k, m in models.items()}
        print(f"window {start}..{end}: {models['per-coach'].meta['n_coaches']} coaches with own tendencies")
        test = T["games"][(T["games"].date >= start) & (T["games"].date < end)]
        for g in test.itertuples():
            # Players who actually dressed + actual starters, so absences don't swamp the
            # coaching signal (this test isolates rotation decisions).
            spec = pregame_spec(g.season, g.game_id)
            spec.update(date=g.date)
            inp = pregame_inputs(b, spec)
            actual = box[box.game_id == g.game_id].set_index("player_id")["min"]
            for label, cm in models.items():
                sim, _ = simulate_game(b, inp, n_sims=a.sims, cm=cm, seed=1)
                m = sim.groupby("player_id")["min"].mean()
                for pid in inp["ids"]:
                    team = g.home_id if pid in inp["home_ids"] else g.away_id
                    rows.append(dict(window=start, model=label, game_id=g.game_id, player_id=pid,
                                     coach=names.get(coach_of.get((g.game_id, int(team))), "?"),
                                     exp_min=inp["exp_min"][inp["ids"].index(pid)],
                                     sim=m.get(pid, 0.0), actual=actual.get(pid, 0.0)))
    r = pd.DataFrame(rows)
    r["err"] = (r.sim - r.actual).abs()
    out = config.DATA_DIR / "backtests" / "coach_effects.parquet"
    r.to_parquet(out, index=False)
    print("\nMinutes MAE (lower is better):")
    print(r.pivot_table(index="window", columns="model", values="err", aggfunc="mean").round(3).to_string())
    starters = r[r.exp_min >= 28]
    print("\nStarters / heavy-minute players only:")
    print(starters.pivot_table(index="window", columns="model", values="err", aggfunc="mean").round(3).to_string())
    # Coaches whose rotations differ most from the league coach
    pc = r[r.model == "per-coach"].assign(bias_league=r[r.model == "league coach"].set_index(
        ["game_id", "player_id"]).loc[list(zip(r[r.model == "per-coach"].game_id, r[r.model == "per-coach"].player_id))]
        .sim.to_numpy())
    top = pc[pc.exp_min >= 28].groupby("coach").apply(
        lambda d: pd.Series({"games": d.game_id.nunique(), "actual": d.actual.mean(),
                             "per-coach sim": d.sim.mean(), "league sim": d.bias_league.mean()}),
        include_groups=False)
    print("\nAvg minutes of heavy-minute players, by coach (largest league-model miss first):")
    top["league miss"] = (top["league sim"] - top.actual).abs()
    print(top.sort_values("league miss", ascending=False).head(10).round(1).to_string())


if __name__ == "__main__":
    main()

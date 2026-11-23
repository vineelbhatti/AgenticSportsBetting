"""Simulate an upcoming (or any) game and save the box scores.

    python scripts/predict_game.py --bundle data/models/bundle_2022-02-15.pkl --home BOS --away MIA
    python scripts/predict_game.py ... --out "Jimmy Butler" --sims 5000
    python scripts/predict_game.py ... --b2b-away

Roster = players who appeared for each team in its last 5 games before the bundle date,
starters = the five most frequent recent starters (both can be overridden later).
Output: data/sims/<home>_<away>_<date>.parquet  (one row per sim per player) + printed summary.
"""
import argparse

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.pipeline import ModelBundle, pregame_inputs, simulate_game
from nbasim.report import player_directory, player_summary, team_summary


def recent_roster(bundle: ModelBundle, team_id: int, n_games: int = 5):
    ex = bundle.exp[(bundle.exp.team_id == team_id) & (bundle.exp.date < bundle.as_of) & (bundle.exp["min"] > 0)]
    last = ex.drop_duplicates("game_id").sort_values("date").game_id.tail(n_games)
    ex = ex[ex.game_id.isin(last)]
    ids = ex.player_id.unique().tolist()
    starts = ex.groupby("player_id").started.mean().reindex(ids).fillna(0)
    return ids, starts.sort_values(ascending=False).index[:5].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--home", required=True)
    ap.add_argument("--away", required=True)
    ap.add_argument("--sims", type=int, default=5000)
    ap.add_argument("--jobs", type=int, default=6, help="CPU processes to use")
    ap.add_argument("--out", action="append", default=[], help="player name ruled out (repeatable)")
    ap.add_argument("--b2b-home", action="store_true")
    ap.add_argument("--b2b-away", action="store_true")
    a = ap.parse_args()

    bundle = ModelBundle.load(a.bundle)
    names = player_directory(bundle.meta["seasons"])
    team_ids = names.drop_duplicates("team").set_index("team").team_id
    home, away = int(team_ids[a.home]), int(team_ids[a.away])
    h_ids, h_st = recent_roster(bundle, home)
    a_ids, a_st = recent_roster(bundle, away)
    out_ids = [int(names.index[names.name == n][0]) for n in a.out]
    spec = dict(home=home, away=away, home_ids=h_ids, away_ids=a_ids,
                starters=[[h_ids.index(p) for p in h_st], [len(h_ids) + a_ids.index(p) for p in a_st]],
                b2b=(a.b2b_home, a.b2b_away))
    inp = pregame_inputs(bundle, spec, out=out_ids)
    box, teams = simulate_game(bundle, inp, n_sims=a.sims, n_jobs=a.jobs)

    path = config.DATA_DIR / "sims" / f"{a.home}_{a.away}_{bundle.as_of}{'_out' if out_ids else ''}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    box.merge(teams, on="sim").to_parquet(path, index=False)
    pd.set_option("display.width", 200)
    print(f"\n{a.away} @ {a.home}  ({a.sims} sims, models as of {bundle.as_of})"
          + (f"  OUT: {', '.join(a.out)}" if a.out else ""))
    print(team_summary(teams).to_string())
    print()
    print(player_summary(box, names).to_string())
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()

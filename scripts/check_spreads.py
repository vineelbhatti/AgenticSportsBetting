"""Quick check of team-strength discrimination: refit only the player model as of the
bundle date, simulate held-out games, and compare predicted margins to actual.

    python scripts/check_spreads.py --bundle data/models/bundle_2022-02-15_hl60.pkl --test 150 --sims 150
"""
import argparse

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.data.schedule import add_rest
from nbasim.model.player import fit_player_model
from nbasim.pipeline import (ModelBundle, adjust_league_level, load_tables, pregame_inputs, pregame_spec,
                             recency_weights, simulate_game)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--test", type=int, default=150)
    ap.add_argument("--sims", type=int, default=150)
    ap.add_argument("--refit", action="store_true", help="refit the player model with current code")
    a = ap.parse_args()
    b = ModelBundle.load(a.bundle)
    T = load_tables(b.meta["seasons"])
    if a.refit:
        before = {k: v[v.date < b.as_of] for k, v in T.items()}
        hl = b.meta.get("half_life", 120)
        acts = add_rest(before["actions"].assign(w=recency_weights(before["actions"].date, b.as_of, hl)), T["games"])
        rebs = before["rebounds"].assign(w=recency_weights(before["rebounds"].date, b.as_of, hl))
        lead = b.pm.ctx_coef.get("lead", -0.05)
        b.pm = fit_player_model(acts, rebs)
        adjust_league_level(b.pm, acts, b.as_of)
        b.pm.ctx_coef["lead"] = lead
    games = T["games"][T["games"].date >= b.as_of].sort_values("date").head(a.test)
    finals = T["events"][T["events"].game_id.isin(games.game_id)].groupby("game_id").tail(1).set_index("game_id")
    rows = []
    for g in games.itertuples():
        inp = pregame_inputs(b, pregame_spec(g.season, g.game_id))
        _, t = simulate_game(b, inp, n_sims=a.sims, n_jobs=4)
        rows.append(dict(pred=(t.home - t.away).mean(), sd=(t.home - t.away).std(),
                         actual=finals.at[g.game_id, "home_score"] - finals.at[g.game_id, "away_score"]))
    r = pd.DataFrame(rows)
    print(f"sd of predicted margins {r.pred.std():.2f} | corr with actual {np.corrcoef(r.pred, r.actual)[0, 1]:.3f} | "
          f"slope {np.polyfit(r.pred, r.actual, 1)[0]:.2f} | rmse {np.sqrt(((r.actual - r.pred) ** 2).mean()):.2f} | "
          f"sim sd {r.sd.mean():.2f}")


if __name__ == "__main__":
    main()

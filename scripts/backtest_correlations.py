"""Do simulated correlations between stats match reality? (The core of SGP pricing.)

For each held-out game, simulate, then for many pairs of outcomes compare:
  1. correlation: the sim's within-game correlation vs. the real correlation of
     standardized surprises z = (actual - sim mean) / sim sd, pooled across games.
     If the sim's joint structure is right, these match.
  2. joint hits: for 2-leg "overs" at lines near the sim mean, the sim's joint
     probability vs. the independence product vs. the actual joint hit rate.
     This is directly how an SGP is priced.

    python scripts/backtest_correlations.py --bundle data/models/bundle_2022-02-15.pkl --test 150
"""
import argparse
import time

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.pipeline import ModelBundle, pregame_inputs, pregame_spec, simulate_game
from nbasim.sim.games import parse_minutes

BOX_COLS = {"points": "pts", "reboundsTotal": "reb", "assists": "ast", "threePointersMade": "fg3m"}


def pair_specs(inp, sim):
    """List of (pair_type, (who_a, stat_a), (who_b, stat_b)). who = player id, or 'total' /
    ('margin', team)."""
    mins = sim.groupby("player_id")["min"].mean()
    pairs = []
    tops = {}
    for team, roster in ((0, inp["home_ids"]), (1, inp["away_ids"])):
        top = sorted(roster, key=lambda p: -mins.get(p, 0))[:3]
        tops[team] = top
        for p in top:
            pairs += [("same player: pts-ast", (p, "pts"), (p, "ast")),
                      ("same player: pts-reb", (p, "pts"), (p, "reb")),
                      ("same player: pts-3pm", (p, "pts"), (p, "fg3m")),
                      ("same player: reb-ast", (p, "reb"), (p, "ast")),
                      ("player pts - game total", (p, "pts"), ("total", None)),
                      ("player pts - own team margin", (p, "pts"), (("margin", team), None))]
        a, b, c = top
        pairs += [("teammates: pts-pts", (a, "pts"), (b, "pts")), ("teammates: pts-pts", (a, "pts"), (c, "pts")),
                  ("teammates: reb-reb", (a, "reb"), (b, "reb")),
                  ("teammates: ast-pts", (a, "ast"), (b, "pts")), ("teammates: ast-pts", (b, "ast"), (a, "pts"))]
    pairs += [("opponents: pts-pts", (tops[0][0], "pts"), (tops[1][0], "pts")),
              ("opponents: reb-reb", (tops[0][0], "reb"), (tops[1][0], "reb"))]
    return pairs


def series(sim, teams, who, stat):
    if who == "total":
        return (teams.home + teams.away).to_numpy(float)
    if isinstance(who, tuple):
        m = (teams.home - teams.away).to_numpy(float)
        return m if who[1] == 0 else -m
    return sim[sim.player_id == who].sort_values("sim")[stat].to_numpy(float)


def actual_value(box, who, stat, inp):
    hp = box[box.personId.isin(inp["home_ids"])].pts.sum()
    ap = box[box.personId.isin(inp["away_ids"])].pts.sum()
    if who == "total":
        return hp + ap
    if isinstance(who, tuple):
        return (hp - ap) if who[1] == 0 else (ap - hp)
    r = box[box.personId == who]
    return float(r[stat].iloc[0]) if len(r) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--test", type=int, default=150)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    bundle = ModelBundle.load(a.bundle)
    seasons = bundle.meta["seasons"]
    games = pd.concat([pd.read_parquet(config.PROCESSED_DIR / s / "games.parquet") for s in seasons])
    test = games[games.date >= bundle.as_of].sort_values("date").head(a.test)

    rows, t0 = [], time.time()
    for i, g in enumerate(test.itertuples()):
        inp = pregame_inputs(bundle, pregame_spec(g.season, g.game_id))
        sim, teams = simulate_game(bundle, inp, n_sims=a.sims, seed=int(g.game_id) % 2**32, n_jobs=a.jobs)
        teams = teams.sort_values("sim")
        box = pd.read_parquet(config.RAW_DIR / g.season / "box" / f"{g.game_id}.parquet").rename(columns=BOX_COLS)
        box = box[box.minutes.map(parse_minutes) > 0]
        for ptype, (wa, sa), (wb, sb) in pair_specs(inp, sim):
            xa, xb = series(sim, teams, wa, sa), series(sim, teams, wb, sb)
            ya, yb = actual_value(box, wa, sa, inp), actual_value(box, wb, sb, inp)
            if np.isnan(ya) or np.isnan(yb) or xa.std() == 0 or xb.std() == 0:
                continue  # player didn't play
            la, lb = np.floor(xa.mean()) + 0.5, np.floor(xb.mean()) + 0.5
            oa, ob = xa > la, xb > lb
            rows.append(dict(
                game_id=g.game_id, pair=ptype, sim_corr=np.corrcoef(xa, xb)[0, 1],
                za=(ya - xa.mean()) / xa.std(), zb=(yb - xb.mean()) / xb.std(),
                p_joint=(oa & ob).mean(), p_indep=oa.mean() * ob.mean(),
                hit=float((ya > la) and (yb > lb))))
        print(f"  {i + 1}/{len(test)} games, {time.time() - t0:.0f}s", end="\r", flush=True)

    r = pd.DataFrame(rows)
    out = config.DATA_DIR / "backtests" / f"correlations_{bundle.as_of}.parquet"
    r.to_parquet(out, index=False)

    def summarize(d):
        n = len(d)
        real = np.corrcoef(d.za, d.zb)[0, 1]
        return pd.Series({
            "n": n, "sim corr": d.sim_corr.mean(), "real corr": real, "+/- (2se)": 2 / np.sqrt(n),
            "P(both) sim": d.p_joint.mean(), "P(both) indep": d.p_indep.mean(), "actual": d.hit.mean()})

    pd.set_option("display.width", 200)
    print(f"\n{test.game_id.nunique()} games -> {out}")
    print(r.groupby("pair").apply(summarize, include_groups=False).round(3).to_string())


if __name__ == "__main__":
    main()

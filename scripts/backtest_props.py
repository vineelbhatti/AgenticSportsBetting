"""Backtest player stat distributions on games after a cutoff date.

Fits every model with data before --as-of, simulates the next --test games from
pre-game info only (available players, starters, expected minutes), and checks:
  - calibration: PIT coverage and reliability of P(over line)
  - accuracy vs. a naive baseline (player's last 10 games), via MAE and CRPS

    python scripts/backtest_props.py --as-of 2022-01-15 --test 80 --sims 400
"""
import argparse
import time

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.pipeline import ModelBundle, fit_bundle, pregame_inputs, pregame_spec, simulate_game
from nbasim.sim.games import parse_minutes

STATS = {"pts": "points", "reb": "reboundsTotal", "ast": "assists", "fg3m": "threePointersMade", "min": "minutes"}


def load_boxes(seasons):
    rows = []
    for s in seasons:
        games = pd.read_parquet(config.PROCESSED_DIR / s / "games.parquet")
        for gid, date in zip(games.game_id, games.date):
            p = config.RAW_DIR / s / "box" / f"{gid}.parquet"
            if p.exists():
                b = pd.read_parquet(p, columns=["gameId", "personId", *[c for c in STATS.values()]])
                b["date"] = date
                rows.append(b)
    b = pd.concat(rows, ignore_index=True).rename(columns={"gameId": "game_id", "personId": "player_id"})
    b = b.rename(columns={v: k for k, v in STATS.items()})
    b["min"] = b["min"].map(parse_minutes)
    return b[b["min"] > 0].sort_values("date")


def crps(samples, y):
    x = np.sort(np.asarray(samples, float))
    n = len(x)
    return np.abs(x - y).mean() - (2 * np.arange(1, n + 1) - n - 1).dot(x) / n**2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", required=True)
    ap.add_argument("--test", type=int, default=80)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--bundle", help="load a saved bundle instead of fitting")
    ap.add_argument("--half-life", type=float, default=240.0, help="recency half-life in days")
    ap.add_argument("--score-effect", type=float, help="fix score effect instead of calibrating")
    ap.add_argument("--tag", default="", help="suffix for output files")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    bundle = (ModelBundle.load(a.bundle) if a.bundle else
              fit_bundle(a.as_of, half_life_days=a.half_life, score_effect=a.score_effect))
    if not a.bundle:
        print("saved", bundle.save(config.DATA_DIR / "models" / f"bundle_{a.as_of}{a.tag}.pkl"))
    seasons = bundle.meta["seasons"]
    games = pd.concat([pd.read_parquet(config.PROCESSED_DIR / s / "games.parquet") for s in seasons])
    test = games[games.date >= a.as_of].sort_values("date").head(a.test)
    boxes = load_boxes(seasons)

    rows, team_rows, t0 = [], [], time.time()
    for g in test.itertuples():
        inp = pregame_inputs(bundle, pregame_spec(g.season, g.game_id))
        sim, tsim = simulate_game(bundle, inp, n_sims=a.sims, seed=int(g.game_id) % 2**32)
        actual = boxes[boxes.game_id == g.game_id].set_index("player_id")
        hp = actual.loc[actual.index.isin(inp["home_ids"]), "pts"].sum()
        ap_ = actual.loc[actual.index.isin(inp["away_ids"]), "pts"].sum()
        for name, x, y in (("margin", tsim.home - tsim.away, hp - ap_), ("total", tsim.home + tsim.away, hp + ap_)):
            x = x.to_numpy()
            team_rows.append(dict(game_id=g.game_id, stat=name, actual=y, sim_mean=x.mean(), sim_sd=x.std(),
                                  pit=(x < y).mean() + rng.random() * (x == y).mean()))
        hist = boxes[boxes.date < g.date]
        for pid in inp["ids"]:
            if pid not in actual.index:
                continue
            s = sim[sim.player_id == pid]
            past = hist[hist.player_id == pid].tail(10)
            for stat in STATS:
                x = s[stat].to_numpy()
                y = float(actual.at[pid, stat])
                base = past[stat].to_numpy() if len(past) else np.array([0.0])
                line = np.floor(base.mean()) + 0.5  # pseudo book line near recent average
                rows.append(dict(
                    game_id=g.game_id, player_id=pid, stat=stat, actual=y,
                    sim_mean=x.mean(), base_mean=base.mean(), n_past=len(past),
                    pit=(x < y).mean() + rng.random() * (x == y).mean(),
                    crps_sim=crps(x, y), crps_base=crps(base, y),
                    line=line, p_over=(x > line).mean(), hit=float(y > line)))
        print(f"  {len(rows) // len(STATS)} player-games, {time.time() - t0:.0f}s", end="\r")
    r = pd.DataFrame(rows)
    r = r[r.n_past >= 3]  # baseline needs some history
    out = config.DATA_DIR / "backtests" / f"props_{a.as_of}{a.tag}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    r.to_parquet(out, index=False)
    print(f"\n{test.game_id.nunique()} games, {r.groupby('stat').size().iloc[0]} player-games  -> {out}")

    summ = r.groupby("stat").apply(lambda d: pd.Series({
        "MAE sim": (d.sim_mean - d.actual).abs().mean(),
        "MAE base": (d.base_mean - d.actual).abs().mean(),
        "CRPS sim": d.crps_sim.mean(),
        "CRPS base": d.crps_base.mean(),
        "bias": (d.sim_mean - d.actual).mean(),
        "PIT 10-90%": ((d.pit > 0.1) & (d.pit < 0.9)).mean(),  # 0.80 if calibrated
        "PIT 25-75%": ((d.pit > 0.25) & (d.pit < 0.75)).mean(),  # 0.50 if calibrated
    }), include_groups=False)
    print(summ.round(3).to_string())

    t = pd.DataFrame(team_rows)
    t.to_parquet(out.with_name(out.stem + "_teams.parquet"), index=False)
    print("\nTeam level:")
    print(t.groupby("stat").apply(lambda d: pd.Series({
        "sim sd": d.sim_sd.mean(), "actual rmse": np.sqrt(((d.actual - d.sim_mean) ** 2).mean()),
        "bias": (d.sim_mean - d.actual).mean(),
        "PIT 25-75%": ((d.pit > 0.25) & (d.pit < 0.75)).mean()}), include_groups=False).round(2).to_string())

    print("\nReliability of P(over pseudo-line), all stats except minutes:")
    q = r[r.stat != "min"].copy()
    q["bucket"] = pd.cut(q.p_over, [0, .2, .35, .45, .55, .65, .8, 1], include_lowest=True)
    print(q.groupby("bucket", observed=True).agg(n=("hit", "size"), predicted=("p_over", "mean"),
                                                   actual=("hit", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()

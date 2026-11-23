"""Out-of-sample test on one week of games, using only information available before tip-off.

1. Fit every model with games before --start (the test week is never seen).
2. For each game in [start, start + days): rosters from each team's recent games (trades
   handled), starters = most frequent recent starters, back-to-backs from the schedule, and
   the official injury report from before tip (Out removed; Questionable etc. sampled).
3. Simulate, then score:
   - a random sample of (player, stat) picks: prediction vs. actual
   - all player-stats: coverage of predicted ranges and error vs. the last-10-games average

    python scripts/test_week.py --start 2026-11-16 --picks 100
"""
import argparse
import datetime as dt
import time

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.data.injuries import ET, find_latest, download, match_players, parse
from nbasim.pipeline import ModelBundle, fit_bundle, simulate_with_availability, spec_for_matchup
from nbasim.report import player_directory
from nbasim.sim.games import parse_minutes

STATS = {"pts": "points", "reb": "reboundsTotal", "ast": "assists", "fg3m": "threePointersMade"}


def report_before_tip(date: str, tip_et: str | None, directory):
    """Latest injury report at least 30 minutes before tip (default tip 19:00 ET)."""
    tip = dt.datetime.fromisoformat(f"{date}T{tip_et or '19:00'}").replace(tzinfo=ET)
    found = find_latest(tip - dt.timedelta(minutes=30), lookback_hours=8)
    if not found:
        return None, None
    rep = match_players(parse(download(found[0])), directory)
    return rep[rep.date == pd.Timestamp(date).strftime("%m/%d/%Y")], found[0].rsplit("/", 1)[1]


def tip_times(rep: pd.DataFrame) -> dict:
    """matchup ('AWY@HOM') -> 'HH:MM' 24h ET, read from the injury report."""
    out = {}
    for m, t in rep[["matchup", "time"]].drop_duplicates().itertuples(index=False):
        try:
            out[m] = dt.datetime.strptime(t.replace("(ET)", "").strip(), "%I:%M").strftime("%H:%M")
        except (ValueError, AttributeError):
            continue
    # Report times are 12h without AM/PM; NBA tips are afternoon/evening.
    return {m: f"{int(h) + 12 if int(h) < 12 else int(h)}:{mm}" for m, (h, mm) in
            ((m, t.split(":")) for m, t in out.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="first test date; models use games before it")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--picks", type=int, default=100)
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seasons", nargs="+", default=["2025-26", "2026-27"])
    ap.add_argument("--bundle", help="reuse a saved bundle fit as of --start")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--half-life", type=float, default=120.0)
    ap.add_argument("--tag", default="", help="suffix for output folder / bundle name")
    a = ap.parse_args()
    t0 = time.time()

    if a.bundle:
        bundle = ModelBundle.load(a.bundle)
        assert bundle.as_of == a.start, "bundle must be fit as of the test start"
    else:
        bundle = fit_bundle(a.start, seasons=a.seasons, half_life_days=a.half_life, score_effect=-0.05)
        print("saved", bundle.save(config.DATA_DIR / "models" / f"bundle_{a.start}_week{a.tag}.pkl"))

    directory = player_directory(a.seasons)
    abbr = directory.drop_duplicates("team_id").set_index("team_id").team
    end = (pd.Timestamp(a.start) + pd.Timedelta(days=a.days)).date().isoformat()
    games = pd.concat([pd.read_parquet(config.PROCESSED_DIR / s / "games.parquet") for s in a.seasons])
    games = games[(games.date >= a.start) & (games.date < end)].sort_values(["date", "game_id"])
    season_of = games.set_index("game_id").season
    print(f"test week {a.start} .. {end}: {len(games)} games  (models as of {bundle.as_of})")

    # Box scores: actual results for the test, and recent history for the baseline.
    box_rows = []
    for s in a.seasons:
        g = pd.read_parquet(config.PROCESSED_DIR / s / "games.parquet")
        for gid, date in zip(g.game_id, g.date):
            b = pd.read_parquet(config.RAW_DIR / s / "box" / f"{gid}.parquet",
                                columns=["gameId", "personId", "minutes", *STATS.values()])
            b["date"] = date
            box_rows.append(b)
    boxes = pd.concat(box_rows).rename(columns={"gameId": "game_id", "personId": "player_id",
                                                **{v: k for k, v in STATS.items()}})
    boxes["min"] = boxes.minutes.map(parse_minutes)
    boxes = boxes[boxes["min"] > 0]

    rows, reports = [], {}
    for g in games.itertuples():
        if g.date not in reports:
            rep, name = report_before_tip(g.date, None, directory)
            reports[g.date] = (rep, tip_times(rep) if rep is not None else {})
        rep, tips = reports[g.date]
        matchup = f"{abbr.get(g.away_id, '')}@{abbr.get(g.home_id, '')}"
        if matchup in tips and tips[matchup] < "18:30":  # early tip: use an earlier report
            rep, _ = report_before_tip(g.date, tips[matchup], directory)
        spec = spec_for_matchup(bundle, int(g.home_id), int(g.away_id), before=g.date)
        spec.update(game_id=g.game_id, date=g.date, b2b=None)
        out, unc = [], {}
        if rep is not None:
            r = rep[rep.team_id.isin([g.home_id, g.away_id]) & rep.player_id.notna()]
            out = [int(p) for p in r[r.play_prob == 0].player_id]
            unc = {int(p): q for p, q in zip(r.player_id, r.play_prob) if 0 < q < 1}
        sim, _ = simulate_with_availability(bundle, spec, out=out, uncertain=unc, n_sims=a.sims,
                                            seed=int(g.game_id) % 2**31, n_jobs=a.jobs)
        actual = boxes[boxes.game_id == g.game_id].set_index("player_id")
        hist = boxes[boxes.date < g.date]
        for pid, s in sim.groupby("player_id"):
            if pid not in actual.index:
                continue  # didn't play: props would be void
            past = hist[hist.player_id == pid].tail(10)
            for stat in STATS:
                x = s[stat].to_numpy()
                y = float(actual.at[pid, stat])
                base = past[stat].mean() if len(past) else np.nan
                line = np.floor(base) + 0.5 if len(past) else np.nan
                rows.append(dict(date=g.date, game=matchup, player_id=pid, name=directory.name.get(pid, pid),
                                 stat=stat, actual=y, pred_mean=x.mean(), pred_p10=np.percentile(x, 10),
                                 pred_p50=np.median(x), pred_p90=np.percentile(x, 90), last10=base,
                                 n_past=len(past), line=line, p_over=(x > line).mean() if len(past) else np.nan,
                                 pit=(x < y).mean() + np.random.default_rng(0).random() * (x == y).mean()))
        print(f"  {g.date} {matchup:8s} out={len(out)} questionable={len(unc)}  ({time.time() - t0:.0f}s)")

    r = pd.DataFrame(rows)
    out_dir = config.DATA_DIR / "backtests" / f"week_{a.start}{a.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    r.to_csv(out_dir / "all_player_stats.csv", index=False)

    # ---- random picks: one random stat for each of N random player-games
    rng = np.random.default_rng(a.seed)
    pg = r[["date", "game", "player_id"]].drop_duplicates()
    pg = pg.iloc[rng.choice(len(pg), size=min(a.picks, len(pg)), replace=False)]
    pg["stat"] = rng.choice(list(STATS), size=len(pg))
    picks = pg.merge(r, on=["date", "game", "player_id", "stat"])
    picks.to_csv(out_dir / "random_picks.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["date", "game", "name", "stat", "pred_p10", "pred_p50", "pred_mean", "pred_p90", "actual", "last10"]
    print(f"\n=== {len(picks)} random picks (first 25; all in {out_dir / 'random_picks.csv'}) ===")
    print(picks[cols].head(25).round(1).to_string(index=False))

    def score(d, label):
        h = d.dropna(subset=["last10"])
        inside = ((d.actual >= d.pred_p10) & (d.actual <= d.pred_p90)).mean()
        print(f"\n{label}: n={len(d)}")
        print(f"  error (MAE)            model {np.abs(h.pred_mean - h.actual).mean():.2f}   "
              f"last-10 avg {np.abs(h.last10 - h.actual).mean():.2f}")
        print(f"  actual inside 10-90%   {inside:.0%}   (80% if calibrated)")
        print(f"  actual inside 25-75%   {((d.pit > .25) & (d.pit < .75)).mean():.0%}   (50% if calibrated)")
        q = h[(h.p_over - 0.5).abs() >= 0.1]
        if len(q):
            right = ((q.p_over > 0.5) == (q.actual > q.line)).mean()
            print(f"  over/under vs last-10 line, when model >=60% confident: {right:.0%} correct (n={len(q)})")

    score(picks, "Random picks")
    for stat, d in r.groupby("stat"):
        score(d, f"All players - {stat}")
    print(f"\ndone in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()

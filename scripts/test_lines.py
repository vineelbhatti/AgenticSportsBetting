"""Score the model against real sportsbook prop lines (hand-collected test set).

For each line in the CSV, simulate its game pre-game (models fit as of the bundle date, injury
report from before tip), compute P(over line), let the model pick a side, and check it
against the actual box score. Players who didn't play are void (as at a book).

    python scripts/test_lines.py --lines testsets/prop_lines_2026-11-16.csv \
        --bundle data/models/bundle_2026-11-09_week_min2.pkl data/models/bundle_2026-11-16_week_min2.pkl

With several bundles, each game uses the latest bundle fit on or before its date.

CSV columns: date, player, stat (pts/reb/ast/fg3m or combos like reb+ast), line,
odds (American like -110/+120, or prediction-market cents like 45¢; optional, priced for
article_pick), book, article_pick (over/under; optional), source, quality.
"""
import argparse
import time
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.backtest import PregameSimulator
from nbasim.pipeline import ModelBundle
from nbasim.report import player_directory
from nbasim.sim.games import parse_minutes

BOX = {"pts": "points", "reb": "reboundsTotal", "ast": "assists", "fg3m": "threePointersMade"}
ALIASES = {"alexandre sarr": "alex sarr", "terrence shannon": "terrence shannon jr", "norm powell": "norman powell"}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = s.replace(".", "").replace("'", "").replace("-", " ").strip()
    return ALIASES.get(s, s)


def implied_prob(odds) -> float:
    """Win probability implied by the price (vig included)."""
    if not isinstance(odds, str) or not odds.strip():
        return np.nan
    o = odds.strip()
    if o.endswith("¢"):
        return float(o[:-1]) / 100
    v = float(o)
    return -v / (-v + 100) if v < 0 else 100 / (v + 100)


def profit(odds: str, won: bool) -> float:
    """Profit on a 1-unit stake."""
    p = implied_prob(odds)
    return (1 - p) / p if won else -1.0


def season_points(games: pd.DataFrame) -> pd.Series:
    """player_id -> points per game over the given games."""
    b = pd.concat([pd.read_parquet(config.RAW_DIR / g.season / "box" / f"{g.game_id}.parquet",
                                   columns=["personId", "points", "minutes"]) for g in games.itertuples()])
    b = b[b.minutes.map(lambda m: parse_minutes(m) if isinstance(m, str) else 0.0) > 0]
    return b.groupby("personId").points.mean()


def stat_value(frame: pd.DataFrame, stat: str):
    return sum(frame[s] for s in stat.split("+"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", required=True)
    ap.add_argument("--bundle", nargs="+", required=True, help="one or more bundles (latest as_of <= game date is used)")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seasons", nargs="+", default=["2025-26", "2026-27"])
    ap.add_argument("--tag", default="", help="suffix for the output folder")
    a = ap.parse_args()
    t0 = time.time()

    lines = pd.read_csv(a.lines, dtype={"odds": str})
    lines["key"] = lines.player.map(norm)
    bundles = sorted((ModelBundle.load(b) for b in a.bundle), key=lambda b: b.as_of)
    first = bundles[0].as_of
    if (lines.date < first).any():
        print(f"dropping {(lines.date < first).sum()} lines before the earliest bundle date {first} (no look-ahead)")
        lines = lines[lines.date >= first]
    bundle_for = lambda date: [b for b in bundles if b.as_of <= date][-1]
    lines["model_as_of"] = lines.date.map(lambda d: bundle_for(d).as_of)

    all_games = pd.concat([pd.read_parquet(config.PROCESSED_DIR / s / "games.parquet") for s in a.seasons])
    games = all_games[all_games.date.isin(lines.date.unique())]
    season_of = games.set_index("game_id").season

    # Actual box scores for every game on the test dates.
    boxes = []
    for gid, date in zip(games.game_id, games.date):
        b = pd.read_parquet(config.RAW_DIR / season_of[gid] / "box" / f"{gid}.parquet",
                            columns=["personId", "firstName", "familyName", "minutes", *BOX.values()])
        b["game_id"], b["date"] = gid, date
        boxes.append(b)
    boxes = pd.concat(boxes).rename(columns={"personId": "player_id", **{v: k for k, v in BOX.items()}})
    boxes["key"] = (boxes.firstName + " " + boxes.familyName).map(norm)
    boxes["min"] = boxes.minutes.map(lambda m: parse_minutes(m) if isinstance(m, str) else 0.0)

    lines = lines.merge(boxes[["date", "key", "player_id", "game_id", "min", *BOX]], on=["date", "key"], how="left")
    missing = lines[lines.player_id.isna()]
    if len(missing):
        print("NOT FOUND in that date's box scores (dropped):", missing[["date", "player"]].values.tolist())
    lines = lines[lines.player_id.notna()].copy()
    lines["void"] = lines["min"] <= 0
    print(f"{len(lines)} lines, {lines.game_id.nunique()} games, {lines.void.sum()} void (did not play)")

    directory = player_directory(a.seasons)
    sims = {b.as_of: PregameSimulator(b, directory, n_sims=a.sims, n_jobs=a.jobs) for b in bundles}
    p_over, pred_mean, pred_min = {}, {}, {}
    for g in games[games.game_id.isin(lines[~lines.void].game_id)].sort_values(["date", "game_id"]).itertuples():
        sim, n_out, n_unc = sims[bundle_for(g.date).as_of].simulate(g)
        for i, r in lines[(lines.game_id == g.game_id) & ~lines.void].iterrows():
            s = sim[sim.player_id == r.player_id]
            # He did play (else void), so condition on sims where he played.
            s = s[s["min"] > 0]
            x = stat_value(s, r.stat).to_numpy()
            pred_min[i] = s["min"].mean() if len(s) else np.nan
            p_over[i] = (x > r.line).mean() if len(x) else np.nan
            pred_mean[i] = x.mean() if len(x) else np.nan
        print(f"  {g.date} {sims[first].matchup(g):8s} out={n_out} questionable={n_unc}  ({time.time() - t0:.0f}s)")

    d = lines[~lines.void].copy()
    d["p_over"], d["pred_mean"], d["pred_min"] = pd.Series(p_over), pd.Series(pred_mean), pd.Series(pred_min)
    # Player type from points per game this season before the model date.
    d["ppg"] = np.nan
    for as_of, idx in d.groupby("model_as_of").groups.items():
        this_season = all_games[(all_games.season == a.seasons[-1]) & (all_games.date < as_of)]
        d.loc[idx, "ppg"] = d.loc[idx, "player_id"].map(season_points(this_season))
    d["tier"] = pd.cut(d.ppg.fillna(0), [-1, 12, 20, 99], labels=["role <12ppg", "mid 12-20", "star 20+"])
    d["actual"] = [stat_value(r, r.stat) for _, r in d.iterrows()]
    d["went_over"] = d.actual > d.line
    d["model_side"] = np.where(d.p_over > 0.5, "over", "under")
    d["model_conf"] = np.maximum(d.p_over, 1 - d.p_over)
    d["model_right"] = (d.p_over > 0.5) == d.went_over
    d["article_right"] = np.where(d.article_pick.isin(["over", "under"]),
                                  (d.article_pick == "over") == d.went_over, np.nan)
    # Book's P(over) from the one listed price (vig included, so ~2-4 pts too confident).
    ip = d.odds.map(implied_prob)
    d["book_p_over"] = np.where(d.article_pick == "over", ip, 1 - ip)

    out = config.DATA_DIR / "backtests" / (Path(a.lines).stem + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["key"]).to_csv(out / "scored_lines.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["date", "player", "stat", "line", "pred_mean", "p_over", "actual", "pred_min", "min", "model_right"]
    print("\n" + d[cols].round(2).to_string(index=False))

    def ci(k, n):
        return 1.96 * np.sqrt(max(k / n * (1 - k / n), 1e-9) / n) if n else np.nan

    print(f"\n=== {len(d)} graded lines from {d.game_id.nunique()} games ===")
    for lo in (0.5, 0.55, 0.6):
        q = d[d.model_conf >= lo] if lo > 0.5 else d
        k, n = int(q.model_right.sum()), len(q)
        print(f"  model correct, confidence >= {lo:.0%}: {k}/{n} = {k / max(n, 1):.0%}  (±{ci(k, n):.0%})")
    art = d.dropna(subset=["article_right"])
    print(f"  article picks correct:              {int(art.article_right.sum())}/{len(art)} = "
          f"{art.article_right.mean():.0%}")
    print("  break-even at -110: 52.4%")
    print(f"  Brier (lower is better): model {((d.p_over - d.went_over) ** 2).mean():.3f}   coin flip 0.250")
    priced = d.dropna(subset=["book_p_over"])
    if len(priced):
        print(f"  on {len(priced)} priced lines: Brier model {((priced.p_over - priced.went_over) ** 2).mean():.3f}"
              f"   book {((priced.book_p_over - priced.went_over) ** 2).mean():.3f}")
        # Bet the listed side at the listed price only when the model's probability beats the price.
        model_p_side = np.where(priced.article_pick == "over", priced.p_over, 1 - priced.p_over)
        bets = priced[model_p_side > priced.odds.map(implied_prob)]
        if len(bets):
            pnl = [profit(o, r) for o, r in zip(bets.odds, bets.article_right.astype(bool))]
            print(f"  +EV bets (model prob > price): {len(bets)} bets, {int(bets.article_right.sum())} won, "
                  f"ROI {np.mean(pnl):+.0%}")
    print("\n  calibration (model P(side) bucket -> hit rate):")
    for lo, hi in ((0.5, 0.55), (0.55, 0.6), (0.6, 0.7), (0.7, 1.01)):
        q = d[(d.model_conf >= lo) & (d.model_conf < hi)]
        if len(q):
            print(f"    {lo:.0%}-{min(hi, 1):.0%}: n={len(q):3d}  predicted {q.model_conf.mean():.0%}  "
                  f"actual {q.model_right.mean():.0%}")
    print("\n  by stat / player type:")
    for col in ("stat", "tier"):
        for k, q in d.groupby(col, observed=True):
            print(f"    {str(k):12s} n={len(q):3d}  model {q.model_right.mean():4.0%}   "
                  f"article {q.article_right.mean():4.0%}   actual-pred {(q.actual - q.pred_mean).mean():+5.1f}   "
                  f"minutes actual-pred {(q['min'] - q.pred_min).mean():+5.1f} (MAE {(q['min'] - q.pred_min).abs().mean():.1f})")
    print("\n  player type x confidence (model correct):")
    for k, q in d.groupby("tier", observed=True):
        cells = []
        for lo in (0.5, 0.55, 0.6):
            c = q[q.model_conf >= lo]
            cells.append(f">={lo:.0%}: {int(c.model_right.sum())}/{len(c)} = {c.model_right.mean() if len(c) else np.nan:.0%}")
        print(f"    {str(k):12s} " + "   ".join(cells) + f"   Brier {((q.p_over - q.went_over) ** 2).mean():.3f}")
    print(f"\ndone in {time.time() - t0:.0f}s -> {out / 'scored_lines.csv'}")


if __name__ == "__main__":
    main()

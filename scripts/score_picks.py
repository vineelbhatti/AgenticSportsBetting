"""Score the Best bets the app showed against final results.

For each game, takes the last picks-log snapshot logged BEFORE tip-off, rebuilds the Best bets list
from it (same rule as the page: +EV, best line per outcome), and grades each pick with the final
box score. Profit is per $1 staked at the logged cost.

    python scripts/score_picks.py 2026-11-28 2026-11-29 [--top 20]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import boxscoretraditionalv3
from nba_api.stats.library.http import NBAStatsHTTP

from nbasim import config
from nbasim.viewer.daily import best, norm_name


def results(date: str) -> tuple[dict, dict]:
    """{game: (tip_utc, home_pts, away_pts)} and {(game, name_key): stats} for final games."""
    d = NBAStatsHTTP().send_api_request(endpoint="scoreboardv3", parameters={"GameDate": date, "LeagueID": "00"},
                                        timeout=config.REQUEST_TIMEOUT).get_dict()
    games, players = {}, {}
    for g in d["scoreboard"]["games"]:
        if int(g["gameStatus"]) != 3:
            continue
        key = f"{g['awayTeam']['teamTricode']}@{g['homeTeam']['teamTricode']}"
        games[key] = (pd.Timestamp(g["gameTimeUTC"]), g["homeTeam"]["score"], g["awayTeam"]["score"])
        bs = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=g["gameId"], timeout=config.REQUEST_TIMEOUT).get_dict()
        for side in ("homeTeam", "awayTeam"):
            for p in bs["boxScoreTraditional"][side]["players"]:
                s = p["statistics"]
                if not s.get("minutes"):
                    continue  # DNP: prop is void
                pts, reb, ast = s["points"], s["reboundsTotal"], s["assists"]
                players[(key, norm_name(f"{p['firstName']} {p['familyName']}"))] = dict(
                    pts=pts, reb=reb, ast=ast, fg3m=s["threePointersMade"], pra=pts + reb + ast)
        time.sleep(0.6)
    return games, players


def grade(row, games: dict, players: dict) -> float | None:
    """1 win, 0 loss, 0.5 push, None void/unknown."""
    tip, hp, ap = games[row.game]
    if row.market in ("moneyline", "spread"):
        x = (hp - ap) if row.team == row.home else (ap - hp)
        line = 0.0 if row.market == "moneyline" else row.line
    elif row.market == "total":
        x, line = hp + ap, row.line
    else:
        st = players.get((row.game, norm_name(str(row.player))))
        if st is None:
            return None
        x, line = st[row.market], row.line
    if x == line:
        return 0.5
    return float((x > line) if row.side == "yes" else (x < line))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dates", nargs="+")
    ap.add_argument("--top", type=int, default=20, help="also report the top-N most confident")
    a = ap.parse_args()
    all_rows = []
    for date in a.dates:
        log = pd.read_csv(config.DATA_DIR / "picks" / f"{date}.csv", low_memory=False)
        log["t"] = pd.to_datetime(log.logged_at, utc=True)
        games, players = results(date)
        snaps = []
        for game, (tip, *_ ) in games.items():
            g = log[(log.game == game) & (log.t < tip)]
            if len(g):
                snaps.append(g[g.t == g.t.max()])
        if not snaps:
            print(f"{date}: no pregame snapshots")
            continue
        picks = best(pd.concat(snaps, ignore_index=True), top=10_000, sort="confidence").reset_index(drop=True)
        picks["result"] = [grade(r, games, players) for r in picks.itertuples()]
        picks["date"] = date
        all_rows.append(picks)
    df = pd.concat(all_rows, ignore_index=True)
    df = df[df.result.notna()].copy()
    df["profit"] = np.where(df.result == 1, 1 / df.cost - 1, np.where(df.result == 0.5, 0.0, -1.0))
    df["rank"] = df.groupby("date").cumcount() + 1

    def summary(x: pd.DataFrame, name: str):
        dec = x[x.result != 0.5]
        print(f"{name:<28} n={len(x):>4}  won {dec.result.mean():6.1%}  expected {x.p_used.mean():6.1%}"
              f"  ROI {x.profit.sum() / len(x):+7.1%}  profit ${x.profit.sum():+.2f} per $1/bet")

    print()
    for date, x in df.groupby("date"):
        summary(x, f"{date} all shown")
        summary(x[x["rank"] <= a.top], f"{date} top {a.top}")
    summary(df, "both days, all")
    summary(df[df["rank"] <= a.top], f"both days, top {a.top}/day")
    print("\nBy market:")
    for m, x in df.groupby("market"):
        summary(x, f"  {m}")
    print("\nBy win chance (calibration):")
    for lo, hi in ((0, .5), (.5, .55), (.55, .6), (.6, .65), (.65, .7), (.7, 1.01)):
        x = df[(df.p_used >= lo) & (df.p_used < hi)]
        if len(x):
            summary(x, f"  {lo:.0%}-{min(hi, 1):.0%}")
    print("\nBy source:")
    for s, x in df.groupby("source"):
        summary(x, f"  {s}")
    out = config.DATA_DIR / "picks" / f"scored_{'_'.join(a.dates)}.csv"
    df.to_csv(out, index=False)
    print(f"\nTop {a.top} per day:")
    for r in df[df["rank"] <= a.top].itertuples():
        mark = {1: "W", 0: "L", 0.5: "P"}[r.result]
        print(f"  {r.date} {mark}  {r.p_used:4.0%}  {r.bet:<45} {r.book:<10} {r.price:+5.0f}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()

"""Learn P(player plays | injury-report status) from archived official reports.

For every game date in the downloaded seasons, take the latest report at or before
--report-time ET (default 17:45, roughly when bets get placed), match each listed player to
that day's box score, and count who actually played (minutes > 0).

    python scripts/learn_injury_probs.py
    python scripts/learn_injury_probs.py --seasons 2021-22 2022-23

Writes data/models/injury_play_probs.json (used automatically by the injury reader) and
data/backtests/injury_outcomes.parquet (one row per listed player per date).
"""
import argparse
import datetime as dt
import json
import time

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.data.injuries import ET, PLAY_PROB, download, find_latest, match_players, parse
from nbasim.report import player_directory
from nbasim.sim.games import parse_minutes


def reason_group(reason: str) -> str:
    r = str(reason).lower()
    if "gleague" in r or "g league" in r or "two-way" in r:
        return "g-league"
    if "rest" in r:
        return "rest"
    if "personal" in r:
        return "personal"
    if "suspension" in r:
        return "suspension"
    return "injury/illness"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", default=["2021-22", "2022-23", "2026-27"])
    ap.add_argument("--report-time", default="17:45")
    a = ap.parse_args()

    directory = player_directory(a.seasons)
    rows, t0 = [], time.time()
    for season in a.seasons:
        games = pd.read_parquet(config.RAW_DIR / season / "games_regular_season.parquet")
        # Who played on each date: (date, player_id) -> minutes, and which teams played.
        played, teams_on = {}, {}
        for gid, date in games.drop_duplicates("GAME_ID")[["GAME_ID", "GAME_DATE"]].itertuples(index=False):
            p = config.RAW_DIR / season / "box" / f"{gid}.parquet"
            if not p.exists():
                continue
            b = pd.read_parquet(p, columns=["personId", "teamId", "minutes"])
            for pid, tid, m in b.itertuples(index=False):
                played[(date, int(pid))] = parse_minutes(m)
                teams_on.setdefault(date, set()).add(int(tid))
        dates = sorted(teams_on)
        for i, date in enumerate(dates):
            when = dt.datetime.fromisoformat(f"{date}T{a.report_time}").replace(tzinfo=ET)
            found = find_latest(when, lookback_hours=4)
            if not found:
                continue
            try:
                rep = match_players(parse(download(found[0])), directory)
            except Exception as e:  # malformed PDF etc.
                print(f"  {date}: {e!r}")
                continue
            rep = rep[(rep.date == pd.Timestamp(date).strftime("%m/%d/%Y")) & rep.player_id.notna()
                      & rep.team_id.isin(teams_on[date])]
            for r in rep.itertuples():
                rows.append(dict(season=season, date=date, player_id=int(r.player_id), team_id=int(r.team_id),
                                 status=r.status, reason=reason_group(r.reason),
                                 minutes=played.get((date, int(r.player_id)), 0.0)))
            print(f"  {season} {i + 1}/{len(dates)} dates, {len(rows)} rows, {time.time() - t0:.0f}s", end="\r",
                  flush=True)
        print()

    df = pd.DataFrame(rows)
    df["played"] = df.minutes > 0
    out = config.DATA_DIR / "backtests" / "injury_outcomes.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    def summ(d):
        n, k = len(d), d.played.sum()
        p = k / n
        return pd.Series({"n": n, "played %": 100 * p, "+/- (2se)": 100 * 2 * np.sqrt(p * (1 - p) / n),
                          "avg min when played": d.minutes[d.played].mean()})

    pd.set_option("display.width", 160)
    print(df.groupby("status").apply(summ, include_groups=False).round(1).to_string())
    print("\nBy reason (Questionable only):")
    print(df[df.status == "Questionable"].groupby("reason").apply(summ, include_groups=False).round(1).to_string())

    # G-League two-way listings are excluded; "Available" stays 1.0 because non-injury DNPs
    # (coach's decisions) are already handled by the coach model.
    d = df[df.reason != "g-league"]
    learned = {s: float(d[d.status == s].played.mean()) for s in ("Probable", "Questionable", "Doubtful")
               if (d.status == s).sum() >= 30}
    learned.update({"Available": 1.0, "Out": 0.0})
    path = config.DATA_DIR / "models" / "injury_play_probs.json"
    path.write_text(json.dumps({"learned_from": len(df), "report_time": a.report_time, "play_prob": learned}, indent=2))
    print(f"\nsaved {path}: {learned}")


if __name__ == "__main__":
    main()

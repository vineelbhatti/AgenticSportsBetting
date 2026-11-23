"""Simulate every game on a date.

    python scripts/run_slate.py --bundle data/models/bundle_2026-11-23.pkl            # today
    python scripts/run_slate.py --bundle ... --date 2026-11-24 --out "Some Player"
    python scripts/run_slate.py --fit                                                  # fit models as of the date first

For each game: rosters from recent games (trades handled), starters = most frequent recent
starters, back-to-backs detected from yesterday's schedule, players passed with --out removed
(their minutes are redistributed). Writes data/slates/<date>/:
    <AWAY>_at_<HOME>.parquet   one row per sim per player (+ team scores)
    players.csv                per-player means and 10th/50th/90th percentiles
    games.csv                  win %, margin, total per game
"""
import argparse
import datetime as dt
import time

import pandas as pd
from nba_api.stats.endpoints import scoreboardv2

from nbasim import config
from nbasim.pipeline import ModelBundle, fit_bundle, pregame_inputs, simulate_game, spec_for_matchup
from nbasim.report import player_directory, player_summary, team_summary


def schedule(date: str) -> pd.DataFrame:
    gh = scoreboardv2.ScoreboardV2(game_date=date, timeout=60).get_data_frames()[0]
    return gh.drop_duplicates("GAME_ID")[["GAME_ID", "HOME_TEAM_ID", "VISITOR_TEAM_ID", "GAME_STATUS_TEXT"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.date.today().isoformat())
    ap.add_argument("--bundle", help="saved model bundle (default: fit with --fit)")
    ap.add_argument("--fit", action="store_true", help="fit models as of --date first (slow)")
    ap.add_argument("--sims", type=int, default=5000)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", action="append", default=[], help="player ruled out (repeatable)")
    a = ap.parse_args()

    if a.fit:
        bundle = fit_bundle(a.date, half_life_days=120, score_effect=-0.05)
        print("saved", bundle.save())
    else:
        bundle = ModelBundle.load(a.bundle)
    if bundle.as_of > a.date:
        raise SystemExit(f"bundle is fit as of {bundle.as_of}, after {a.date}: that would leak results")
    stale = (pd.Timestamp(a.date) - pd.Timestamp(bundle.as_of)).days
    if stale > 7:
        print(f"WARNING: models are {stale} days old (as of {bundle.as_of}); consider --fit")

    names = player_directory(bundle.meta["seasons"])
    abbr = names.drop_duplicates("team_id").set_index("team_id").team
    out_ids = []
    for n in a.out:
        hit = names.index[names.name == n]
        if not len(hit):
            raise SystemExit(f"unknown player: {n}")
        out_ids.append(int(hit[0]))

    games = schedule(a.date)
    yesterday = (pd.Timestamp(a.date) - pd.Timedelta(days=1)).date().isoformat()
    played_yesterday = set(schedule(yesterday)[["HOME_TEAM_ID", "VISITOR_TEAM_ID"]].to_numpy().ravel())
    print(f"{a.date}: {len(games)} games, models as of {bundle.as_of}")

    folder = config.DATA_DIR / "slates" / a.date
    folder.mkdir(parents=True, exist_ok=True)
    players, game_rows, t0 = [], [], time.time()
    for g in games.itertuples():
        home, away = int(g.HOME_TEAM_ID), int(g.VISITOR_TEAM_ID)
        b2b = (home in played_yesterday, away in played_yesterday)
        spec = spec_for_matchup(bundle, home, away, before=a.date, b2b=b2b)
        inp = pregame_inputs(bundle, spec, out=out_ids)
        box, teams = simulate_game(bundle, inp, n_sims=a.sims, n_jobs=a.jobs)
        label = f"{abbr.get(away, away)}_at_{abbr.get(home, home)}"
        box.merge(teams, on="sim").to_parquet(folder / f"{label}.parquet", index=False)
        ps = player_summary(box, names)
        ps.insert(0, "game", label)
        ps["team"] = ps.team.map({"home": abbr.get(home, home), "away": abbr.get(away, away)})
        players.append(ps)
        ts = team_summary(teams)
        game_rows.append({"game": label, "tip": g.GAME_STATUS_TEXT, "home b2b": b2b[0], "away b2b": b2b[1],
                          **ts.to_dict()})
        print(f"  {label:12s} home win {ts['home win %']:5.1f}%  margin {ts['mean margin (home)']:+5.1f}  "
              f"total {ts['mean total']:6.1f}   ({time.time() - t0:.0f}s)")

    pd.concat(players).to_csv(folder / "players.csv")
    pd.DataFrame(game_rows).to_csv(folder / "games.csv", index=False)
    print(f"saved to {folder}")


if __name__ == "__main__":
    main()

"""Parse every cached game and write combined tables per season.

    python scripts/build_dataset.py                  # all seasons
    python scripts/build_dataset.py --season 2021-22

Writes data/processed/<season>/{events,possessions,games}.parquet
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from tqdm import tqdm

from nbasim import config
from nbasim.data.actions import build_tables
from nbasim.data.fetch import fetch_schedule
from nbasim.data.parse import load_raw, parse_game


def _one(args):
    season, gid = args
    try:
        g = parse_game(*load_raw(season, gid))
        return g.events, g.possessions, len(g.warnings), None
    except Exception as e:
        return None, None, 0, f"{gid}: {e!r}"


def build(season: str):
    raw = config.RAW_DIR / season
    gids = sorted(p.stem for p in (raw / "box").glob("*.parquet")
                  if (raw / "pbp" / p.name).exists() and (raw / "rotation" / p.name).exists())
    evs, poss, errs, n_warn = [], [], [], 0
    with ProcessPoolExecutor() as ex:
        for e, p, w, err in tqdm(ex.map(_one, [(season, g) for g in gids], chunksize=8),
                                 total=len(gids), desc=season):
            if err:
                errs.append(err)
                continue
            evs.append(e)
            poss.append(p)
            n_warn += w

    out = config.PROCESSED_DIR / season
    out.mkdir(parents=True, exist_ok=True)
    events = pd.concat(evs, ignore_index=True)
    for col in ("home_on", "away_on"):
        events[col] = events[col].map(list)
    possessions = pd.concat(poss, ignore_index=True)
    for col in ("off_on", "def_on"):
        possessions[col] = possessions[col].map(list)
    events.to_parquet(out / "events.parquet", index=False)
    possessions.to_parquet(out / "possessions.parquet", index=False)
    actions, rebounds, fouls = build_tables(events)
    actions.to_parquet(out / "actions.parquet", index=False)
    rebounds.to_parquet(out / "rebounds.parquet", index=False)
    fouls.to_parquet(out / "fouls.parquet", index=False)

    # Game metadata: date from the schedule, home/away from the play-by-play (the schedule's
    # "vs."/"@" labels are ambiguous for neutral-site games).
    sched = fetch_schedule(season).drop_duplicates("GAME_ID").set_index("GAME_ID").GAME_DATE
    games = events.groupby("game_id")[["home_id", "away_id"]].first().reset_index()
    games["date"] = games.game_id.map(sched)
    games["season"] = season
    games.to_parquet(out / "games.parquet", index=False)

    print(f"{season}: {len(gids) - len(errs)} games, {len(possessions)} possessions, "
          f"{n_warn} warnings, {len(errs)} errors")
    for e in errs[:10]:
        print("  ", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append")
    a = ap.parse_args()
    for s in a.season or config.SEASONS:
        if (config.RAW_DIR / s / "box").exists():
            build(s)


if __name__ == "__main__":
    main()

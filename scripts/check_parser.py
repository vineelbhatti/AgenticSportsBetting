"""Parse cached games and report any that disagree with the official box score.

    python scripts/check_parser.py --season 2021-22 --n 200
"""
import argparse

from nbasim import config
from nbasim.data.parse import box_from_events, load_raw, parse_game

STATS = [("pts", "points"), ("reb", "reboundsTotal"), ("ast", "assists"), ("fg3m", "threePointersMade"),
         ("stl", "steals"), ("blk", "blocks"), ("tov", "turnovers"), ("fga", "fieldGoalsAttempted")]


def check(season, gid):
    pbp, rot, box = load_raw(season, gid)
    g = parse_game(pbp, rot, box)
    m = box_from_events(g.events)
    o = box.set_index("personId")
    diffs = {s: int((o[c] != m[s].reindex(o.index, fill_value=0)).sum()) if s in m else int((o[c] != 0).sum())
             for s, c in STATS}
    diffs = {k: v for k, v in diffs.items() if v}
    sizes = set(g.events.home_on.map(len)) | set(g.events.away_on.map(len))
    return diffs, sizes, g.warnings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2021-22")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    ids = sorted(p.stem for p in (config.RAW_DIR / a.season / "box").glob("*.parquet"))[: a.n]
    bad = 0
    for gid in ids:
        try:
            diffs, sizes, warns = check(a.season, gid)
        except FileNotFoundError:
            continue
        except Exception as e:
            bad += 1
            print(gid, "CRASH", repr(e))
            continue
        if diffs or sizes != {5} or warns:
            bad += 1
            print(gid, diffs, sorted(sizes), warns[:3])
    print(f"{len(ids)} games checked, {bad} with issues")


if __name__ == "__main__":
    main()

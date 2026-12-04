"""Nightly catch-up: download new games, rebuild this season's tables, refit the model as of today.

    python scripts/update_model.py              # as of today (ET), current + last season
    python scripts/update_model.py --as-of 2026-12-01

Saves data/models/bundle_<as_of>.pkl and points data/models/latest.txt at it; the viewer uses
latest.txt when started without --bundle. Same fit settings as the bundles used so far.
"""
import argparse
import datetime as dt
import logging
import subprocess
import sys
import time
from pathlib import Path

from nbasim import config
from nbasim.data.fetch import fetch_season
from nbasim.data.injuries import ET
from nbasim.pipeline import fit_bundle

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=dt.datetime.now(ET).date().isoformat())
    ap.add_argument("--seasons", nargs="+", default=config.SEASONS[-2:])
    ap.add_argument("--half-life", type=float, default=120.0)
    ap.add_argument("--skip-fetch", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    season = config.SEASONS[-1]
    if not a.skip_fetch:
        print(f"fetching new {season} games ...", flush=True)
        fetch_season(season)
        print(f"rebuilding {season} tables ...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_dataset.py"), "--season", season], check=True)
    print(f"fitting model as of {a.as_of} on {', '.join(a.seasons)} ...", flush=True)
    bundle = fit_bundle(a.as_of, seasons=a.seasons, half_life_days=a.half_life, score_effect=-0.05)
    path = bundle.save(config.DATA_DIR / "models" / f"bundle_{a.as_of}.pkl")
    (config.DATA_DIR / "models" / "latest.txt").write_text(path.name + "\n")
    print(f"saved {path} ({time.time() - t0:.0f}s). Restart the viewer to use it.")


if __name__ == "__main__":
    main()

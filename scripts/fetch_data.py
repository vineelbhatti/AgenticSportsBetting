"""Download raw NBA data.

Examples:
    python scripts/fetch_data.py                      # all configured seasons
    python scripts/fetch_data.py --season 2025-26     # one season
    python scripts/fetch_data.py --season 2025-26 --limit 5
"""
import argparse
import logging

from nbasim import config
from nbasim.data.fetch import fetch_season


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append", help="e.g. 2025-26 (repeatable)")
    ap.add_argument("--limit", type=int, help="only fetch the first N games (for testing)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for season in args.season or config.SEASONS:
        fetch_season(season, limit=args.limit)


if __name__ == "__main__":
    main()

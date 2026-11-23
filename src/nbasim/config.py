"""Project-wide paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # untouched API responses, one file per game per endpoint
PROCESSED_DIR = DATA_DIR / "processed"

# Last five completed seasons plus the current one.
SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]

# Seconds between stats.nba.com requests. Going faster risks getting blocked.
REQUEST_DELAY = 0.7
REQUEST_TIMEOUT = 60
MAX_RETRIES = 4

# The downloader stops cleanly below this much free disk space.
MIN_FREE_DISK_MB = 800

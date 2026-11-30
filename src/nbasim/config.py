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


def _load_env(path: Path = ROOT / ".env") -> None:
    """Read KEY=value lines from .env (gitignored) into the environment, without overriding."""
    import os
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

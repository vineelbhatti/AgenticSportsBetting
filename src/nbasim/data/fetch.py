"""Download raw data from stats.nba.com and cache it locally.

Every game gets three cached files (play-by-play, rotation, box score).
Files that already exist are skipped, so the fetch can be stopped and resumed.
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import (
    boxscoretraditionalv3,
    gamerotation,
    leaguegamefinder,
    playbyplayv3,
)

from nbasim import config

log = logging.getLogger(__name__)


def _call(fn, *args, **kwargs):
    """Call an nba_api endpoint with polite pacing and exponential backoff."""
    for attempt in range(config.MAX_RETRIES):
        try:
            time.sleep(config.REQUEST_DELAY)
            return fn(*args, timeout=config.REQUEST_TIMEOUT, **kwargs)
        except Exception as e:  # network errors, timeouts, bad JSON
            wait = 5 * 2**attempt
            log.warning("request failed (%s), retrying in %ss", e, wait)
            time.sleep(wait)
    raise RuntimeError(f"giving up after {config.MAX_RETRIES} attempts")


def season_dir(season: str) -> Path:
    return config.RAW_DIR / season


def fetch_schedule(season: str, season_type: str = "Regular Season", refresh: bool = False) -> pd.DataFrame:
    """One row per team per game for a season (completed games only)."""
    path = season_dir(season) / f"games_{season_type.replace(' ', '_').lower()}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    resp = _call(
        leaguegamefinder.LeagueGameFinder,
        season_nullable=season,
        league_id_nullable="00",
        season_type_nullable=season_type,
    )
    df = resp.get_data_frames()[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def _game_paths(season: str, game_id: str) -> dict[str, Path]:
    d = season_dir(season)
    return {
        "pbp": d / "pbp" / f"{game_id}.parquet",
        "rotation": d / "rotation" / f"{game_id}.parquet",
        "box": d / "box" / f"{game_id}.parquet",
    }


def fetch_game(season: str, game_id: str) -> None:
    """Fetch and cache all endpoints for one game. Skips anything already cached."""
    paths = _game_paths(season, game_id)
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)

    if not paths["pbp"].exists():
        df = _call(playbyplayv3.PlayByPlayV3, game_id=game_id).get_data_frames()[0]
        df.to_parquet(paths["pbp"], index=False)

    if not paths["rotation"].exists():
        home, away = _call(gamerotation.GameRotation, game_id=game_id).get_data_frames()[:2]
        pd.concat([home, away], ignore_index=True).to_parquet(paths["rotation"], index=False)

    if not paths["box"].exists():
        df = _call(boxscoretraditionalv3.BoxScoreTraditionalV3, game_id=game_id).get_data_frames()[0]
        df.to_parquet(paths["box"], index=False)


def fetch_season(season: str, season_type: str = "Regular Season", limit: int | None = None) -> None:
    """Fetch every game in a season. Safe to re-run; cached games are skipped."""
    from tqdm import tqdm

    # Refresh the schedule for the in-progress season so new games are picked up.
    refresh = season == config.SEASONS[-1]
    games = fetch_schedule(season, season_type, refresh=refresh)
    game_ids = sorted(games["GAME_ID"].unique())
    if limit:
        game_ids = game_ids[:limit]

    failed = []
    for gid in tqdm(game_ids, desc=season):
        free_mb = shutil.disk_usage(config.DATA_DIR.parent).free / 1e6
        if free_mb < config.MIN_FREE_DISK_MB:
            raise SystemExit(f"stopping: only {free_mb:.0f} MB free on disk (need {config.MIN_FREE_DISK_MB}). "
                             "Free space and re-run; finished games are kept.")
        try:
            fetch_game(season, gid)
        except Exception as e:
            log.error("game %s failed: %s", gid, e)
            failed.append(gid)
    if failed:
        log.error("%d games failed in %s: %s", len(failed), season, failed)

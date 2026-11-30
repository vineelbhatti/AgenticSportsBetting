"""Pre-game minutes expectations, built only from games before each game (no leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.sim.games import parse_minutes


def load_box_minutes(season: str) -> pd.DataFrame:
    """One row per player per game: minutes and whether they started."""
    games = pd.read_parquet(config.PROCESSED_DIR / season / "games.parquet")
    rows = []
    for gid in games.game_id:
        p = config.RAW_DIR / season / "box" / f"{gid}.parquet"
        if not p.exists():
            continue
        b = pd.read_parquet(p, columns=["gameId", "teamId", "personId", "position", "minutes", "comment"])
        rows.append(b)
    box = pd.concat(rows, ignore_index=True)
    box = box.rename(columns={"gameId": "game_id", "teamId": "team_id", "personId": "player_id"})
    box["min"] = box.minutes.map(parse_minutes)
    box["started"] = box.position.ne("")
    # Active for the game (known pre-game): played, or on the bench by coach's decision.
    box["available"] = (box["min"] > 0) | box.comment.str.startswith("DNP - Coach")
    box = box.merge(games[["game_id", "date"]], on="game_id")
    return box.drop(columns=["minutes", "position", "comment"]).sort_values(["date", "game_id"])


def expected_minutes(box: pd.DataFrame, half_life: float = 2.0, prior_games: float = 2.0,
                     default: float = 10.0, window: int = 10) -> pd.DataFrame:
    """Expected minutes per player before each game ("minutes if he plays").

    exp_raw:  exponentially weighted average of earlier games played (half-life in games, so
              role changes show up within ~2 games), shrunk toward his career-to-date average.
    exp_next: the same including this game: the expectation for his next game.
    exp_min:  exp_raw scaled so each team's available players sum to a full game
              (normalize_team_minutes); what the coach agent sees.

    Tested on held-out 2025-27 games (scripts/validate_pregame_minutes.py): mean abs error
    5.2 min vs 6.2 for the old 10-game average + injury redistribution, which double-counted
    absences that teammates' recent averages already reflected.
    """
    box = box.sort_values(["player_id", "date"]).reset_index(drop=True)
    played = box["min"].where(box["min"] > 0)
    g = played.groupby(box.player_id)
    # Through this game (NaN games, i.e. DNPs, carry the last value forward):
    ew_next = g.transform(lambda s: s.ewm(halflife=half_life, ignore_na=True).mean())
    n_next = g.transform(lambda s: s.notna().cumsum())
    career_next = g.transform(lambda s: s.expanding().mean())
    # Before this game = the same, shifted by one of his games.
    before = lambda s: s.groupby(box.player_id).shift()

    def blend(ew, n, career):
        base = career.fillna(default)
        n = n.fillna(0)
        return (ew.fillna(base) * n + base * prior_games) / (n + prior_games)

    box["exp_raw"] = blend(before(ew_next), before(n_next), before(career_next))
    box["exp_next"] = blend(ew_next, n_next, career_next)
    box["starter_rate"] = box.groupby("player_id").started.transform(
        lambda s: s.shift().rolling(window, min_periods=1).mean()).fillna(0)
    box["exp_min"] = box.exp_raw
    if "available" in box:
        av = box[box.available]
        box.loc[av.index, "exp_min"] = av.groupby(["game_id", "team_id"]).exp_raw.transform(
            lambda s: pd.Series(normalize_team_minutes(s.to_numpy()), index=s.index))
    return box


def normalize_team_minutes(exp: np.ndarray, total: float = 241.5, fixed=None) -> np.ndarray:
    """Scale one team's expected minutes so they sum to a full game (240 + a little overtime).

    Too many minutes (more players active than usually play): taken mostly from the bench.
    Too few (players out): added evenly, so a bench player's role grows as much as a
    starter's. Shape chosen on 2024-25 games, checked on 2025-27 (no bias by role).
    fixed: boolean mask of players whose minutes must not change (what-if overrides).
    """
    e = np.asarray(exp, dtype=float).copy()
    free = np.ones(len(e), bool) if fixed is None else ~np.asarray(fixed, bool)
    if not free.any():
        return e
    gap = total - e.sum()
    b = e[free]
    w = np.ones_like(b) if gap > 0 else np.maximum(48 - b, 1) ** 3 * np.maximum(b, 0.5) ** 0.5
    e[free] = np.clip(b + gap * w / w.sum(), 0, 48)
    return e

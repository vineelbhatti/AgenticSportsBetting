"""Simulation-based calibration of global constants.

Pace: real games have a few rare in-possession events the engine doesn't model
separately (e.g. loose-ball fouls after a miss), so simulated possessions run
slightly short. We simulate a sample of training games and rescale try durations
so simulated possessions per game match reality. Counting stats scale with
possessions, so this matters for props.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from nbasim.model.player import PlayerModel
from nbasim.model.team import TeamModel
from nbasim.sim.coach import RuleCoach
from nbasim.sim.engine import Engine
from nbasim.sim.params import GameParams


class _CountingEngine(Engine):
    n_poss = 0

    def _possession(self, off):
        if self.st.clock >= 1.0:
            _CountingEngine.n_poss += 1
        return super()._possession(off)


def calibrate_pace(pm: PlayerModel, tm: TeamModel, games: list[dict], real_poss_per_game: float,
                   sims_per_game: int = 4, iters: int = 2, seed: int = 0) -> float:
    """games: dicts with home_ids, away_ids, home, away, starters, target_min.

    Rescales tm's duration pools in place and returns the multiplier applied.
    """
    rng = np.random.default_rng(seed)
    factor = 1.0
    for _ in range(iters):
        tm_f = replace(tm, dur_new=tm.dur_new * factor, dur_second=tm.dur_second * factor)
        _CountingEngine.n_poss, n = 0, 0
        for g in games:
            gp = GameParams.build(pm, tm_f, g["home_ids"], g["away_ids"], g["home"], g["away"])
            for _ in range(sims_per_game):
                _CountingEngine(gp, RuleCoach(gp, g["starters"], g["target_min"]), rng).play()
                n += 1
        factor *= (_CountingEngine.n_poss / n) / real_poss_per_game
    tm.dur_new = tm.dur_new * factor
    tm.dur_second = tm.dur_second * factor
    tm.meta["pace_calib"] = factor
    return factor


def real_possessions_per_game(possessions: pd.DataFrame) -> float:
    return len(possessions) / possessions.game_id.nunique()

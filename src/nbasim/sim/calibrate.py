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


# ----------------------------------------------------------------------------- coach
def adjusted_coach(cm, role_shift: float, feedback: float):
    """Copy of the coach model with two calibration knobs applied:
    role_shift: bigger = high-minute players stay on / come back more
    feedback:   bigger = stronger pull toward each player's expected minutes
    """
    from nbasim.model.coach import IN_NAMES, OUT_NAMES
    out, inn = cm.out_coef.copy(), cm.in_coef.copy()
    out[OUT_NAMES.index("role")] -= role_shift
    out[OUT_NAMES.index("ahead")] += feedback
    inn[IN_NAMES.index("role")] += role_shift
    inn[IN_NAMES.index("behind")] += feedback
    return replace(cm, out_coef=out, in_coef=inn,
                   meta={**cm.meta, "calib": {"role_shift": role_shift, "feedback": feedback}})


def coach_minutes_loss(sim_mean, sim_sd, actual, exp_min):
    """Mean bias by role bucket + spread calibration (68% inside +/- 1 sd)."""
    bins = np.digitize(exp_min, [10, 20, 28, 34])
    bias = sum(((sim_mean[bins == b] - actual[bins == b]).mean()) ** 2 * (bins == b).mean()
               for b in np.unique(bins))
    coverage = (np.abs(actual - sim_mean) <= sim_sd).mean()
    return bias + 30 * (coverage - 0.683) ** 2, coverage


def calibrate_coach(run_games, cm, grid_role=(0.25, 0.5, 0.75), grid_fb=(0.0, 0.03, 0.06, 0.1),
                    verbose=True):
    """run_games(cm) -> (sim_mean, sim_sd, actual, exp_min) arrays over training games.
    Grid search; returns the best adjusted coach model."""
    best = None
    for rs in grid_role:
        for fb in grid_fb:
            c = adjusted_coach(cm, rs, fb)
            loss, cov = coach_minutes_loss(*run_games(c))
            if verbose:
                print(f"  role_shift={rs:.2f} feedback={fb:.2f} loss={loss:.3f} coverage={cov:.3f}")
            if best is None or loss < best[0]:
                best = (loss, c)
    return best[1]


# ----------------------------------------------------------------------------- score effects
def calibrate_score_effect(run_games, grid=(0.0, -0.05, -0.1, -0.15, -0.2, -0.3), verbose=True):
    """Pick the score-effect strength (log-odds on shots per 10 points of lead) so the
    simulated margin spread matches how far real margins land from the simulated mean.

    run_games(lead_coef) -> (sim_mean_margin, sim_sd_margin, actual_margin) arrays.
    """
    best = None
    for c in grid:
        mean, sd, actual = run_games(c)
        rmse = float(np.sqrt(np.mean((actual - mean) ** 2)))
        loss = (float(np.mean(sd)) - rmse) ** 2
        if verbose:
            print(f"  lead_coef={c:+.2f}  sim sd={np.mean(sd):5.2f}  actual rmse={rmse:5.2f}")
        if best is None or loss < best[0]:
            best = (loss, c)
    return best[1]

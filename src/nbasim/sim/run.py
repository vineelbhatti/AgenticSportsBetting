"""Run a game many times and collect simulated box scores."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nbasim.sim.coach import RuleCoach
from nbasim.sim.engine import STATS, Engine
from nbasim.sim.params import GameParams


def simulate(gp: GameParams, starters=None, target_min=None, n_sims: int = 1000, seed: int = 0,
             param_uncertainty: bool = True, coach_factory=None,
             endgame=None, sim_offset: int = 0, start: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (player box scores, team scores), one row per sim per player / per sim.

    Each sim k has its own random generator seeded with (seed, sim_offset + k), so any single
    simulated game can be reproduced exactly (see play_one) no matter how sims are split
    across processes.

    coach_factory(game_params, rng) -> coach. If omitted, a RuleCoach is built from
    starters ([home local idx, away local idx]) and target_min (per local player).
    """
    if coach_factory is None:
        coach_factory = lambda g, r: RuleCoach(g, starters, target_min)
    boxes, teams = [], []
    for k in range(n_sims):
        sim = sim_offset + k
        st = play_one(gp, seed, sim, coach_factory, endgame, param_uncertainty, start=start)
        b = pd.DataFrame(st.box, columns=STATS)
        b["sim"] = sim
        b["player_id"] = gp.ids
        b["team"] = gp.team
        boxes.append(b)
        teams.append(dict(sim=sim, home=int(st.score[0]), away=int(st.score[1]), periods=st.period))
    box = pd.concat(boxes, ignore_index=True)
    box["min"] = box.pop("sec") / 60
    box["reb"] = box.oreb + box.dreb
    return box, pd.DataFrame(teams)


def play_one(gp: GameParams, seed: int, sim: int, coach_factory, endgame=None, param_uncertainty=True,
             recorder=None, start: dict | None = None):
    """Play simulated game number `sim` of a run with this seed. Deterministic.
    start: live game state to continue from (see Engine._resume); None = from tip-off."""
    rng = np.random.default_rng([seed, sim])
    g = gp.draw(rng) if param_uncertainty else gp
    coach = coach_factory(g, rng)
    return Engine(g, coach, rng, endgame=endgame, recorder=recorder).play(start)


def prob(box: pd.DataFrame, *conds) -> float:
    """P(all conditions hold), e.g. prob(box, (pid, "pts", ">", 27.5), (pid2, "reb", ">", 9.5))."""
    ok = None
    for pid, stat, op, line in conds:
        s = box[box.player_id == pid].set_index("sim")[stat]
        hit = s > line if op == ">" else s < line
        ok = hit if ok is None else (ok & hit)
    return float(ok.mean())

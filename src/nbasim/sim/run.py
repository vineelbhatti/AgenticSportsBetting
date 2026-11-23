"""Run a game many times and collect simulated box scores."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nbasim.sim.coach import RuleCoach
from nbasim.sim.engine import STATS, Engine
from nbasim.sim.params import GameParams


def simulate(gp: GameParams, starters, target_min, n_sims: int = 1000, seed: int = 0,
             param_uncertainty: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (player box scores, team scores), one row per sim per player / per sim.

    starters:   [home local idx array, away local idx array]
    target_min: minutes target per local player index (pre-game expectation)
    """
    rng = np.random.default_rng(seed)
    boxes, teams = [], []
    for sim in range(n_sims):
        g = gp.draw(rng) if param_uncertainty else gp
        coach = RuleCoach(g, starters, target_min)
        st = Engine(g, coach, rng).play()
        b = pd.DataFrame(st.box, columns=STATS)
        b["sim"] = sim
        b["player_id"] = gp.ids
        b["team"] = gp.team
        boxes.append(b)
        teams.append(dict(sim=sim, home=int(st.score[0]), away=int(st.score[1]), periods=st.period))
    box = pd.concat(boxes, ignore_index=True)
    box["min"] = box.pop("sec") / 60
    return box, pd.DataFrame(teams)


def prob(box: pd.DataFrame, *conds) -> float:
    """P(all conditions hold), e.g. prob(box, (pid, "pts", ">", 27.5), (pid2, "reb", ">", 9.5))."""
    ok = None
    for pid, stat, op, line in conds:
        s = box[box.player_id == pid].set_index("sim")[stat]
        hit = s > line if op == ">" else s < line
        ok = hit if ok is None else (ok & hit)
    return float(ok.mean())

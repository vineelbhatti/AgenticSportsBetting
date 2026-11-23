"""Late-game strategy, learned from the last minutes of real 4th quarters and overtimes.

hack:      P(trailing defense fouls right away at the start of a possession), by
           deficit and time left
target:    who ends up at the line (leading teams get the ball to good FT shooters)
duration:  how long possessions take when leading / trailing late (clock management)
three:     how much more often trailing teams shoot 3s late

Cells (deficit bucket x time bucket) are shrunk toward broader averages.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize

from nbasim.data.parse import period_length, period_start

WINDOW = 180.0  # seconds left in Q4/OT where late-game behavior is modeled
CLUTCH_SECS, CLUTCH_MARGIN = 300.0, 5
# Margin from the OFFENSE's perspective (positive = offense leads).
MARGIN_EDGES = [-99, -7, -4, -1, 0, 3, 6, 10, 99]   # bins: <-7, -7..-4, -4..-1, -1..0 (tied), 1-3, 4-6, 7-10, >10
TIME_EDGES = [0, 24, 60, 120, WINDOW + 0.01]


def margin_bin(m):
    return int(np.clip(np.searchsorted(MARGIN_EDGES, m, side="left") - 1, 0, len(MARGIN_EDGES) - 2))


def time_bin(s):
    return int(np.clip(np.searchsorted(TIME_EDGES, s, side="right") - 1, 0, len(TIME_EDGES) - 2))


@dataclass
class EndgameModel:
    hack: np.ndarray        # (margin bins, time bins) P(defense fouls immediately)
    dur_mult: np.ndarray    # (margin bins, time bins) multiplier on try duration
    three_mult: np.ndarray  # (margin bins, time bins) multiplier on 3PA weight
    ft_beta: float          # who shoots the FTs: weight ~ exp(ft_beta * FT%)
    clutch_gamma: float = 1.0  # late & close: usage weights raised to this power (stars take over)
    meta: dict = field(default_factory=dict)

    @staticmethod
    def is_clutch(period, secs_left, margin):
        return period >= 4 and secs_left <= CLUTCH_SECS and abs(margin) <= CLUTCH_MARGIN

    def cell(self, margin, secs_left):
        return margin_bin(margin), time_bin(secs_left)


def _with_starts(poss: pd.DataFrame) -> pd.DataFrame:
    p = poss.sort_values(["game_id", "period", "t_start"]).copy()
    prev_end = p.groupby(["game_id", "period"]).t_end.shift()
    p["start"] = prev_end.fillna(pd.Series([period_start(x) for x in p.period], index=p.index))
    p["secs_left"] = [period_start(per) + period_length(per) - s for per, s in zip(p.period, p.start)]
    return p


def _label_hacks(p: pd.DataFrame, fouls: pd.DataFrame, actions: pd.DataFrame) -> np.ndarray:
    """Defensive non-shooting foul within 8s of the possession starting, before any shot."""
    df = fouls[(~fouls.offensive) & (fouls.subtype != "Shooting")]
    df_by_game = {g: x for g, x in df.groupby("game_id")}
    first_fga = actions[actions.kind == "fga"].groupby(["game_id", "off_team", "poss_id"]).t.min()
    out = []
    for r in p.itertuples():
        x = df_by_game.get(r.game_id)
        if x is None:
            out.append(False)
            continue
        w = x[(x.team_id == r.def_team) & (x.t >= r.start) & (x.t <= r.start + 8)]
        fga_t = first_fga.get((r.game_id, r.off_team, r.poss_id), np.inf)
        out.append(bool(len(w) and w.t.min() <= fga_t))
    return np.array(out)


def fit_endgame_model(poss, actions, fouls, ft_pct: dict, strength: float = 30.0) -> EndgameModel:
    allp = _with_starts(poss)
    late = allp[(allp.period >= 4) & (allp.secs_left <= WINDOW) & (allp.secs_left > 0)].copy()
    nm, nt = len(MARGIN_EDGES) - 1, len(TIME_EDGES) - 1

    # ---- hack fouls. The engine already produces ordinary early fouls, so we model only
    # the excess over the normal rate (measured in the 2nd/3rd quarters).
    late["hacked"] = _label_hacks(late, fouls, actions)
    normal = allp[allp.period.isin([2, 3])]
    normal = normal.sample(min(len(normal), 20000), random_state=0)
    base_rate = float(_label_hacks(normal, fouls, actions).mean())
    late["mb"] = late.margin_start.map(margin_bin)
    late["tb"] = late.secs_left.map(time_bin)
    cnt = late.groupby(["mb", "tb"]).hacked.agg(["sum", "count"])
    # Shrink each cell toward the margin bin's average across time bins.
    by_m = late.groupby("mb").hacked.mean()
    hack = np.zeros((nm, nt))
    for (mb, tb), r in cnt.iterrows():
        prior = by_m.get(mb, 0.0)
        hack[mb, tb] = max(0.0, (r["sum"] + strength * prior) / (r["count"] + strength) - base_rate)
    # Offense leading by <= 0 is never hacked on purpose (defense leads or tied).
    hack[[margin_bin(m) for m in (-10, -5, -2, 0)], :] = 0.0

    # ---- durations and 3-point share late, relative to the same teams earlier
    a = actions.sort_values(["game_id", "period", "t"]).copy()
    a["dt"] = a.t - a.groupby(["game_id", "period"]).t.shift()
    a = a[(a.dt >= 0) & (a.dt <= 35)]
    base_dt = a[(a.secs_left > 720) & (a.period <= 4)].dt.mean()
    # Durations exclude FT trips (hack fouls are timed separately in the engine).
    la = a[(a.period >= 4) & (a.secs_left <= WINDOW) & (a.kind != "ft_trip")].copy()
    la["mb"] = la.margin.map(margin_bin)
    la["tb"] = la.secs_left.map(time_bin)
    dur_mult = np.ones((nm, nt))
    g = la.groupby(["mb", "tb"]).dt.agg(["sum", "count"])
    for (mb, tb), r in g.iterrows():
        dur_mult[mb, tb] = (r["sum"] + strength * base_dt) / ((r["count"] + strength) * base_dt)

    fga = a[a.kind == "fga"]
    base3 = fga[(fga.secs_left > 720)].shot_value.eq(3).mean()
    lf = la[la.kind == "fga"]
    three_mult = np.ones((nm, nt))
    g3 = lf.groupby(["mb", "tb"]).shot_value.agg([lambda s: (s == 3).sum(), "count"])
    g3.columns = ["n3", "n"]
    for (mb, tb), r in g3.iterrows():
        share = (r.n3 + strength * base3) / (r.n + strength)
        # convert share ratio to an odds multiplier on 3PA weight
        three_mult[mb, tb] = (share / (1 - share)) / (base3 / (1 - base3))

    # ---- who gets fouled on hacks: conditional logit on FT% among the 5 on offense
    hk = late[late.hacked]
    ft_trips = actions[(actions.kind == "ft_trip")]
    trips_by = {(g, t): x for (g, t), x in ft_trips.groupby(["game_id", "off_team"])}
    X, chosen = [], []
    for r in hk.itertuples():
        tr = trips_by.get((r.game_id, r.off_team))
        if tr is None:
            continue
        tr = tr[(tr.t >= r.start) & (tr.t <= r.start + 10)]
        if not len(tr):
            continue
        shooter = tr.actor.iloc[0]
        lineup = list(tr.off_on.iloc[0])
        if shooter not in lineup or len(lineup) != 5:
            continue
        X.append([ft_pct.get(p, 0.75) for p in lineup])
        chosen.append(lineup.index(shooter))
    ft_beta = 0.0
    if X:
        X, chosen = np.array(X), np.array(chosen)

        def nll(b):
            u = b[0] * X
            u = u - u.max(1, keepdims=True)
            return -(u[np.arange(len(u)), chosen] - np.log(np.exp(u).sum(1))).sum() + 0.01 * b[0] ** 2

        ft_beta = float(optimize.minimize(nll, [0.0]).x[0])

    return EndgameModel(hack=hack, dur_mult=dur_mult, three_mult=three_mult, ft_beta=ft_beta,
                        meta=dict(n_late=len(late), n_hacks=int(late.hacked.sum()), base_rate=base_rate, n_target=len(chosen) if len(X) else 0))


def fit_clutch_gamma(actions: pd.DataFrame, pm) -> float:
    """MLE of gamma in P(i acts) ~ usage_i^gamma among the 5, on late & close possessions."""
    a = actions[actions.actor.notna() & actions.off_on.map(len).eq(5) & (actions.period >= 4)
                & (actions.secs_left <= CLUTCH_SECS) & (actions.margin.abs() <= CLUTCH_MARGIN)]
    if "shooting" in a:
        a = a[(a.kind != "ft_trip") | a.shooting.fillna(True).astype(bool)]
    lk = pm.meta["_lookup"]
    L, c = [], []
    for lu, act in zip(a.off_on, a.actor):
        ix = [lk.get(int(p), -1) for p in lu]
        if min(ix) < 0 or int(act) not in lu:
            continue
        L.append(np.log(pm.usage[ix]))
        c.append(list(lu).index(int(act)))
    if len(L) < 200:
        return 1.0
    L, c = np.array(L), np.array(c)

    def nll(g):
        u = g[0] * L
        u = u - u.max(1, keepdims=True)
        return -(u[np.arange(len(u)), c] - np.log(np.exp(u).sum(1))).sum()

    return float(optimize.minimize(nll, [1.0]).x[0])

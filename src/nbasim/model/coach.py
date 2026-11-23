"""Coach agent, learned from real substitution patterns.

Three models, all evaluated at dead balls (the only time subs can happen):
  sub-out:  P(player on the floor gets subbed out) from stint length, minutes vs.
            his expected role, fouls, close-late games, blowouts, and the type of stoppage
  sub-in:   which bench player comes in (choice among available players) from role,
            minutes behind schedule, rest, fouls, game situation, and size match
  timeout:  P(team calls a timeout) from period, late-close games, and opponent runs

The same feature functions are used for training and inside the simulation, so the
simulated coach reacts to simulated game state the way real coaches react to real state.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, sparse

from nbasim.data.actions import PERSONAL_FOUL_TYPES
from nbasim.model.fitting import ridge_logistic

OPP_TYPES = ["period_start", "timeout", "foul", "ft", "tov", "other"]
REG = 2880.0


# ----------------------------------------------------------------------------- features
def situation(period: int, clock: float, margin_abs: float):
    secs_left = (4 - period) * 720 + clock if period <= 4 else clock
    late_close = float(period >= 4 and secs_left <= 300 and margin_abs <= 8)
    garbage = (max(0.0, margin_abs - 12) / 10 * max(0.0, 1 - secs_left / 720)) if period >= 4 else 0.0
    if period == 3:  # big leads late in the 3rd also start to matter
        garbage = max(0.0, margin_abs - 20) / 10 * max(0.0, 1 - clock / 720) * 0.5
    return secs_left, late_close, garbage


def foul_trouble(fouls: np.ndarray, period: int) -> np.ndarray:
    limit = period + 1 if period <= 4 else 5
    return (fouls >= limit).astype(float)


OUT_NAMES = [f"opp_{o}" for o in OPP_TYPES] + [
    "stint", "stint_sq", "ahead", "role", "foul_trouble", "close_x_role", "garbage_x_role", "garbage",
    "q3start_x_starter", "end_period", "stint_x_role", "stint_sq_x_role", "ahead_x_role", "role_sq",
    "period_min_x_role",
]


def out_features(opp: str, stint_min, ahead_min, exp_min, fouls, starter, period, clock, margin_abs):
    """Features for each on-floor player (arrays of equal length)."""
    n = len(stint_min)
    _, late_close, garbage = situation(period, clock, margin_abs)
    ft = foul_trouble(fouls, period) * (1 - late_close)
    role = exp_min / 36
    X = np.zeros((n, len(OUT_NAMES)))
    X[:, OPP_TYPES.index(opp)] = 1
    k = len(OPP_TYPES)
    X[:, k + 0] = stint_min
    X[:, k + 1] = stint_min**2 / 10
    X[:, k + 2] = np.clip(ahead_min, -15, 15)
    X[:, k + 3] = role
    X[:, k + 4] = ft
    X[:, k + 5] = late_close * role
    X[:, k + 6] = garbage * role
    X[:, k + 7] = garbage
    X[:, k + 8] = float(opp == "period_start" and period == 3) * starter
    X[:, k + 9] = float(clock < 60 and opp != "period_start")
    X[:, k + 10] = stint_min * role
    X[:, k + 11] = stint_min**2 / 10 * role
    X[:, k + 12] = np.clip(ahead_min, -15, 15) * role
    X[:, k + 13] = role**2
    plen = 720 if period <= 4 else 300
    X[:, k + 14] = (plen - clock) / 60 * role
    return X


IN_NAMES = ["role", "behind", "rest", "rest_sq", "never_played", "foul_trouble", "close_x_role",
            "garbage_x_role", "size_gap", "q3start_x_starter", "starter", "role_sq", "rest_x_role",
            "behind_x_role"]


def in_features(opp, exp_min, behind_min, rest_min, never_played, fouls, starter, size_gap,
                period, clock, margin_abs):
    n = len(exp_min)
    _, late_close, garbage = situation(period, clock, margin_abs)
    role = exp_min / 36
    r = np.minimum(rest_min, 24) / 10
    X = np.zeros((n, len(IN_NAMES)))
    X[:, 0] = role
    X[:, 1] = np.clip(behind_min, -15, 15)
    X[:, 2] = r
    X[:, 3] = r**2
    X[:, 4] = never_played
    X[:, 5] = foul_trouble(fouls, period) * (1 - late_close)
    X[:, 6] = late_close * role
    X[:, 7] = garbage * role
    X[:, 8] = size_gap
    X[:, 9] = float(opp == "period_start" and period == 3) * starter
    X[:, 10] = starter
    X[:, 11] = role**2
    X[:, 12] = r * role
    X[:, 13] = np.clip(behind_min, -15, 15) * role
    return X


TO_NAMES = ["p1", "p2", "p3", "p4", "ot", "late_close", "opp_run", "own_run", "end_period"]


def timeout_features(period, clock, margin_abs, opp_run, own_run):
    _, late_close, _ = situation(period, clock, margin_abs)
    x = np.zeros(len(TO_NAMES))
    x[min(period, 5) - 1] = 1
    x[5] = late_close
    x[6] = min(opp_run, 15) / 5
    x[7] = min(own_run, 15) / 5
    x[8] = float(clock < 120)
    return x


# ----------------------------------------------------------------------------- model
@dataclass
class CoachModel:
    out_coef: np.ndarray
    in_coef: np.ndarray
    to_coef: np.ndarray
    meta: dict = field(default_factory=dict)

    def p_out(self, X):
        return 1 / (1 + np.exp(-(X @ self.out_coef)))

    def in_probs(self, X):
        u = X @ self.in_coef
        e = np.exp(u - u.max())
        return e / e.sum()

    def p_timeout(self, x):
        return 1 / (1 + np.exp(-(x @ self.to_coef)))

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "CoachModel":
        with open(path, "rb") as f:
            return pickle.load(f)


# ----------------------------------------------------------------------------- training data
DEAD_EVENTS = {"foul", "timeout", "fta", "violation", "jump", "tov", "fga"}


def _opp_type(group: pd.DataFrame) -> str:
    ev = set(group.event)
    if "timeout" in ev:
        return "timeout"
    if "foul" in ev:
        return "foul"
    if "fta" in ev:
        return "ft"
    if "tov" in ev:
        return "tov"
    return "other"


def build_coach_data(events: pd.DataFrame, exp: pd.DataFrame, size: dict):
    """Returns (out_X, out_y, in_X, in_group, in_chosen, to_X, to_y).

    exp: expected-minutes table with game_id, player_id, exp_min, starter_rate, min.
    size: player_id -> size proxy (log defensive rebounding weight).
    """
    exp_idx = exp.set_index(["game_id", "player_id"])
    out_X, out_y, in_X, in_g, in_c, to_X, to_y = [], [], [], [], [], [], []
    gcount = 0
    for gid, g in events.groupby("game_id", sort=False):
        home, away = int(g.home_id.iloc[0]), int(g.away_id.iloc[0])
        try:
            ge = exp_idx.loc[gid]
        except KeyError:
            continue
        roster = {home: [], away: []}
        info = {}
        for pid, r in ge.iterrows():
            if r["min"] > 0 and r.team_id in roster:
                roster[int(r.team_id)].append(int(pid))
                info[int(pid)] = (float(r.exp_min), float(r.starter_rate))
        if not roster[home] or not roster[away]:
            continue
        played = {p: 0.0 for t in roster for p in roster[t]}
        stint_start, last_out, fouls = {}, {}, {p: 0 for p in played}
        g = g.reset_index(drop=True)
        rows = g.to_dict("records")
        prev_t = None
        prev_on = {home: set(rows[0]["home_on"]), away: set(rows[0]["away_on"])}
        for t in (home, away):
            for p in prev_on[t]:
                stint_start[p] = 0.0
        score_hist = []  # (t, home_score, away_score)

        # Group rows by (period, t).
        i, n = 0, len(rows)
        while i < n:
            j = i
            while j < n and rows[j]["t"] == rows[i]["t"] and rows[j]["period"] == rows[i]["period"]:
                j += 1
            grp = rows[i:j]
            r0 = grp[0]
            t_now = r0["t"]
            # Accumulate playing time up to this moment with the lineup in force.
            if prev_t is not None:
                dt = t_now - prev_t
                for team in (home, away):
                    for p in prev_on[team]:
                        played[p] = played.get(p, 0) + dt
            prev_t = t_now
            cur_on = {home: set(r0["home_on"]), away: set(r0["away_on"])}
            # Lineup changes that happened before this group (period breaks).
            period_start = i > 0 and rows[i - 1]["period"] != r0["period"]
            if period_start:
                _record(cur_on, prev_on, "period_start", r0, home, away, roster, info, played, stint_start,
                        last_out, fouls, size, gid, out_X, out_y, in_X, in_g, in_c)
            for team in (home, away):
                for p in cur_on[team] - prev_on[team]:
                    stint_start[p] = t_now
                for p in prev_on[team] - cur_on[team]:
                    last_out[p] = t_now

            # Fouls in this group.
            for r in grp:
                if r["event"] == "foul" and r["subtype"] in PERSONAL_FOUL_TYPES and r["player_id"] in fouls:
                    fouls[r["player_id"]] += 1
            score_hist.append((t_now, grp[-1]["home_score"], grp[-1]["away_score"]))

            is_dead = any(r["event"] in DEAD_EVENTS and not (r["event"] == "tov" and pd.notna(r.get("steal_id")))
                          and not (r["event"] == "fga" and not r["made"]) for r in grp)
            if is_dead and j < n and rows[j]["period"] == r0["period"]:
                after = {home: set(rows[j]["home_on"]), away: set(rows[j]["away_on"])}
                opp = _opp_type(pd.DataFrame(grp))
                _record(after, cur_on, opp, grp[-1], home, away, roster, info, played, stint_start,
                        last_out, fouls, size, gid, out_X, out_y, in_X, in_g, in_c)
                # Timeout decisions.
                to_teams = {r["team_id"] for r in grp if r["event"] == "timeout"}
                for team in (home, away):
                    opp_run, own_run = _runs(score_hist, team == home, t_now)
                    margin = abs(grp[-1]["home_score"] - grp[-1]["away_score"])
                    to_X.append(timeout_features(r0["period"], r0["clock"], margin, opp_run, own_run))
                    to_y.append(float(team in to_teams))
                for team in (home, away):
                    for p in after[team] - cur_on[team]:
                        stint_start[p] = rows[j]["t"]
                    for p in cur_on[team] - after[team]:
                        last_out[p] = rows[j]["t"]
                cur_on = after
            prev_on = cur_on
            i = j
        gcount += 1
    in_group = np.concatenate([np.full(len(x), k) for k, x in enumerate(in_X)]) if in_X else np.array([])
    return (np.vstack(out_X), np.concatenate(out_y), np.vstack(in_X), in_group, np.concatenate(in_c),
            np.vstack(to_X), np.array(to_y), gcount)


def _runs(hist, is_home, t_now, window=150.0):
    """Points scored by the opponent and by this team over the last `window` seconds."""
    past = [h for h in hist if t_now - h[0] <= window]
    if not past:
        return 0, 0
    first = next((h for h in reversed(hist) if t_now - h[0] > window), (0, 0, 0))
    dh, da = past[-1][1] - first[1], past[-1][2] - first[2]
    return (da, dh) if is_home else (dh, da)


def _record(after, before, opp, r, home, away, roster, info, played, stint_start, last_out, fouls, size,
            gid, out_X, out_y, in_X, in_g, in_c):
    period, clock, t = r["period"], r["clock"], r["t"]
    margin_abs = abs(r["home_score"] - r["away_score"])
    frac = min(t / REG, 1.0)
    for team in (home, away):
        on = [p for p in before[team] if p in info]
        if len(on) != len(before[team]):
            continue
        outs = [p for p in on if p not in after[team]]
        ins = [p for p in after[team] if p not in before[team]]
        e = np.array([info[p][0] for p in on])
        out_X.append(out_features(
            opp,
            stint_min=np.array([(t - stint_start.get(p, t)) / 60 for p in on]),
            ahead_min=np.array([played.get(p, 0) / 60 for p in on]) - e * frac,
            exp_min=e,
            fouls=np.array([fouls.get(p, 0) for p in on]),
            starter=np.array([info[p][1] for p in on]),
            period=period, clock=clock, margin_abs=margin_abs))
        out_y.append(np.array([p in outs for p in on], dtype=float))
        bench = [p for p in roster[team] if p not in before[team] and fouls.get(p, 0) < 6]
        for p_in in ins:
            if p_in not in bench:
                continue
            gap = np.array([min(abs(size.get(b, 0) - size.get(o, 0)) for o in outs) if outs else 0
                            for b in bench])
            e_b = np.array([info[b][0] for b in bench])
            in_X.append(in_features(
                opp, exp_min=e_b,
                behind_min=e_b * frac - np.array([played.get(b, 0) / 60 for b in bench]),
                rest_min=np.array([(t - last_out.get(b, 0)) / 60 for b in bench]),
                never_played=np.array([b not in last_out and b not in stint_start for b in bench], dtype=float),
                fouls=np.array([fouls.get(b, 0) for b in bench]),
                starter=np.array([info[b][1] for b in bench]),
                size_gap=gap, period=period, clock=clock, margin_abs=margin_abs))
            in_c.append(np.array([b == p_in for b in bench], dtype=float))
            bench = [b for b in bench if b != p_in]


# ----------------------------------------------------------------------------- fitting
def _fit_conditional_logit(X, group, chosen, ridge=1.0):
    n_groups = int(group.max()) + 1
    G = sparse.csr_matrix((np.ones(len(group)), (group, np.arange(len(group)))), shape=(n_groups, len(group)))

    def f(b):
        u = X @ b
        m = np.zeros(n_groups)
        np.maximum.at(m, group, u)
        e = np.exp(u - m[group])
        s = G @ e
        ll = (chosen * u).sum() - (m + np.log(s)).sum()
        p = e / s[group]
        grad = X.T @ (chosen - p)
        return -ll + 0.5 * ridge * b @ b, -grad + ridge * b

    res = optimize.minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    return res.x


def fit_coach_model(events, exp, size) -> CoachModel:
    oX, oy, iX, ig, ic, tX, ty, n_games = build_coach_data(events, exp, size)
    pen_o = np.r_[np.zeros(len(OPP_TYPES)), np.ones(oX.shape[1] - len(OPP_TYPES))]
    out_coef, _ = ridge_logistic(sparse.csr_matrix(oX), oy, pen_o)
    in_coef = _fit_conditional_logit(iX, ig, ic)
    to_coef, _ = ridge_logistic(sparse.csr_matrix(tX), ty, np.r_[np.zeros(5), np.ones(len(TO_NAMES) - 5)])
    return CoachModel(out_coef, in_coef, to_coef, meta=dict(
        n_games=n_games, n_out=len(oy), n_in=int(ic.sum()), n_to=len(ty),
        out_rate=float(oy.mean()), to_rate=float(ty.mean())))

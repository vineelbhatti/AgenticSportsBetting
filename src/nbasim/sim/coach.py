"""Coach agent: decides who is on the floor.

v0 (rule-based placeholder, to be replaced by a coach model learned from rotation data):
  - each player has a target minutes number (pre-game input)
  - at dead balls, swap the most over-played on-floor player for the most
    under-played bench player once the gap is big enough
  - foul trouble: sit players whose fouls are high for the period
  - blowouts: late in a lopsided 4th quarter, the bench comes in; if the lead
    shrinks, the targets switch back and starters return
"""
from __future__ import annotations

import numpy as np

REG_SECS = 4 * 720


class RuleCoach:
    def __init__(self, gp, starters: list[np.ndarray], target_min: np.ndarray,
                 swap_gap: float = 150.0, min_stint: float = 180.0):
        self.gp = gp
        self.starters = [np.asarray(s) for s in starters]
        self.target = np.asarray(target_min, dtype=float) * 60  # seconds
        self.swap_gap = swap_gap
        self.min_stint = min_stint

    # Foul limits by period: sit if fouls >= this (until the next period).
    FOUL_LIMIT = {1: 2, 2: 3, 3: 4, 4: 5}

    def _deficit(self, st, players):
        frac = min(st.elapsed / REG_SECS, 1.0)
        return self.target[players] * frac - st.box[players, -1]  # positive = under-played

    def _garbage_time(self, st, team):
        secs_left = (4 - st.period) * 720 + st.clock if st.period <= 4 else st.clock
        return st.period >= 4 and abs(st.margin(team)) >= 20 and secs_left <= 360 + 30 * (abs(st.margin(team)) - 20)

    def _available(self, st, team):
        idx = np.where(self.gp.team == team)[0]
        return idx[~st.out[idx]]

    def period_start(self, st, eng):
        for team in (0, 1):
            if st.period == 1:
                st.on[team] = self.starters[team].copy()
                st.stint_start[st.on[team]] = st.elapsed
            else:
                self._adjust(st, team, period_break=True)

    def forced_sub(self, st, team, p):
        avail = [q for q in self._available(st, team) if q not in st.on[team]]
        if not avail:
            return
        d = self._deficit(st, np.array(avail))
        q = avail[int(np.argmax(d))]
        st.on[team] = np.where(st.on[team] == p, q, st.on[team])
        st.stint_start[q] = st.elapsed

    def dead_ball(self, st, eng):
        for team in (0, 1):
            self._adjust(st, team)

    def _adjust(self, st, team, period_break=False):
        on = st.on[team]
        bench = np.array([q for q in self._available(st, team) if q not in on])
        if len(bench) == 0:
            return
        garbage = self._garbage_time(st, team)
        limit = self.FOUL_LIMIT.get(st.period, 5)
        late_close = st.period >= 4 and (st.clock <= 300 or st.period > 4) and abs(st.margin(team)) <= 10

        def priority(players, on_floor):
            # Higher = more deserving of playing time right now.
            pr = self._deficit(st, players)
            starter_rank = np.array([p in self.starters[team] for p in players], dtype=float)
            if garbage:
                pr = -1000 * starter_rank + self.target[players] * 0  # bench gets in
            elif late_close:
                pr = pr + 600 * (self.target[players] / 60 >= 28)  # closers play
            fouls = st.box[players, -2]
            if not late_close:
                pr = pr - 1000 * (fouls >= limit)
            return pr

        for _ in range(5):
            on = st.on[team]
            bench = np.array([q for q in self._available(st, team) if q not in on])
            if len(bench) == 0:
                break
            pr_on = priority(on, True)
            stint = st.elapsed - st.stint_start[on]
            pr_on = pr_on + np.where(stint < self.min_stint, 400, 0) * (not garbage) * (not period_break)
            pr_b = priority(bench, False)
            i, j = int(np.argmin(pr_on)), int(np.argmax(pr_b))
            if pr_b[j] - pr_on[i] < self.swap_gap:
                break
            out, inn = on[i], bench[j]
            st.on[team] = np.where(on == out, inn, on)
            st.stint_start[inn] = st.elapsed

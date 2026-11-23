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

    def dead_ball(self, st, eng, kind=None):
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


class LearnedCoach:
    """Coach agent driven by the CoachModel learned from real substitution data.

    Pre-game inputs per player: expected minutes, starter rate, size proxy.
    In-game it sees only the simulated state: stints, minutes, fouls, score, clock.
    """

    MAX_TIMEOUTS = 7

    def __init__(self, gp, cm, starters, exp_min, starter_rate, size, rng, coach_ids=(None, None)):
        from nbasim.model import coach as cmod
        self.cmod = cmod
        self.gp, self.cm, self.rng = gp, cm, rng
        self.starters = [np.asarray(s) for s in starters]
        self.exp_min = np.asarray(exp_min, dtype=float)
        self.starter_rate = np.asarray(starter_rate, dtype=float)
        self.size = np.asarray(size, dtype=float)
        n = len(gp.ids)
        self.last_out = np.full(n, np.nan)
        self.timeouts = np.zeros(2, dtype=int)
        self.hist = [(0.0, 0, 0)]
        # Each bench gets its own coach's tendencies (league coach if unknown).
        coefs = getattr(cm, "coefs", None)
        self.coef = [coefs(c) if coefs else (cm.out_coef, cm.in_coef, cm.to_coef) for c in coach_ids]

    # -------------------------------------------------------------- engine hooks
    def period_start(self, st, eng):
        if st.period == 1:
            for team in (0, 1):
                st.on[team] = self.starters[team].copy()
                st.stint_start[st.on[team]] = 0.0
            return
        for team in (0, 1):
            self._decide(st, team, "period_start")

    def forced_sub(self, st, team, p):
        """Fouled-out (or injured) player must leave: pick a replacement now."""
        bench = self._bench(st, team)
        if len(bench) == 0:
            return
        q = self._choose_in(st, team, bench, [p], "foul")
        self._swap(st, team, p, q)

    def dead_ball(self, st, eng, kind=None):
        kind = kind or "other"
        self.hist.append((st.elapsed, int(st.score[0]), int(st.score[1])))
        # Timeouts: each team may call one; a timeout becomes the stoppage type.
        margin = abs(st.margin(0))
        for team in (0, 1):
            if self.timeouts[team] >= self.MAX_TIMEOUTS:
                continue
            opp_run, own_run = self._runs(st, team)
            x = self.cmod.timeout_features(st.period, st.clock, margin, opp_run, own_run)
            if self.rng.random() < 1 / (1 + np.exp(-(x @ self.coef[team][2]))):
                self.timeouts[team] += 1
                if getattr(self, "recorder", None):
                    self.recorder.timeout(team)
                kind = "timeout"
                break
        for team in (0, 1):
            self._decide(st, team, kind)

    # -------------------------------------------------------------- internals
    def _runs(self, st, team, window=150.0):
        t = st.elapsed
        first = next((h for h in reversed(self.hist) if t - h[0] > window), (0, 0, 0))
        dh, da = int(st.score[0]) - first[1], int(st.score[1]) - first[2]
        return (da, dh) if team == 0 else (dh, da)

    def _bench(self, st, team):
        idx = np.where(self.gp.team == team)[0]
        return np.array([q for q in idx if not st.out[q] and q not in st.on[team]], dtype=int)

    def _decide(self, st, team, kind):
        on = st.on[team]
        frac = min(st.elapsed / REG_SECS, 1.0)
        margin_abs = abs(st.margin(team))
        X = self.cmod.out_features(
            kind,
            stint_min=(st.elapsed - st.stint_start[on]) / 60,
            ahead_min=st.box[on, -1] / 60 - self.exp_min[on] * frac,
            exp_min=self.exp_min[on],
            fouls=st.box[on, -2],
            starter=self.starter_rate[on],
            period=st.period, clock=st.clock, margin_abs=margin_abs)
        p_out = 1 / (1 + np.exp(-(X @ self.coef[team][0])))
        outs = on[self.rng.random(len(on)) < p_out]
        if getattr(self, "recorder", None):
            self.recorder.sub_probs(team, on, p_out, kind)
        if len(outs) == 0:
            return
        bench = self._bench(st, team)
        for p in outs:
            if len(bench) == 0:
                break
            q = self._choose_in(st, team, bench, outs, kind)
            self._swap(st, team, p, q)
            bench = bench[bench != q]

    def _choose_in(self, st, team, bench, outs, kind):
        frac = min(st.elapsed / REG_SECS, 1.0)
        never = np.isnan(self.last_out[bench]) & np.isnan(st.stint_start[bench])
        rest = np.where(np.isnan(self.last_out[bench]), st.elapsed, st.elapsed - self.last_out[bench]) / 60
        gap = np.min(np.abs(self.size[bench][:, None] - self.size[np.asarray(outs)][None, :]), axis=1)
        X = self.cmod.in_features(
            kind, exp_min=self.exp_min[bench],
            behind_min=self.exp_min[bench] * frac - st.box[bench, -1] / 60,
            rest_min=rest, never_played=never.astype(float), fouls=st.box[bench, -2],
            starter=self.starter_rate[bench], size_gap=gap,
            period=st.period, clock=st.clock, margin_abs=abs(st.margin(team)))
        u = X @ self.coef[team][1]
        e = np.exp(u - u.max())
        return bench[self.rng.choice(len(bench), p=e / e.sum())]

    def _swap(self, st, team, out, inn):
        st.on[team] = np.where(st.on[team] == out, inn, st.on[team])
        self.last_out[out] = st.elapsed
        st.stint_start[inn] = st.elapsed

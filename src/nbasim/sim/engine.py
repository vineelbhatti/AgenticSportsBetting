"""Possession-by-possession game engine.

Each "try" in a possession:
  1. clock runs (duration depends on team pace and whether it's a second chance)
  2. the defense may commit a non-shooting foul (bonus -> free throws)
  3. the offense's players decide: who acts and what they do (shot zone / turnover / draw foul)
  4. outcomes are drawn: make/miss, assist, block, steal, free throws, rebound
The coach agent is asked for substitutions at dead balls and period breaks.
All game context (score, fouls, minutes) comes from the simulation itself.

Optional `recorder` (see sim/recorder.py) receives every event for replay/debugging. It
never draws from the engine's random generator, so results are identical with or without it.
"""
from __future__ import annotations

import numpy as np

from nbasim.model.player import KINDS
from nbasim.sim.params import GameParams

STATS = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
         "ast", "stl", "blk", "tov", "pf", "sec"]
S = {s: i for i, s in enumerate(STATS)}
ZONE_GROUP = np.array([0, 0, 1, 2, 2])  # rim, paint, mid, corner3, above3
THREE = np.array([False, False, False, True, True])
K_TOV, K_FT = KINDS.index("tov"), KINDS.index("ft_trip")
FT_ZONE = 5


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class GameState:
    def __init__(self, gp: GameParams):
        n = len(gp.ids)
        self.box = np.zeros((n, len(STATS)))
        self.score = np.zeros(2, dtype=int)
        self.on = [None, None]             # arrays of 5 local indices per team
        self.period = 1
        self.clock = 720.0
        self.team_fouls = np.zeros(2, dtype=int)
        self.late_fouls = np.zeros(2, dtype=int)  # fouls in the last 2 min of the period
        self.stint_start = np.full(n, np.nan)     # game-seconds when current stint began
        self.elapsed = 0.0
        self.out = np.zeros(n, dtype=bool)        # unavailable (fouled out / injured)

    def margin(self, team):
        return int(self.score[team] - self.score[1 - team])


class Engine:
    def __init__(self, gp: GameParams, coach, rng: np.random.Generator, endgame=None, recorder=None):
        self.gp, self.coach, self.rng, self.endgame = gp, coach, rng, endgame
        self.st = GameState(gp)
        self.rec = recorder
        if recorder is not None:
            recorder.attach(self)
            coach.recorder = recorder

    # ------------------------------------------------------------------ helpers
    def _pick(self, idx, weights):
        w = np.asarray(weights, dtype=float)
        return idx[self.rng.choice(len(idx), p=w / w.sum())]

    def _run_clock(self, dt):
        st = self.st
        dt = min(dt, st.clock)
        st.clock -= dt
        st.elapsed += dt
        for t in (0, 1):
            st.box[st.on[t], S["sec"]] += dt

    def _personal_foul(self, p, team, counts_for_team=True):
        st = self.st
        st.box[p, S["pf"]] += 1
        if counts_for_team:
            st.team_fouls[team] += 1
            if st.clock <= 120:
                st.late_fouls[team] += 1
        if st.box[p, S["pf"]] >= 6:
            st.out[p] = True
            self.coach.forced_sub(self.st, team, p)

    def _in_bonus(self, def_team):
        """Would the next defensive foul give free throws? (5th team foul of the period,
        or 2nd foul inside the last two minutes.)"""
        st = self.st
        return st.team_fouls[def_team] >= 4 or (st.clock <= 120 and st.late_fouls[def_team] >= 1)

    def _free_throws(self, shooter, n, off):
        """Shoot n free throws. Returns True if the last one was missed (live rebound)."""
        gp, st = self.gp, self.st
        made = self.rng.random(n) < gp.ft[shooter]
        st.box[shooter, S["fta"]] += n
        st.box[shooter, S["ftm"]] += made.sum()
        st.box[shooter, S["pts"]] += made.sum()
        if self.rec:
            for i, m in enumerate(made):
                st.score[off] += int(m)
                self.rec.free_throw(shooter, i + 1, n, bool(m), p=float(gp.ft[shooter]))
        else:
            st.score[off] += int(made.sum())
        return not made[-1]

    def _rebound(self, off, zone):
        """Returns True if the offense keeps the ball."""
        gp, st, rng = self.gp, self.st, self.rng
        o, d = st.on[off], st.on[1 - off]
        p_oreb = _sig(gp.oreb_base[zone] + gp.oreb_off[o].sum() - gp.oreb_def[d].sum())
        if rng.random() < p_oreb:
            who = None
            if rng.random() >= gp.team_reb_share[0]:
                who = self._pick(o, gp.reb_off_w[o])
                st.box[who, S["oreb"]] += 1
            if self.rec:
                self.rec.rebound(who, off, True, p_oreb=float(p_oreb))
            return True
        who = None
        if rng.random() >= gp.team_reb_share[1]:
            who = self._pick(d, gp.reb_def_w[d])
            st.box[who, S["dreb"]] += 1
        if self.rec:
            self.rec.rebound(who, 1 - off, False, p_oreb=float(p_oreb))
        return False

    # ------------------------------------------------------------------ late game
    def _hack_foul(self, off, o, d):
        """Trailing defense fouls on purpose right away. Returns True if the offense
        keeps the ball (offensive rebound off a missed last FT, or a non-bonus foul)."""
        gp, st, rng = self.gp, self.st, self.rng
        self._run_clock(min(st.clock, rng.uniform(1.0, 4.0)))
        dfn = 1 - off
        bonus = self._in_bonus(dfn)
        fouler = self._pick(d, gp.fouler[d])
        self._personal_foul(fouler, dfn)
        if self.rec:
            self.rec.foul(fouler, dfn, "intentional", bonus=bonus)
        self._stoppage("foul")
        if not bonus:
            return True  # side out; they'll foul again
        o = st.on[off]
        # Data: leading teams get the ball to good FT shooters before the foul.
        fouled = self._pick(o, np.exp(self.endgame.ft_beta * (gp.ft[o] - gp.ft[o].mean())))
        if self._free_throws(fouled, 2, off):
            return self._rebound(off, FT_ZONE)
        return False

    # ------------------------------------------------------------------ possession
    def _stoppage(self, kind):
        if self.st.clock > 0:
            self.coach.dead_ball(self.st, self, kind)

    def _possession(self, off):
        """Play one possession for team `off`.

        Returns the kind of stoppage it ended with ("tov", "other") or None if the ball
        stayed live. Foul stoppages are handled inside (subs happen before the FTs).
        """
        gp, st, rng = self.gp, self.st, self.rng
        second = False
        carry = None  # time left in a try that was interrupted by a non-shooting foul
        while True:
            if st.clock <= 0:
                return None
            o, d = st.on[off], st.on[1 - off]
            # Late-game strategy (last 3 minutes of the 4th / overtime).
            cell = None
            if self.endgame is not None and st.period >= 4 and st.clock <= 180:
                cell = self.endgame.cell(st.margin(off), st.clock)
                if carry is None and not second and rng.random() < self.endgame.hack[cell]:
                    if self._hack_foul(off, o, d):
                        second = True
                        continue
                    return None
            if carry is not None:
                dt, carry = carry, None
            else:
                pool = gp.dur_second if second else gp.dur_new
                dt = pool[rng.integers(len(pool))] * gp.pace[off]
                if cell is not None:
                    dt *= self.endgame.dur_mult[cell]
            if dt >= st.clock:
                if st.clock < 1.0:  # no time for a real shot
                    self._run_clock(st.clock)
                    return None
                dt = st.clock - rng.uniform(0, min(st.clock, 2.0))  # last-shot possession
            o, d = st.on[off], st.on[1 - off]
            dfn = 1 - off

            # Non-shooting defensive foul during the try. (Measured try durations already
            # include the time around these fouls, so the try just resumes afterwards.)
            if rng.random() < gp.nsf_rate:
                u = rng.random()
                self._run_clock(u * dt)
                carry = (1 - u) * dt
                fouler = self._pick(d, gp.fouler[d])
                bonus = self._in_bonus(dfn)
                self._personal_foul(fouler, dfn)
                if self.rec:
                    self.rec.foul(fouler, dfn, "personal", bonus=bonus)
                if bonus:
                    self._run_clock(carry)  # the FT trip counts as a full try in the data
                    carry = None
                    fouled = self._pick(o, gp.usage[o])
                    self._stoppage("foul")
                    if self._free_throws(fouled, 2, off):
                        if self._rebound(off, FT_ZONE):
                            second = True
                            continue
                    return None
                self._stoppage("foul")  # side out, chance to sub
                continue

            self._run_clock(dt)

            # Who acts and what they do.
            if rng.random() < gp.team_tov_rate:
                if self.rec:
                    self.rec.turnover(None, off, "team (shot clock / violation)")
                return "tov"  # team turnover (shot clock, 8-second, etc.)
            u = gp.usage[o]
            if self.endgame is not None and self.endgame.is_clutch(st.period, st.clock if st.period >= 4 else 999,
                                                                  st.margin(off)):
                u = u ** self.endgame.clutch_gamma
            w = u[:, None] * gp.mix[o] * gp.team_mix_def[1 - off]
            if cell is not None:
                w = w.copy()
                w[:, 3:5] *= self.endgame.three_mult[cell]
            flat = rng.choice(w.size, p=(w / w.sum()).ravel())
            actor, kind = o[flat // w.shape[1]], flat % w.shape[1]
            if self.rec:
                self.rec.decision(off, o, w / w.sum(), actor, kind)

            if kind == K_TOV:
                st.box[actor, S["tov"]] += 1
                p_steal = min(0.95, gp.steal_base * gp.stealer[d].mean())
                u = rng.random()
                if u < p_steal:
                    stealer = self._pick(d, gp.stealer[d])
                    st.box[stealer, S["stl"]] += 1
                    if self.rec:
                        self.rec.turnover(actor, off, "steal", stolen_by=stealer)
                    return None  # live ball
                if u < p_steal + gp.off_foul_share:
                    self._personal_foul(actor, off, counts_for_team=False)
                    if self.rec:
                        self.rec.turnover(actor, off, "offensive foul")
                        self.rec.foul(actor, off, "offensive")
                    return "foul"
                if self.rec:
                    self.rec.turnover(actor, off, "bad pass / lost ball / violation")
                return "tov"

            if kind == K_FT:  # shooting foul drawn
                fouler = self._pick(d, gp.fouler[d])
                self._personal_foul(fouler, dfn)
                n = 3 if rng.random() < gp.p_three_ft else 2
                if self.rec:
                    self.rec.foul(fouler, dfn, "shooting", fouled=actor, n_ft=n)
                self._stoppage("foul")
                if self._free_throws(actor, n, off):
                    if self._rebound(off, FT_ZONE):
                        second = True
                        continue
                return None

            # Field goal attempt.
            z = kind
            logit = (gp.zone_base[z] + gp.shoot[actor, z] + gp.rim_def[d, ZONE_GROUP[z]].sum()
                     + gp.team_def[dfn, ZONE_GROUP[z]]
                     + (gp.home_adv if off == 0 else 0.0) + gp.shot_ctx[off]
                     + gp.lead_coef * min(max(st.margin(off), -25), 25) / 10)
            p_make = _sig(logit)
            made = rng.random() < p_make
            pts = 3 if THREE[z] else 2
            st.box[actor, S["fga"]] += 1
            if THREE[z]:
                st.box[actor, S["fg3a"]] += 1
            if made:
                st.box[actor, S["fgm"]] += 1
                st.box[actor, S["pts"]] += pts
                if THREE[z]:
                    st.box[actor, S["fg3m"]] += 1
                st.score[off] += pts
                assister = None
                if rng.random() < gp.ast_rate[actor, z]:
                    mates = o[o != actor]
                    assister = self._pick(mates, gp.passer[mates] * gp.pair_ast[mates, actor])
                    st.box[assister, S["ast"]] += 1
                if self.rec:
                    self.rec.shot(actor, off, int(z), True, float(p_make), assist=assister)
                if rng.random() < gp.and1[z]:
                    fouler = self._pick(d, gp.fouler[d])
                    self._personal_foul(fouler, dfn)
                    if self.rec:
                        self.rec.foul(fouler, dfn, "shooting (and-one)", fouled=actor, n_ft=1)
                    self._stoppage("foul")
                    if self._free_throws(actor, 1, off):
                        if self._rebound(off, FT_ZONE):
                            second = True
                            continue
                    return None
                return "other"  # made basket
            p_blk = min(0.9, gp.block_base[z] * gp.blocker[d].mean())
            blocker = None
            if rng.random() < p_blk:
                blocker = self._pick(d, gp.blocker[d])
                st.box[blocker, S["blk"]] += 1
            if self.rec:
                self.rec.shot(actor, off, int(z), False, float(p_make), block=blocker)
            if self._rebound(off, z):
                second = True
                continue
            return None

    # ------------------------------------------------------------------ game
    def _resume(self, start: dict) -> tuple[int, float | None]:
        """Load a live game state. start: period, clock (seconds left in the period), score
        (home, away), optional box (players x STATS so far, incl. seconds played) and
        team_fouls. Returns (period to play, clock to resume at or None = start of period)."""
        st = self.st
        st.score[:] = start["score"]
        if start.get("box") is not None:
            st.box[:] = start["box"]
        st.out[:] = st.box[:, S["pf"]] >= 6  # fouled out
        period, clock = int(start["period"]), float(start["clock"])
        if clock <= 0:  # between periods: resume at the start of the next one
            period, clock = period + 1, None
        done = lambda p: (p - 1) * 720.0 if p <= 5 else 2880.0 + (p - 5) * 300.0
        length = 720.0 if period <= 4 else 300.0
        st.elapsed = done(period) + (length - clock if clock is not None else 0.0)
        # Lineup on the floor: unknown from the scoreboard, so start from the starters (minus
        # fouled-out players); the coach re-picks at the next stoppage using minutes played.
        for team, s in enumerate(self.coach.starters):
            on = [p for p in s if not st.out[p]]
            bench = [p for p in np.where((self.gp.team == team) & ~st.out)[0] if p not in on]
            st.on[team] = np.array((on + bench)[:5])
            st.stint_start[st.on[team]] = st.elapsed
        if start.get("team_fouls") is not None and clock is not None:
            st.team_fouls[:] = start["team_fouls"]
        return period, clock

    def play(self, start: dict | None = None) -> GameState:
        """Play a full game, or (start = live state, see _resume) the rest of one."""
        st, rng = self.st, self.rng
        tip_winner = int(rng.random() < 0.5)
        period, resume_clock = (1, None) if start is None else self._resume(start)
        first = True
        while True:
            st.period = period
            if first and resume_clock is not None:  # mid-period: keep clock, fouls, lineup
                st.clock = resume_clock
                if period > 1:
                    self.coach.period_start(st, self)
            else:
                st.clock = 720.0 if period <= 4 else 300.0
                st.team_fouls[:] = 0
                st.late_fouls[:] = 0
                self.coach.period_start(st, self)
            first = False
            if period in (1, 4):
                off = tip_winner
            elif period in (2, 3):
                off = 1 - tip_winner
            else:  # overtime: new jump ball
                off = int(rng.random() < 0.5)
            while st.clock > 0:
                if self.rec:
                    self.rec.possession_start(off)
                kind = self._possession(off)
                if self.rec:
                    self.rec.possession_end()
                off = 1 - off
                if kind:
                    self._stoppage(kind)
            if self.rec:
                self.rec.period_end()
            if period >= 4 and st.score[0] != st.score[1]:
                break
            period += 1
        return st

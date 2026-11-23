"""Event recorder: turns one simulated game into a replayable, versioned JSON log.

Attach with Engine(..., recorder=GameRecorder(...)). The engine calls the hook methods
below; the recorder only reads engine state and never touches the engine's random
generator. Shot x/y locations are drawn from a separate generator seeded from the game
seed, so a game's outcome is identical with or without recording, and the same seed always
produces the same log. Format: docs/event_log.md (schema_version 1).
"""
from __future__ import annotations

import numpy as np

from nbasim import __version__
from nbasim.data.parse import ZONES
from nbasim.model.player import KINDS

SCHEMA_VERSION = 1
RIM_X, RIM_Y = 25.0, 5.25  # rim center in court feet (origin: baseline, left sideline)


class ShotLocations:
    """Real shot locations per (player, zone) from play-by-play coordinates, with
    league-wide fallbacks per zone. Coordinates in court feet."""

    def __init__(self, events, max_per_player_zone: int = 300, seed: int = 0):
        """events: parsed events table (shot rows carry player_id, zone, x, y)."""
        f = events[(events.event == "fga") & events.player_id.notna()][["player_id", "zone", "x", "y"]].dropna()
        f = f.rename(columns={"player_id": "actor"})
        f = f.assign(cx=RIM_X + f.x / 10.0, cy=RIM_Y + f.y / 10.0)
        f = f[(f.cy < 47) & (f.cx >= 0) & (f.cx <= 50)]  # half court only (no heaves)
        rng = np.random.default_rng(seed)
        self.by_player = {}
        for (pid, zone), g in f.groupby(["actor", "zone"]):
            pts = g[["cx", "cy"]].to_numpy()
            if len(pts) > max_per_player_zone:
                pts = pts[rng.choice(len(pts), max_per_player_zone, replace=False)]
            self.by_player[(int(pid), zone)] = pts
        self.by_zone = {z: g[["cx", "cy"]].to_numpy()[:5000] for z, g in f.groupby("zone")}

    def sample(self, pid: int, zone: str, rng: np.random.Generator) -> tuple[float, float]:
        pts = self.by_player.get((pid, zone))
        if pts is None or len(pts) < 5:
            pts = self.by_zone[zone]
        x, y = pts[rng.integers(len(pts))]
        return round(float(x), 1), round(float(y), 1)


class GameRecorder:
    def __init__(self, seed: int, sim_index: int, game_info: dict, roster: list[dict],
                 shot_locations: ShotLocations | None = None):
        """game_info: {"home": {id, abbr, name, color}, "away": {...}, ...}
        roster: one dict per local player index: {id, name, team ("home"/"away"), position, jersey}"""
        self.seed, self.sim_index = seed, sim_index
        self.game_info, self.roster = game_info, roster
        self.locs = shot_locations
        self.loc_rng = np.random.default_rng([seed, sim_index, 7])  # separate stream: locations only
        self.possessions: list[dict] = []
        self.cur: dict | None = None
        self.pending_decision = None
        self.pending_subs = {0: None, 1: None}
        self.n = 0

    # ---------------------------------------------------------------- helpers
    def attach(self, engine):
        self.eng, self.st, self.gp = engine, engine.st, engine.gp
        self.last_on = [None, None]

    def _pid(self, i):
        return None if i is None else int(self.gp.ids[i])

    def _team(self, t):
        return "home" if t == 0 else "away"

    def _on_floor(self):
        return {self._team(t): [int(self.gp.ids[i]) for i in self.st.on[t]] for t in (0, 1)}

    def _sync_subs(self):
        """Emit substitution events for any lineup change since the last event."""
        for t in (0, 1):
            now = [int(i) for i in self.st.on[t]] if self.st.on[t] is not None else None
            before = self.last_on[t]
            if before is not None and now is not None and set(now) != set(before):
                outs = [i for i in before if i not in now]
                ins = [i for i in now if i not in before]
                probs = self.pending_subs[t]
                for o, i in zip(outs, ins):
                    ev = dict(team=self._team(t), out=self._pid(o), **{"in": self._pid(i)})
                    if probs:
                        ev["p_out"] = probs.get(self._pid(o))
                        ev["stoppage"] = probs.get("_kind")
                    self._emit("substitution", sync=False, **ev)
                self.pending_subs[t] = None
            self.last_on[t] = now

    def _emit(self, etype, sync=True, decision=False, **fields):
        if sync:
            self._sync_subs()
        if self.cur is None:  # event outside a possession (e.g. subs at a period break)
            self.possession_start(None)
        ev = {"i": self.n, "type": etype, **fields,
              "period": int(self.st.period), "clock": round(float(self.st.clock), 1),
              "score": [int(self.st.score[0]), int(self.st.score[1])]}
        if decision and self.pending_decision is not None:
            ev["decision"] = self.pending_decision
            self.pending_decision = None
        self.cur["events"].append(ev)
        self.n += 1

    # ---------------------------------------------------------------- engine hooks
    def possession_start(self, off):
        if self.cur is not None and not self.cur["events"]:
            self.possessions.pop()  # drop empty possession shells
        self._sync_subs_silent_first()
        self.cur = {"n": len(self.possessions) + 1, "offense": None if off is None else self._team(off),
                    "period": int(self.st.period), "clock_start": round(float(self.st.clock), 1),
                    "on_floor": self._on_floor(), "events": []}
        self.possessions.append(self.cur)

    def _sync_subs_silent_first(self):
        if self.last_on == [None, None] and self.st.on[0] is not None:
            self.last_on = [[int(i) for i in self.st.on[t]] for t in (0, 1)]
        elif self.cur is not None:
            self._sync_subs()

    def possession_end(self):
        if self.cur is not None:
            self.cur["clock_end"] = round(float(self.st.clock), 1)
            self.cur["score_end"] = [int(self.st.score[0]), int(self.st.score[1])]
            self.cur = None

    def period_end(self):
        self._emit("end_of_period")
        self.possession_end()

    def decision(self, off, on, probs, actor, kind):
        self.pending_decision = {
            "players": [int(self.gp.ids[i]) for i in on], "actions": KINDS,
            "p": np.round(probs, 4).tolist(), "chosen": [int(self.gp.ids[actor]), KINDS[int(kind)]]}

    def shot(self, actor, off, zone, made, p_make, assist=None, block=None):
        zname = ZONES[zone]
        x, y = self.locs.sample(int(self.gp.ids[actor]), zname, self.loc_rng) if self.locs else (None, None)
        if assist is not None:
            self._emit("pass", **{"from": self._pid(assist), "to": self._pid(actor), "team": self._team(off)})
        self._emit("shot", decision=True, shooter=self._pid(actor), team=self._team(off), zone=zname,
                   shot_type="3PT" if zname in ("corner3", "above3") else "2PT", x=x, y=y, made=bool(made),
                   p_make=round(p_make, 4), assist=self._pid(assist), blocked_by=self._pid(block))

    def free_throw(self, shooter, num, of, made, p):
        team = int(self.gp.team[shooter])
        self._emit("free_throw", shooter=self._pid(shooter), team=self._team(team), num=num, of=of,
                   made=made, p_make=round(p, 4))

    def rebound(self, who, team, offensive, p_oreb):
        self._emit("rebound", player=self._pid(who), team=self._team(team), offensive=offensive,
                   p_offensive=round(p_oreb, 4))

    def turnover(self, who, team, kind, stolen_by=None):
        self._emit("turnover", decision=who is not None, player=self._pid(who), team=self._team(team),
                   kind=kind, stolen_by=self._pid(stolen_by))

    def foul(self, fouler, team, kind, fouled=None, n_ft=None, bonus=None):
        self._emit("foul", decision=kind == "shooting", fouler=self._pid(fouler), team=self._team(team),
                   kind=kind, fouled=self._pid(fouled), free_throws=n_ft,
                   bonus=None if bonus is None else bool(bonus),
                   fouls=int(self.st.box[fouler, -2]))

    def timeout(self, team):
        self._emit("timeout", team=self._team(team))

    def sub_probs(self, team, on, p_out, kind):
        d = {int(self.gp.ids[i]): round(float(p), 4) for i, p in zip(on, p_out)}
        d["_kind"] = kind
        self.pending_subs[team] = d

    # ---------------------------------------------------------------- output
    def to_dict(self) -> dict:
        if self.cur is not None:
            self.possession_end()
        self.possessions = [p for p in self.possessions if p["events"]]
        return {
            "schema_version": SCHEMA_VERSION,
            "engine_version": __version__,
            "seed": self.seed,
            "sim_index": self.sim_index,
            "coordinates": "court feet; origin at baseline/left sideline; rim at (25, 5.25); half court",
            "game": self.game_info,
            "roster": self.roster,
            "possessions": self.possessions,
            "final_score": {"home": int(self.st.score[0]), "away": int(self.st.score[1])},
            "periods": int(self.st.period),
        }

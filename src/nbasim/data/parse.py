"""Turn raw play-by-play + rotation data into clean event and possession tables.

Output for one game:
  events:      one row per meaningful event, with the 10 players on the floor,
               the team on offense, a possession id, and shot zones.
  possessions: one row per possession (who had it, lineups, game state, how it ended).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nbasim import config

REG_PERIOD = 720  # seconds
OT_PERIOD = 300


# ----------------------------------------------------------------------------- time
def period_start(period: int) -> float:
    if period <= 4:
        return (period - 1) * REG_PERIOD
    return 4 * REG_PERIOD + (period - 5) * OT_PERIOD


def period_length(period: int) -> float:
    return REG_PERIOD if period <= 4 else OT_PERIOD


_CLOCK = re.compile(r"PT(\d+)M([\d.]+)S")


def clock_to_seconds(clock: str) -> float:
    m = _CLOCK.match(clock)
    return int(m.group(1)) * 60 + float(m.group(2)) if m else 0.0


# ----------------------------------------------------------------------------- shot zones
ZONES = ["rim", "paint", "mid", "corner3", "above3"]


def shot_zone(x: float, y: float, dist: float, shot_value: int) -> str:
    """Zone from court coordinates (tenths of feet, hoop at origin)."""
    if shot_value == 3:
        # Corner three: along the baseline, beyond 22 ft horizontally.
        return "corner3" if (abs(x) >= 220 and y <= 92.5) else "above3"
    if dist <= 4:
        return "rim"
    # Paint: 16 ft wide lane, 19 ft from baseline (hoop is 5.25 ft from baseline).
    if abs(x) <= 80 and y <= 137.5:
        return "paint"
    return "mid"


# ----------------------------------------------------------------------------- parsing
_SUFFIX = re.compile(r"\s+(jr\.?|sr\.?|ii|iii|iv|v)$")


def _strip_accents(s: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def _norm(name) -> str:
    """Lowercase, no accents, strip suffixes like Jr./III so 'Butler III' == 'Butler'."""
    s = _strip_accents(str(name or "")).strip().lower()
    return _SUFFIX.sub("", s).strip()


_AST = re.compile(r"\(([^()]+?) \d+ AST\)")
_SUB = re.compile(r"SUB: (.+?) FOR (.+)$")


@dataclass
class GameData:
    events: pd.DataFrame
    possessions: pd.DataFrame
    warnings: list[str]


def load_raw(season: str, game_id: str):
    d = config.RAW_DIR / season
    return (
        pd.read_parquet(d / "pbp" / f"{game_id}.parquet"),
        pd.read_parquet(d / "rotation" / f"{game_id}.parquet"),
        pd.read_parquet(d / "box" / f"{game_id}.parquet"),
    )


def parse_game(pbp: pd.DataFrame, rot: pd.DataFrame, box: pd.DataFrame) -> GameData:
    warnings: list[str] = []
    game_id = pbp["gameId"].iloc[0]
    home_id = int(box["homeTeamId"].iloc[0])
    away_id = int(box["awayTeamId"].iloc[0])
    team_ids = {home_id, away_id}

    # Player lookups.
    player_team = {int(r.PERSON_ID): int(r.TEAM_ID) for r in rot.itertuples()}
    for r in box.itertuples():
        player_team.setdefault(int(r.personId), int(r.teamId))
    names: dict[int, tuple[str, str]] = {}  # pid -> (first, last), normalized
    raw_last: dict[int, str] = {}  # pid -> last name exactly as written ('Williams III')
    for r in rot.itertuples():
        names[int(r.PERSON_ID)] = (_norm(r.PLAYER_FIRST), _norm(r.PLAYER_LAST))
        raw_last[int(r.PERSON_ID)] = _strip_accents(str(r.PLAYER_LAST)).strip().lower()
    for r in box.itertuples():
        names.setdefault(int(r.personId), (_norm(r.firstName), _norm(r.familyName)))
        raw_last.setdefault(int(r.personId), _strip_accents(str(r.familyName)).strip().lower())

    stints = rot.assign(
        pid=rot["PERSON_ID"].astype(int),
        tid=rot["TEAM_ID"].astype(int),
        t_in=rot["IN_TIME_REAL"] / 10.0,
        t_out=rot["OUT_TIME_REAL"] / 10.0,
    )[["pid", "tid", "t_in", "t_out"]]

    # Names as the play-by-play itself writes them (handles mid-season name changes).
    pbp_last: dict[int, set[str]] = {}
    for pid_, nm in zip(pbp["personId"], pbp["playerName"]):
        if pid_ and nm:
            pbp_last.setdefault(int(pid_), set()).add(str(nm).strip().lower())

    def starters_at(t: float, tid: int) -> set[int]:
        s = stints[(stints.tid == tid) & (stints.t_in <= t + 0.5) & (stints.t_out > t + 0.5)]
        return set(s.pid)

    def pbp_starters(period: int, tid: int, known: set[int]) -> set[int]:
        """Fallback when rotation data is incomplete: anyone who appears in the period's
        play-by-play (or is subbed out) before being subbed in must have started it."""
        found, subbed_in = set(known), set()
        roster = [q for q, t in player_team.items() if t == tid]
        for r in pbp[pbp.period == period].itertuples(index=False):
            if len(found) >= 5:
                break
            if team_of(r) != tid or not r.personId or int(r.personId) in team_ids:
                continue
            q = int(r.personId)
            if r.actionType == "Substitution":
                m = _SUB.match(r.description or "")
                if q not in subbed_in:
                    found.add(q)
                if m:
                    subbed_in.update(match_name(m.group(1), roster))
            elif q not in subbed_in and player_team.get(q) == tid:
                found.add(q)
        return found

    def match_name(name: str, candidates) -> list[int]:
        """Match a PBP name ('Butler', 'G. Antetokounmpo', 'Je. Green') to player ids."""
        name = name.strip()
        prefix = None
        m = re.match(r"^([A-Za-z]{1,3})\. (.+)$", name)
        if m:
            prefix, name = m.group(1).lower(), m.group(2)
        # Exact spelling first ('Williams III' vs 'Williams'), then suffix-insensitive.
        name = _strip_accents(name)
        hits = [p for p in candidates if raw_last.get(p) == name.lower()]
        if prefix:
            hits = [p for p in hits if names[p][0].startswith(prefix)]
        if len(hits) == 1:
            return hits
        if len(hits) > 1 and not prefix:
            # 'Williams' when a 'Williams III' also exists: prefer players without a suffix.
            plain = [p for p in hits if raw_last[p] == names[p][1]]
            if len(plain) == 1:
                return plain
        last = _norm(name)
        hits = [p for p in candidates if p in names and names[p][1] == last]
        if len(hits) > 1 and not prefix:
            plain = [p for p in hits if raw_last[p] == name.lower()]
            if plain:
                hits = plain
        if prefix:
            hits = [p for p in hits if names[p][0].startswith(prefix)]
        if not hits and not prefix:
            hits = [p for p in candidates if name.lower() in pbp_last.get(p, ())]
        return hits

    def find_by_name(name: str, candidates) -> int | None:
        hits = match_name(name, candidates)
        return hits[0] if len(hits) == 1 else None

    def team_of(row) -> int | None:
        tid = int(row.teamId) if row.teamId else 0
        if tid in team_ids:
            return tid
        if int(row.personId) in team_ids:  # team rebounds/turnovers store team in personId
            return int(row.personId)
        return None

    pbp = pbp.copy()
    pbp["period"] = pbp["period"].astype(int)
    pbp["t"] = [
        period_start(p) + period_length(p) - clock_to_seconds(c) for p, c in zip(pbp["period"], pbp["clock"])
    ]
    # Scores are only filled on scoring rows.
    for col in ("scoreHome", "scoreAway"):
        pbp[col] = pd.to_numeric(pbp[col].replace("", np.nan)).ffill().fillna(0).astype(int)

    on_floor: dict[int, set[int]] = {home_id: set(), away_id: set()}
    rows = []
    for r in pbp.itertuples(index=False):
        at, st = r.actionType, r.subType
        tid = team_of(r)
        pid = int(r.personId) if r.personId and int(r.personId) not in team_ids else None

        if at == "period" and st == "start":
            ps = period_start(r.period)
            for team in (home_id, away_id):
                on_floor[team] = starters_at(ps, team)
                if len(on_floor[team]) < 5:
                    on_floor[team] = pbp_starters(r.period, team, on_floor[team])
                if len(on_floor[team]) != 5:
                    warnings.append(f"P{r.period} team {team}: {len(on_floor[team])} starters")
            continue

        if at == "Substitution":
            out_pid = pid
            m = _SUB.match(r.description or "")
            team = tid
            if team is None or m is None:
                warnings.append(f"bad sub row: {r.description}")
                continue
            on_floor[team].discard(out_pid)
            # Incoming player: match by name among the team's bench players; break ties
            # (or fill gaps) with rotation stints that start at this moment.
            bench = [p for p, t in player_team.items() if t == team and p not in on_floor[team]]
            near = stints[(stints.tid == team) & ((stints.t_in - r.t).abs() <= 3)]
            near = [p for p in dict.fromkeys(near.pid) if p not in on_floor[team]]
            hits = match_name(m.group(1), bench)
            if len(hits) > 1:
                hits = [p for p in hits if p in near] or hits
            if not hits and near:
                # Name didn't match (e.g. a mid-season name change): use the stint that
                # starts closest to this moment, if it's unambiguous.
                st_near = stints[(stints.tid == team) & stints.pid.isin(near)].copy()
                st_near["gap"] = (st_near.t_in - r.t).abs()
                best = list(st_near[st_near.gap == st_near.gap.min()].pid.unique())
                if len(best) > 1:
                    # Drop players who are named by another sub at the same moment.
                    others = pbp[(pbp.actionType == "Substitution") & ((pbp.t - r.t).abs() < 0.5)
                                 & (pbp.description != r.description)].description
                    named = {q for d in others for mm in [_SUB.match(d or "")] if mm
                             for q in match_name(mm.group(1), best)}
                    best = [q for q in best if q not in named]
                hits = best if len(best) == 1 else []
            in_pid = hits[0] if len(hits) == 1 else None
            if in_pid is None:
                warnings.append(f"could not resolve sub: {r.description}")
            else:
                on_floor[team].add(in_pid)
            continue

        # Categorize the event.
        ev = None
        made = None
        if at in ("Made Shot", "Missed Shot"):
            ev, made = "fga", at == "Made Shot"
        elif at == "Free Throw":
            ev, made = "fta", not (r.description or "").startswith("MISS")
        elif at == "Rebound":
            ev = "reb"
        elif at == "Turnover":
            ev = "tov"
        elif at == "Foul":
            ev = "foul"
        elif at == "Timeout":
            ev = "timeout"
        elif at == "Jump Ball":
            ev = "jump"
        elif at == "Violation":
            ev = "violation"
        elif at == "" and "STEAL" in (r.description or ""):
            ev = "steal"
        elif at == "" and "BLOCK" in (r.description or ""):
            ev = "block"
        elif at == "period" and st == "end":
            ev = "period_end"
        if ev is None:
            continue

        row = dict(
            game_id=game_id,
            action_number=int(r.actionNumber),
            period=r.period,
            t=r.t,
            clock=period_start(r.period) + period_length(r.period) - r.t,
            event=ev,
            subtype=st,
            team_id=tid,
            player_id=pid,
            made=made,
            home_score=r.scoreHome,
            away_score=r.scoreAway,
            home_on=tuple(sorted(on_floor[home_id])),
            away_on=tuple(sorted(on_floor[away_id])),
        )
        if ev == "fga":
            sv = int(r.shotValue)
            row.update(
                shot_value=sv,
                x=float(r.xLegacy),
                y=float(r.yLegacy),
                dist=float(r.shotDistance),
                zone=shot_zone(float(r.xLegacy), float(r.yLegacy), float(r.shotDistance), sv),
            )
            if made:
                m = _AST.search(r.description or "")
                if m and tid is not None:
                    ast = find_by_name(m.group(1), on_floor[tid] - {pid})
                    if ast is None:
                        warnings.append(f"unresolved assist: {r.description}")
                    row["assist_id"] = ast
        if ev == "fta":
            mm = re.search(r"(\d) of (\d)", st or "")
            row["ft_num"], row["ft_of"] = (int(mm.group(1)), int(mm.group(2))) if mm else (1, 1)
            row["technical"] = "Technical" in (st or "")
        rows.append(row)

    ev = pd.DataFrame(rows)
    for col in ("assist_id", "shot_value", "x", "y", "dist", "zone", "ft_num", "ft_of", "technical"):
        if col not in ev:
            ev[col] = pd.NA  # e.g. a game with no assisted baskets
    ev = _attach_steals_blocks(ev)
    ev = _assign_rebound_type(ev)
    ev = _assign_possessions(ev, home_id, away_id)
    poss = _build_possessions(ev, home_id, away_id)
    ev["home_id"], ev["away_id"] = home_id, away_id
    return GameData(ev, poss, warnings)


def _attach_steals_blocks(ev: pd.DataFrame) -> pd.DataFrame:
    """Steal/block rows are separate in the raw data; attach them to the turnover/shot."""
    ev = ev.copy()
    ev["steal_id"] = pd.NA
    ev["block_id"] = pd.NA
    drop = []
    for i in ev.index[ev.event.isin(["steal", "block"])]:
        target = "tov" if ev.at[i, "event"] == "steal" else "fga"
        # Look back a few rows for the matching event at the same time.
        for j in range(i - 1, max(i - 4, -1), -1):
            if j in ev.index and ev.at[j, "event"] == target and abs(ev.at[j, "t"] - ev.at[i, "t"]) < 1:
                ev.at[j, "steal_id" if target == "tov" else "block_id"] = ev.at[i, "player_id"]
                break
        drop.append(i)
    return ev.drop(index=drop).reset_index(drop=True)


def _assign_rebound_type(ev: pd.DataFrame) -> pd.DataFrame:
    """Mark each rebound offensive/defensive by comparing with the last missed shot."""
    ev = ev.copy()
    ev["oreb"] = pd.NA
    last_shot_team = None
    for i, r in ev.iterrows():
        if r.event in ("fga", "fta") and r.made is False:
            last_shot_team = r.team_id
        elif r.event == "reb":
            if last_shot_team is not None and r.team_id is not None:
                ev.at[i, "oreb"] = bool(r.team_id == last_shot_team)
            last_shot_team = None
    return ev


# Events that tell us which team has the ball.
_OFFENSE_EVENTS = {"fga", "fta", "tov"}


def _assign_possessions(ev: pd.DataFrame, home_id: int, away_id: int) -> pd.DataFrame:
    """A possession = a run of offense by one team. A defensive rebound starts a new one."""
    ev = ev.copy()
    off = []
    cur = None
    cur_period = None
    for r in ev.itertuples():
        if r.period != cur_period:
            cur, cur_period = None, r.period
        if r.event in _OFFENSE_EVENTS and r.team_id is not None and not (r.event == "fta" and r.technical):
            cur = r.team_id
        elif r.event == "reb" and r.team_id is not None:
            cur = r.team_id
        off.append(cur)
    ev["off_team"] = off
    # Backfill events before the first offensive event of a period (e.g., jump ball).
    ev["off_team"] = ev.groupby("period")["off_team"].transform(lambda s: s.bfill())

    new = (ev["off_team"] != ev["off_team"].shift()) | (ev["period"] != ev["period"].shift())
    ev["poss_id"] = new.cumsum() - 1
    return ev


def _build_possessions(ev: pd.DataFrame, home_id: int, away_id: int) -> pd.DataFrame:
    out = []
    for pid, g in ev.groupby("poss_id"):
        off = g["off_team"].iloc[0]
        if pd.isna(off):
            continue
        first, last = g.iloc[0], g.iloc[-1]
        prev = ev[ev.poss_id < pid].tail(1)
        h0 = int(prev.home_score.iloc[0]) if len(prev) else 0
        a0 = int(prev.away_score.iloc[0]) if len(prev) else 0
        off_is_home = off == home_id
        dh, da = last.home_score - h0, last.away_score - a0
        pts, def_pts = (dh, da) if off_is_home else (da, dh)  # def_pts: technical FTs etc.

        # How did it end? Use the last offense-defining event.
        defining = g[g.event.isin(["fga", "fta", "tov"])]
        end = "none"
        if len(defining):
            e = defining.iloc[-1]
            if e.event == "tov":
                end = "tov"
            elif e.event == "fga":
                end = "made_fg" if e.made else "missed_fg"
            else:
                end = "ft"
        out.append(
            dict(
                game_id=first.game_id,
                poss_id=pid,
                period=first.period,
                t_start=first.t,
                t_end=last.t,
                off_team=int(off),
                def_team=int(away_id if off_is_home else home_id),
                off_on=first.home_on if off_is_home else first.away_on,
                def_on=first.away_on if off_is_home else first.home_on,
                margin_start=(h0 - a0) if off_is_home else (a0 - h0),
                points=int(pts),
                def_points=int(def_pts),
                n_fga=int((g.event == "fga").sum()),
                n_oreb=int((g.oreb == True).sum()),  # noqa: E712
                end=end,
            )
        )
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- validation
def box_from_events(ev: pd.DataFrame) -> pd.DataFrame:
    """Rebuild player box-score totals from parsed events (used to check the parser)."""
    stats: dict[int, dict[str, float]] = {}

    def add(pid, k, v=1):
        if pid is None or pd.isna(pid):
            return
        stats.setdefault(int(pid), {}).setdefault(k, 0)
        stats[int(pid)][k] += v

    for r in ev.itertuples():
        if r.event == "fga":
            add(r.player_id, "fga")
            if r.made:
                add(r.player_id, "pts", r.shot_value)
                add(r.player_id, "fgm")
                if r.shot_value == 3:
                    add(r.player_id, "fg3m")
            add(r.assist_id, "ast")
            add(r.block_id, "blk")
        elif r.event == "fta" and r.made:
            add(r.player_id, "pts")
        elif r.event == "reb":
            add(r.player_id, "reb")
        elif r.event == "tov":
            add(r.player_id, "tov")
            add(r.steal_id, "stl")
    df = pd.DataFrame.from_dict(stats, orient="index").fillna(0).astype(int)
    df.index.name = "player_id"
    return df


def minutes_from_events(ev: pd.DataFrame) -> pd.Series:
    """Seconds on floor per player, from the lineups attached to each event."""
    secs: dict[int, float] = {}
    for _, g in ev.groupby("period"):
        g = g.sort_values(["t", "action_number"])
        dt = g["t"].shift(-1, fill_value=g["t"].iloc[-1]) - g["t"]
        for d, h, a in zip(dt, g.home_on, g.away_on):
            for p in (*h, *a):
                secs[p] = secs.get(p, 0) + d
    return pd.Series(secs) / 60

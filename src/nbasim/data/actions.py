"""Build modeling tables from parsed events.

actions:  one row per offensive decision that uses up a "try" in a possession:
          a field goal attempt (by zone), a turnover, or a free-throw trip.
          Includes who did it, the outcome, and the game state at that moment.
rebounds: one row per live-ball rebound chance after a missed shot.
fouls:    one row per personal foul, with the fouler's running foul count.
"""
from __future__ import annotations

import pandas as pd

# Foul types that count toward the team-foul limit (the bonus).
TEAM_FOUL_TYPES = {
    "Personal", "Shooting", "Loose Ball", "Personal Take", "Away From Play",
    "Flagrant Type 1", "Flagrant Type 2", "Clear Path", "Double Personal", "Transition Take",
}
# Foul types that count as a player's personal foul (for foul-outs).
PERSONAL_FOUL_TYPES = TEAM_FOUL_TYPES | {"Offensive", "Offensive Charge"}


def game_seconds_left(period: int, clock: float) -> float:
    """Seconds left in regulation (or in the current OT period once in OT)."""
    return (4 - period) * 720 + clock if period <= 4 else clock


def build_tables(ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    actions, rebounds, fouls = [], [], []
    for _, g in ev.groupby("game_id", sort=False):
        a, r, f = _game_tables(g.reset_index(drop=True))
        actions += a
        rebounds += r
        fouls += f
    return pd.DataFrame(actions), pd.DataFrame(rebounds), pd.DataFrame(fouls)


def _game_tables(g: pd.DataFrame):
    home, away = int(g.home_id.iloc[0]), int(g.away_id.iloc[0])
    actions, rebounds, fouls = [], [], []
    team_fouls = {home: 0, away: 0}
    player_fouls: dict[int, int] = {}
    cur_period = None
    used_ft = set()  # FT rows already attached to an and-1
    last_miss = None  # (row index, zone or 'ft') of the last live-ball miss
    last_foul = (None, None, None)  # (t, fouling team, subtype)
    n = len(g)

    def state(row, off):
        is_home = off == home
        margin = row.home_score - row.away_score
        return dict(
            game_id=row.game_id,
            period=int(row.period),
            clock=float(row.clock),
            secs_left=game_seconds_left(int(row.period), float(row.clock)),
            t=float(row.t),
            poss_id=int(row.poss_id),
            off_team=int(off),
            off_home=bool(is_home),
            def_team=away if is_home else home,
            off_on=list(row.home_on if is_home else row.away_on),
            def_on=list(row.away_on if is_home else row.home_on),
            margin=int(margin if is_home else -margin),
            def_team_fouls=team_fouls[away if is_home else home],
        )

    for i in range(n):
        row = g.iloc[i]
        if row.period != cur_period:
            cur_period = row.period
            team_fouls = {home: 0, away: 0}
            last_miss = None

        e = row.event
        if e == "foul":
            if row.subtype in TEAM_FOUL_TYPES and row.team_id in team_fouls:
                team_fouls[int(row.team_id)] += 1
            if row.team_id in team_fouls:
                last_foul = (float(row.t), int(row.team_id), row.subtype)
            if row.subtype in PERSONAL_FOUL_TYPES and pd.notna(row.player_id) and row.team_id in team_fouls:
                pid = int(row.player_id)
                offensive = row.subtype in ("Offensive", "Offensive Charge")
                fouler_team = int(row.team_id)
                off = fouler_team if offensive else (away if fouler_team == home else home)
                f = state(row, off)
                # state() already counted this foul; store the count before it.
                f.update(player_id=pid, team_id=fouler_team, subtype=row.subtype,
                         foul_num=player_fouls.get(pid, 0) + 1, offensive=offensive)
                player_fouls[pid] = f["foul_num"]
                fouls.append(f)
            continue

        if e == "fga" and pd.notna(row.off_team):
            a = state(row, row.off_team)
            a.update(kind="fga", zone=row.zone, actor=_int(row.player_id), made=bool(row.made),
                     shot_value=int(row.shot_value), dist=float(row.dist),
                     assist_id=_int(row.assist_id), block_id=_int(row.block_id))
            # And-one: a single free throw by the same shooter at the same moment.
            if row.made:
                for j in range(i + 1, min(i + 8, n)):
                    r2 = g.iloc[j]
                    if (r2.event == "fta" and r2.player_id == row.player_id and r2.ft_of == 1
                            and abs(r2.t - row.t) < 1 and not r2.technical):
                        a.update(and1=True, and1_made=bool(r2.made))
                        used_ft.add(j)
                        break
            actions.append(a)
            last_miss = None if row.made else (i, row.zone)
            continue

        if e == "tov" and pd.notna(row.off_team):
            a = state(row, row.off_team)
            a.update(kind="tov", zone=None, actor=_int(row.player_id), made=None,
                     tov_type=row.subtype, steal_id=_int(row.steal_id))
            actions.append(a)
            last_miss = None
            continue

        if e == "fta":
            if row.technical:
                continue
            if row.ft_num == 1 and i not in used_ft:
                # A new free-throw trip. Count the makes across the whole trip.
                trip = [row]
                for j in range(i + 1, min(i + 12, n)):
                    r2 = g.iloc[j]
                    if r2.event == "fta" and r2.player_id == row.player_id and not r2.technical:
                        trip.append(r2)
                        if r2.ft_num == r2.ft_of:
                            break
                a = state(row, row.team_id)
                ft, ftm, fst = last_foul
                foul_type = fst if (ft is not None and abs(ft - row.t) < 1 and ftm != row.team_id) else None
                a.update(kind="ft_trip", zone=None, actor=_int(row.player_id), made=None,
                         ft_of=int(row.ft_of), ft_made=int(sum(bool(t.made) for t in trip)),
                         foul_type=foul_type, shooting=foul_type == "Shooting" or int(row.ft_of) == 3)
                actions.append(a)
            # Only a miss on the last free throw is a live rebound.
            last_miss = (i, "ft") if (not row.made and row.ft_num == row.ft_of) else None
            continue

        if e == "reb" and last_miss is not None:
            mi, zone = last_miss
            shot = g.iloc[mi]
            shooting_team = int(shot.team_id)
            r = state(shot, shooting_team)
            r.update(shot_zone=zone, rebounder=_int(row.player_id),
                     reb_team=_int(row.team_id), oreb=bool(row.team_id == shooting_team))
            rebounds.append(r)
            last_miss = None
    return actions, rebounds, fouls


def _int(x):
    return None if x is None or pd.isna(x) else int(x)

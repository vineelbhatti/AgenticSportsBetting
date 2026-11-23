"""Head coach per team-season, so the coach agent can learn per-coach tendencies.

Uses the team roster endpoint's coaching staff. Limitation: it lists one head coach per
team-season, so after a mid-season firing all of that season's games are credited to the
listed coach.
"""
from __future__ import annotations

import pandas as pd
from nba_api.stats.endpoints import commonteamroster
from nba_api.stats.static import teams as static_teams

from nbasim import config
from nbasim.data.fetch import _call


def head_coaches(season: str, refresh: bool = False) -> pd.DataFrame:
    """team_id, coach_id, coach_name for every team in a season (cached)."""
    path = config.RAW_DIR / season / "coaches.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    rows = []
    for t in static_teams.get_teams():
        staff = _call(commonteamroster.CommonTeamRoster, team_id=t["id"], season=season).get_data_frames()[1]
        hc = staff[staff.COACH_TYPE == "Head Coach"]
        if len(hc):
            rows.append(dict(team_id=int(t["id"]), coach_id=int(hc.COACH_ID.iloc[0]),
                             coach_name=hc.COACH_NAME.iloc[0]))
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def coach_map(seasons: list[str], games: pd.DataFrame) -> dict:
    """(game_id, team_id) -> coach_id for all games in `games` (needs a season column)."""
    by_season = {s: head_coaches(s).set_index("team_id").coach_id.to_dict() for s in seasons}
    out = {}
    for g in games.itertuples():
        hc = by_season.get(g.season, {})
        for t in (g.home_id, g.away_id):
            if pd.notna(t) and int(t) in hc:
                out[(g.game_id, int(t))] = hc[int(t)]
    return out


def team_rosters(season: str, refresh: bool = False) -> pd.DataFrame:
    """player_id, team_id, name, jersey, position for a season (cached). For display only."""
    path = config.RAW_DIR / season / "rosters.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    rows = []
    for t in static_teams.get_teams():
        r = _call(commonteamroster.CommonTeamRoster, team_id=t["id"], season=season).get_data_frames()[0]
        rows.append(pd.DataFrame({"player_id": r.PLAYER_ID.astype(int), "team_id": int(t["id"]),
                                  "name": r.PLAYER, "jersey": r.NUM.astype(str), "position": r.POSITION}))
    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(path, index=False)
    return df

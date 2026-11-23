"""Turn simulated box scores into readable summaries, and query probabilities."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nbasim import config

PROP_STATS = ["pts", "reb", "ast", "fg3m", "stl", "blk", "tov", "min"]


def player_directory(seasons: list[str]) -> pd.DataFrame:
    """player_id -> name, team_id, team abbreviation (latest seen)."""
    rows = []
    for s in seasons:
        for p in sorted((config.RAW_DIR / s / "box").glob("*.parquet"))[-400:]:
            rows.append(pd.read_parquet(p, columns=["personId", "firstName", "familyName", "teamId", "teamTricode"]))
    d = pd.concat(rows).drop_duplicates("personId", keep="last")
    d["name"] = d.firstName + " " + d.familyName
    return d.rename(columns={"personId": "player_id", "teamId": "team_id", "teamTricode": "team"}).set_index(
        "player_id")[["name", "team_id", "team"]]


def team_summary(teams: pd.DataFrame) -> pd.Series:
    margin = teams.home - teams.away
    total = teams.home + teams.away
    return pd.Series({
        "home win %": (margin > 0).mean() * 100,
        "mean margin (home)": margin.mean(),
        "margin p10/p50/p90": tuple(np.percentile(margin, [10, 50, 90]).round(1)),
        "mean total": total.mean(),
        "total p10/p50/p90": tuple(np.percentile(total, [10, 50, 90]).round(1)),
        "overtime %": (teams.periods > 4).mean() * 100,
    })


def player_summary(box: pd.DataFrame, names: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean and 10th/50th/90th percentiles per player for the main prop stats."""
    g = box.groupby("player_id")
    out = pd.DataFrame({"team": g.team.first().map({0: "home", 1: "away"})})
    for s in PROP_STATS:
        out[s] = g[s].mean().round(1 if s != "min" else 1)
    for s in ["pts", "reb", "ast", "fg3m"]:
        q = g[s].quantile([0.1, 0.5, 0.9]).unstack()
        out[f"{s} p10-p90"] = q[0.1].astype(int).astype(str) + "-" + q[0.9].astype(int).astype(str)
    if names is not None:
        out.insert(0, "name", [names.name.get(p, str(p)) for p in out.index])
    return out.sort_values(["team", "min"], ascending=[True, False])


def prob(box: pd.DataFrame, *conds) -> float:
    """P(all conditions hold) across sims.

    prob(box, (pid, "pts", ">", 27.5))                                  single prop
    prob(box, (pid, "pts", ">", 27.5), (pid2, "reb", ">", 9.5))         same-game parlay
    Use player_id "home"/"away" with stat "score", or "total"/"margin" with stat None.
    """
    sims = box.sim.unique()
    ok = pd.Series(True, index=sims)
    for who, stat, op, line in conds:
        s = box[box.player_id == who].set_index("sim")[stat].reindex(sims, fill_value=0)
        hit = s > line if op == ">" else s < line
        ok &= hit
    return float(ok.mean())

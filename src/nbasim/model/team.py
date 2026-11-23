"""Team-level and foul models.

pace:   how long each "try" takes, by situation (new possession vs. after an
        offensive rebound), with shrunk offense and defense pace factors per team.
fouls:  how often the defense commits a non-shooting foul during a try, and which
        defender commits fouls (shooting and non-shooting).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nbasim.model.fitting import mm_choice_weights


@dataclass
class TeamModel:
    # Try durations (seconds): empirical samples by situation, plus team multipliers.
    dur_new: np.ndarray           # first try of a possession
    dur_second: np.ndarray        # try after an offensive rebound
    pace_off: dict                # team_id -> multiplier on duration when on offense
    pace_def: dict                # team_id -> multiplier when on defense
    # Fouls
    nsf_rate: float               # non-shooting defensive fouls per try (excl. take fouls)
    fouler_players: dict          # player_id -> weight for committing defensive fouls
    off_foul_share: float         # share of turnovers that are offensive fouls
    meta: dict = field(default_factory=dict)


def fit_team_model(actions: pd.DataFrame, fouls: pd.DataFrame, strength: float = 400.0) -> TeamModel:
    a = actions.sort_values(["game_id", "period", "t"]).copy()
    prev_t = a.groupby(["game_id", "period"]).t.shift()
    period_start = np.where(a.period <= 4, (a.period - 1) * 720, 2880 + (a.period - 5) * 300)
    a["dt"] = a.t - prev_t.fillna(pd.Series(period_start, index=a.index))
    prev_poss = a.groupby(["game_id", "period"]).poss_id.shift()
    a["second"] = (prev_poss == a.poss_id)
    full = a[(a.dt >= 0)]
    # FT trips right after a foul on a made shot etc. have ~0 duration; keep everything
    # in a sane range so one odd row doesn't distort pace.
    a = a[(a.dt >= 0) & (a.dt <= 35)]
    # Drop end-of-period possessions (teams play for the last shot) from pace estimates.
    a = a[a.clock > 30]

    dur_new = a.loc[~a.second, "dt"].to_numpy()
    dur_second = a.loc[a.second, "dt"].to_numpy()
    # Filtering above skews the samples; rescale so total simulated time per try
    # matches the real total.
    implied = (~full.second).sum() * dur_new.mean() + full.second.sum() * dur_second.mean()
    scale = full.dt.sum() / implied
    dur_new, dur_second = dur_new * scale, dur_second * scale

    a["w"] = a["w"] if "w" in a else 1.0
    a["wdt"] = a.dt * a.w

    def factors(col):
        g = a[~a.second].groupby(col)[["wdt", "w"]].sum().rename(columns={"wdt": "sum", "w": "count"})
        league = dur_new.mean()
        # Shrink: pseudo-observations at league pace.
        f = (g["sum"] + strength * league) / ((g["count"] + strength) * league)
        return f.to_dict()

    pace_off = factors("off_team")
    pace_def = factors("def_team")

    d = fouls[~fouls.offensive]
    nsf = d[d.subtype != "Shooting"]
    nsf_rate = len(nsf) / max(len(actions), 1)

    # Who commits defensive fouls: choice among the 5 defenders on the floor.
    d = d[d.def_on.map(len).eq(5)]
    ids = sorted({p for lu in d.def_on for p in lu})
    lk = {p: i for i, p in enumerate(ids)}
    opts = np.array([[lk[p] for p in lu] for lu in d.def_on])
    chosen = np.array([lk.get(p, -1) for p in d.player_id])
    ok = (chosen >= 0) & (chosen[:, None] == opts).any(axis=1)
    w, _, _ = mm_choice_weights(chosen[ok], opts[ok], len(ids), prior_shape=4.0)

    tov = actions[actions.kind == "tov"]
    off_foul_share = float(tov.tov_type.isin(["Offensive Foul Turnover"]).mean()) if len(tov) else 0.12

    return TeamModel(
        dur_new=dur_new, dur_second=dur_second, pace_off=pace_off, pace_def=pace_def,
        nsf_rate=nsf_rate, fouler_players=dict(zip(ids, w)), off_foul_share=off_foul_share,
        meta={"duration_scale": float(scale)},
    )

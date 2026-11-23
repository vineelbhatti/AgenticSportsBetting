"""Per-game parameters: pull the players in one matchup out of the fitted models.

`GameParams.draw(rng)` returns one plausible version of every player's tendencies
(parameter uncertainty), so each simulated game uses its own draw.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from nbasim.model.player import PlayerModel
from nbasim.model.team import TeamModel


@dataclass
class GameParams:
    ids: np.ndarray            # local index -> player id (home roster, then away roster)
    team: np.ndarray           # local index -> 0 (home) or 1 (away)
    usage: np.ndarray
    mix: np.ndarray            # (n, K)
    shoot: np.ndarray          # (n, 5) log-odds adj
    rim_def: np.ndarray        # (n, 3)
    ft: np.ndarray
    ast_rate: np.ndarray       # (n, 5)
    passer: np.ndarray
    blocker: np.ndarray
    stealer: np.ndarray
    oreb_off: np.ndarray
    oreb_def: np.ndarray
    reb_off_w: np.ndarray
    reb_def_w: np.ndarray
    fouler: np.ndarray
    pair_ast: np.ndarray       # (n, n) multiplier on passer weight: [passer, shooter]
    # league / team constants
    zone_base: np.ndarray
    and1: np.ndarray
    block_base: np.ndarray
    steal_base: float
    oreb_base: np.ndarray
    team_reb_share: tuple
    team_tov_rate: float
    p_three_ft: float
    nsf_rate: float
    off_foul_share: float
    dur_new: np.ndarray
    dur_second: np.ndarray
    pace: np.ndarray           # (2,) duration multiplier when each team is on offense
    home_adv: float            # log-odds bump on home shots
    shot_ctx: np.ndarray       # (2,) extra log-odds on each team's shots (rest / back-to-backs)
    lead_coef: float           # log-odds per 10 points of offense lead (score effects)
    team_def: np.ndarray       # (2, 3) log-odds on shots allowed by each team's defense, by zone group
    team_mix_def: np.ndarray   # (2, K) multiplier on the opponent's decision mix
    known: np.ndarray          # whether each player had data
    # posteriors for drawing
    _post: dict

    @classmethod
    def build(cls, pm: PlayerModel, tm: TeamModel, home_ids, away_ids, home_team, away_team,
              home_adv: float | None = None, neutral: bool = False,
              b2b: tuple[bool, bool] = (False, False)) -> "GameParams":
        ids = np.array(list(home_ids) + list(away_ids))
        team = np.array([0] * len(home_ids) + [1] * len(away_ids))
        ix = pm.idx(ids)
        known = ix >= 0
        safe = np.where(known, ix, 0)

        def take(arr, default):
            out = np.array(arr[safe], dtype=float)
            out[~known] = default
            return out

        league_mix = pm.mix_post.sum(0) / pm.mix_post.sum()
        mix = take(pm.mix, 0)
        mix[~known] = league_mix
        Z = len(pm.zone_base)
        post = dict(
            usage=(take(pm.usage_post[0], 3.0), take(pm.usage_post[1], 3.0)),
            mix=np.where(known[:, None], pm.mix_post[safe], 40 * league_mix),
            shoot_sd=np.where(known[:, None], pm.shoot_sd[safe], 0.3),
            rim_def_sd=np.where(known[:, None], pm.rim_def_sd[safe], 0.05),
            ft=(take(pm.ft_post[0], 23), take(pm.ft_post[1], 7)),
            passer=(take(pm.passer_post[0], 3.0), take(pm.passer_post[1], 3.0)),
            blocker=(take(pm.blocker_post[0], 30), take(pm.blocker_post[1], 30)),
            stealer=(take(pm.stealer_post[0], 30), take(pm.stealer_post[1], 30)),
            reb_off=(take(pm.reb_off_post[0], 3.0), take(pm.reb_off_post[1], 3.0)),
            reb_def=(take(pm.reb_def_post[0], 3.0), take(pm.reb_def_post[1], 3.0)),
            oreb_sd=(take(pm.oreb_sd[0], 0.05), take(pm.oreb_sd[1], 0.05)),
        )
        fouler = np.array([tm.fouler_players.get(int(p), 1.0) for p in ids])
        return cls(
            ids=ids, team=team,
            usage=take(pm.usage, 1.0), mix=mix,
            shoot=np.where(known[:, None], pm.shoot[safe], 0.0),
            rim_def=np.where(known[:, None], pm.rim_def[safe], 0.0),
            ft=take(pm.ft, pm.ft[pm.ft > 0].mean()),
            ast_rate=np.where(known[:, None], pm.ast_rate[safe], pm.ast_rate.mean(0)),
            passer=take(pm.passer, 1.0), blocker=take(pm.blocker, 1.0), stealer=take(pm.stealer, 1.0),
            oreb_off=take(pm.oreb_off, 0.0), oreb_def=take(pm.oreb_def, 0.0),
            reb_off_w=take(pm.reb_off_w, 1.0), reb_def_w=take(pm.reb_def_w, 1.0),
            fouler=fouler,
            pair_ast=np.array([[getattr(pm, "pair_ast", {}).get((int(j), int(i)), 1.0) for i in ids] for j in ids]),
            zone_base=pm.zone_base, and1=pm.and1, block_base=pm.block_base, steal_base=pm.steal_base,
            oreb_base=pm.oreb_base, team_reb_share=pm.team_reb_share, team_tov_rate=pm.team_tov_rate,
            p_three_ft=pm.p_three_ft, nsf_rate=tm.nsf_rate, off_foul_share=tm.off_foul_share,
            dur_new=tm.dur_new, dur_second=tm.dur_second,
            pace=np.array([tm.pace_off.get(home_team, 1.0) * tm.pace_def.get(away_team, 1.0),
                           tm.pace_off.get(away_team, 1.0) * tm.pace_def.get(home_team, 1.0)]),
            home_adv=0.0 if neutral else (pm.home_adv if home_adv is None else home_adv),
            lead_coef=getattr(pm, "ctx_coef", {}).get("lead", 0.0),
            team_def=np.array([getattr(pm, "team_def", {}).get(t, np.zeros(3)) for t in (home_team, away_team)]),
            team_mix_def=np.array([getattr(pm, "team_mix_def", {}).get(t, np.ones(pm.mix.shape[1]))
                                   for t in (home_team, away_team)]),
            shot_ctx=np.array([  # log-odds shift on shots by team 0 (home) / 1 (away) from rest
                getattr(pm, "ctx_coef", {}).get("off_b2b", 0) * b2b[0] + getattr(pm, "ctx_coef", {}).get("def_b2b", 0) * b2b[1],
                getattr(pm, "ctx_coef", {}).get("off_b2b", 0) * b2b[1] + getattr(pm, "ctx_coef", {}).get("def_b2b", 0) * b2b[0]]),
            known=known, _post=post,
        )

    def draw(self, rng: np.random.Generator) -> "GameParams":
        """One draw from the posterior of every player's parameters."""
        p = self._post
        return replace(
            self,
            usage=rng.gamma(p["usage"][0], 1 / p["usage"][1]),
            mix=np.array([rng.dirichlet(a) for a in p["mix"]]),
            shoot=self.shoot + rng.normal(0, p["shoot_sd"]),
            rim_def=self.rim_def + rng.normal(0, p["rim_def_sd"]),
            ft=rng.beta(*p["ft"]),
            passer=rng.gamma(p["passer"][0], 1 / p["passer"][1]),
            blocker=rng.gamma(p["blocker"][0], 1 / p["blocker"][1]),
            stealer=rng.gamma(p["stealer"][0], 1 / p["stealer"][1]),
            reb_off_w=rng.gamma(p["reb_off"][0], 1 / p["reb_off"][1]),
            reb_def_w=rng.gamma(p["reb_def"][0], 1 / p["reb_def"][1]),
            oreb_off=self.oreb_off + rng.normal(0, p["oreb_sd"][0]),
            oreb_def=self.oreb_def + rng.normal(0, p["oreb_sd"][1]),
        )

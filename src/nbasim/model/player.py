"""Player agent: each player's decision tendencies and skills, learned from data.

Decisions (what the player chooses to do):
  usage       how often the player ends an offensive "try" vs. teammates on the floor
  mix         given they act: shot zone (rim/paint/mid/corner3/above3), turnover, or drawing a foul
  passing     who assists on made shots
Outcomes (whether it works), modeled separately:
  make        shot success by zone, adjusted for the 5 defenders on the floor
  ft          free-throw percentage
  rebounding  offensive-rebound chance from both lineups, then who grabs it
  defense     blocks and steals

Every quantity is shrunk toward the league average when data is thin, and keeps a
posterior so each simulation can draw its own plausible version of every player.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from nbasim.data.parse import ZONES
from nbasim.model.fitting import mm_choice_weights, rate_ratio, ridge_logistic, shrunk_rates

KINDS = ZONES + ["tov", "ft_trip"]  # everything a player can do to end a "try"
ZONE_GROUP = {"rim": 0, "paint": 0, "mid": 1, "corner3": 2, "above3": 2}  # for defender effects
HEAVE_DIST = 36  # end-of-period heaves are modeled separately
CONTEXT = ["off_home", "off_b2b", "def_b2b"]  # game-context effects on shot making
# Score effects (leading teams relax) can't be fit here without confounding with team
# strength, so they are calibrated by simulation instead (sim/calibrate.py).


@dataclass
class PlayerModel:
    players: np.ndarray                 # player ids; index i <-> players[i]
    # Decisions
    usage: np.ndarray                   # (P,) weight; P(i acts) = usage_i / sum over the 5
    usage_post: tuple                   # Gamma (shape, rate) per player
    mix: np.ndarray                     # (P, K) probabilities over KINDS
    mix_post: np.ndarray                # (P, K) Dirichlet parameters
    team_tov_rate: float                # turnovers with no player credited, per try
    p_three_ft: float                   # P(3 FTs | FT trip)
    # Outcomes
    zone_base: np.ndarray               # (5,) league log-odds of a make by zone
    shoot: np.ndarray                   # (P, 5) shooter log-odds adjustment by zone
    shoot_sd: np.ndarray
    rim_def: np.ndarray                 # (P, 3) defender log-odds effect by zone group (neg = good)
    rim_def_sd: np.ndarray
    ft: np.ndarray                      # (P,) FT%
    ft_post: tuple                      # Beta (alpha, beta)
    and1: np.ndarray                    # (5,) P(and-one | made, zone)
    ast_rate: np.ndarray                # (P, 5) P(assisted | made, shooter, zone)
    passer: np.ndarray                  # (P,) assister weight among teammates
    passer_post: tuple
    block_base: np.ndarray              # (5,) P(blocked | miss, zone) with average defenders
    blocker: np.ndarray                 # (P,) multiplier
    blocker_post: tuple
    steal_base: float                   # P(steal | turnover) with average defenders
    stealer: np.ndarray
    stealer_post: tuple
    oreb_base: np.ndarray               # (6,) log-odds of offensive rebound by miss type (5 zones + ft)
    oreb_off: np.ndarray                # (P,) offensive rebounding effect on the log-odds
    oreb_def: np.ndarray                # (P,) defensive rebounding effect (positive = more DREBs)
    oreb_sd: tuple
    reb_off_w: np.ndarray               # (P,) who gets the offensive rebound
    reb_def_w: np.ndarray               # (P,) who gets the defensive rebound
    reb_off_post: tuple
    reb_def_post: tuple
    team_reb_share: tuple               # (offense, defense) share of rebounds credited to the team
    home_adv: float = 0.0               # log-odds bump on home team shots
    ctx_coef: dict = field(default_factory=dict)  # all context effects (CONTEXT)
    pair_ast: dict = field(default_factory=dict)  # (passer id, shooter id) -> multiplier
    team_def: dict = field(default_factory=dict)  # team id -> (3,) log-odds on shots allowed by zone group
    team_mix_def: dict = field(default_factory=dict)  # team id -> (K,) multiplier on opponents' mix
    meta: dict = field(default_factory=dict)

    def idx(self, player_ids) -> np.ndarray:
        lookup = self.meta["_lookup"]
        return np.array([lookup.get(int(p), -1) for p in np.atleast_1d(player_ids)])

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "PlayerModel":
        with open(path, "rb") as f:
            return pickle.load(f)


def _lineups(col: pd.Series, lookup: dict) -> np.ndarray:
    return np.array([[lookup[p] for p in lu] for lu in col])


def fit_player_model(actions: pd.DataFrame, rebounds: pd.DataFrame, cfg: dict | None = None) -> PlayerModel:
    cfg = {
        "usage_prior": 2.0,      # Gamma shape; higher = more shrinkage
        "mix_strength": 20.0,    # pseudo-actions toward league mix
        "shoot_ridge": 40.0,     # zone-specific deviations from a shooter's overall skill
        "shoot_overall_ridge": 15.0,
        "team_def_ridge": 10.0,
        "team_mix_strength": 400.0,  # pseudo-tries toward "average defense" for team mix effects     # ridge on shooter zone effects
        "def_ridge": 400.0,      # ridge on defender effects (noisy; shrink hard)
        "ft_strength": 30.0,
        "ast_strength": 15.0,
        "passer_prior": 1.5,
        "pair_strength": 8.0,    # pseudo-assists toward "no special connection"
        "blk_strength": 30.0,
        "stl_strength": 30.0,
        "reb_ridge": 150.0,
        "reb_prior": 1.5,
        **(cfg or {}),
    }

    # Player index from everyone seen on the floor.
    ids = set()
    for col in ("off_on", "def_on"):
        for lu in actions[col]:
            ids.update(lu)
    players = np.array(sorted(ids))
    lookup = {int(p): i for i, p in enumerate(players)}
    P, K, Z = len(players), len(KINDS), len(ZONES)

    a = actions[actions.off_on.map(len).eq(5) & actions.def_on.map(len).eq(5)].copy()
    a["kind_name"] = np.where(a.kind == "fga", a.zone, a.kind)
    a = a[~((a.kind == "fga") & (a.dist >= HEAVE_DIST))]  # heaves handled elsewhere
    off = _lineups(a.off_on, lookup)
    dfn = _lineups(a.def_on, lookup)
    # Optional recency weights (column "w"); 1 = full weight.
    aw = a["w"].to_numpy(float) if "w" in a else np.ones(len(a))

    # ----- usage: who ends the try (actions with a credited player only)
    credited = a.actor.notna().to_numpy()
    actor = np.array([lookup.get(int(x), -1) if pd.notna(x) else -1 for x in a.actor])
    ok = credited & (actor >= 0) & (actor[:, None] == off).any(axis=1) if len(a) else credited
    # Bonus free throws (non-shooting fouls) are simulated separately by the engine,
    # so they don't count as a player "decision" here.
    bonus_trip = ((a.kind == "ft_trip") & ~a.get("shooting", pd.Series(True, index=a.index)).fillna(True).astype(bool)).to_numpy()
    dec = ok & ~bonus_trip
    usage, u_shape, u_rate = mm_choice_weights(actor[dec], off[dec], P, cfg["usage_prior"], weights=aw[dec])
    team_tov_rate = float((~credited).mean())

    # ----- mix: what they do when they act
    kind_idx = a.kind_name.map({k: i for i, k in enumerate(KINDS)}).to_numpy()
    counts = np.zeros((P, K))
    np.add.at(counts, (actor[dec], kind_idx[dec]), aw[dec])
    league_mix = counts.sum(0) / counts.sum()
    mix_post = counts + cfg["mix_strength"] * league_mix
    mix = mix_post / mix_post.sum(1, keepdims=True)
    trips = a[a.kind == "ft_trip"]
    p_three_ft = float((trips.ft_of == 3).mean()) if len(trips) else 0.02

    # ----- team defense on decisions: turnovers forced, fouls given, 3s / rim shots allowed.
    # observed / expected (expected = each actor's own mix), shrunk toward 1.
    exp_k = mix[actor[dec]] * aw[dec][:, None]
    obs_k = np.zeros_like(exp_k)
    obs_k[np.arange(dec.sum()), kind_idx[dec]] = aw[dec]
    dteam = a.def_team.astype(int).to_numpy()[dec]
    team_mix_def = {}
    km = cfg["team_mix_strength"]
    for t in np.unique(dteam):
        m = dteam == t
        e, o = exp_k[m].sum(0), obs_k[m].sum(0)
        team_mix_def[int(t)] = (o + km * e / e.sum()) / (e + km * e / e.sum())

    # ----- shot making: zone baseline + shooter x zone + 5 defenders x zone group
    s = a[(a.kind == "fga") & ok].copy()
    s["made"] = s.made.astype(bool)
    s_off_idx = actor[(a.kind == "fga").to_numpy() & ok]
    sw = aw[(a.kind == "fga").to_numpy() & ok]
    s_def = dfn[(a.kind == "fga").to_numpy() & ok]
    z = s.zone.map({k: i for i, k in enumerate(ZONES)}).to_numpy()
    zg = np.array([ZONE_GROUP[x] for x in s.zone])
    n = len(s)
    rows = np.arange(n)
    # Design (blocks of columns):
    #   zone intercepts | shooter overall skill | shooter x zone | defender x zone group |
    #   defending TEAM x zone group | game context (home, back-to-backs)
    # Team defense needs far less shrinkage than individual defenders (much more data),
    # which keeps real team-strength differences from being washed out.
    teams = np.array(sorted(s.def_team.astype(int).unique()))
    tlk = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    s_team = s.def_team.astype(int).map(tlk).to_numpy()
    ctx = {c: (s[c].astype(float).to_numpy() if c in s else np.zeros(n)) for c in CONTEXT}
    C = len(CONTEXT)
    o_all, o_zone, o_def = Z, Z + P, Z + P + P * Z
    o_team, o_ctx = o_def + P * 3, o_def + P * 3 + T * 3
    n_feat = o_ctx + C
    X = sparse.csr_matrix(
        (np.concatenate([np.ones(n * 9), *ctx.values()]),
         (np.concatenate([rows, rows, rows, np.repeat(rows, 5), rows, *[rows] * C]),
          np.concatenate([z, o_all + s_off_idx, o_zone + s_off_idx * Z + z,
                          (o_def + s_def * 3 + zg[:, None]).ravel(), o_team + s_team * 3 + zg,
                          *[np.full(n, o_ctx + k) for k in range(C)]]))),
        shape=(n, n_feat),
    )
    pen = np.concatenate([np.zeros(Z), np.full(P, cfg["shoot_overall_ridge"]), np.full(P * Z, cfg["shoot_ridge"]),
                          np.full(P * 3, cfg["def_ridge"]), np.full(T * 3, cfg["team_def_ridge"]), np.zeros(C)])
    beta, sd = ridge_logistic(X, s.made.astype(float).to_numpy(), pen, weights=sw)
    ctx_coef = {c: float(b) for c, b in zip(CONTEXT, beta[o_ctx:])}
    home_adv = ctx_coef["off_home"]
    zone_base = beta[:Z]
    shoot = beta[o_all:o_zone][:, None] + beta[o_zone:o_def].reshape(P, Z)
    shoot_sd = np.sqrt(sd[o_all:o_zone][:, None] ** 2 + sd[o_zone:o_def].reshape(P, Z) ** 2)
    rim_def = beta[o_def:o_team].reshape(P, 3)
    rim_def_sd = sd[o_def:o_team].reshape(P, 3)
    team_def = {int(t): beta[o_team + 3 * i:o_team + 3 * i + 3].copy() for i, t in enumerate(teams)}

    # ----- and-ones (league rate by zone; small and noisy per player)
    made = s[s.made]
    and1 = made.groupby("zone").and1.apply(lambda x: x.notna().mean()).reindex(ZONES).fillna(0).to_numpy()

    # ----- free throws (trips + and-ones)
    ft_att = np.zeros(P)
    ft_made = np.zeros(P)
    trip_mask = (a.kind == "ft_trip").to_numpy() & ok
    np.add.at(ft_att, actor[trip_mask], a.ft_of.to_numpy(float)[trip_mask] * aw[trip_mask])
    np.add.at(ft_made, actor[trip_mask], a.ft_made.to_numpy(float)[trip_mask] * aw[trip_mask])
    a1_mask = s.and1.notna().to_numpy()
    np.add.at(ft_att, s_off_idx[a1_mask], sw[a1_mask])
    np.add.at(ft_made, s_off_idx[a1_mask], s.and1_made[a1_mask].astype(float).to_numpy() * sw[a1_mask])
    league_ft = ft_made.sum() / max(ft_att.sum(), 1)
    ft, ft_a, ft_b = shrunk_rates(ft_made, ft_att, league_ft, cfg["ft_strength"])

    # ----- assists: was it assisted, and by whom
    m_mask = s.made.to_numpy()
    m_shooter = s_off_idx[m_mask]
    m_zone = z[m_mask]
    assisted = s.assist_id.notna().to_numpy()[m_mask]
    made_cnt = np.zeros((P, Z))
    ast_cnt = np.zeros((P, Z))
    mw = sw[m_mask]
    np.add.at(made_cnt, (m_shooter, m_zone), mw)
    np.add.at(ast_cnt, (m_shooter, m_zone), assisted.astype(float) * mw)
    league_ast = ast_cnt.sum(0) / np.maximum(made_cnt.sum(0), 1)
    ast_rate, _, _ = shrunk_rates(ast_cnt, made_cnt, league_ast[None, :], cfg["ast_strength"])
    s_off_lineups = off[(a.kind == "fga").to_numpy() & ok][m_mask]
    ast_ids = np.array([lookup.get(int(x), -1) if pd.notna(x) else -1 for x in s.assist_id[m_mask]])
    has = (ast_ids >= 0) & (ast_ids[:, None] == s_off_lineups).any(axis=1)
    mates = np.array([[p for p in lu if p != sh] for lu, sh in zip(s_off_lineups[has], m_shooter[has])])
    passer, pa_shape, pa_rate = mm_choice_weights(ast_ids[has], mates, P, cfg["passer_prior"], weights=mw[has])
    # Pair-specific connections (e.g. a point guard and his main finisher): multiplier on
    # passer weight for each (passer, shooter) pair = observed / expected, shrunk to 1.
    sh = m_shooter[has]
    probs = passer[mates] / passer[mates].sum(1, keepdims=True)
    exp_pair, obs_pair = {}, {}
    for k in range(len(sh)):
        for j, q in zip(mates[k], probs[k]):
            exp_pair[(j, sh[k])] = exp_pair.get((j, sh[k]), 0.0) + q * mw[has][k]
        key = (ast_ids[has][k], sh[k])
        obs_pair[key] = obs_pair.get(key, 0.0) + mw[has][k]
    ks = cfg["pair_strength"]
    pair_ast = {(int(players[j]), int(players[i])): (obs_pair.get((j, i), 0.0) + ks) / (e + ks)
                for (j, i), e in exp_pair.items() if e >= 1.0}

    # ----- blocks (on misses, by zone)
    miss = ~s.made.to_numpy()
    blocked = s.block_id.notna().to_numpy()[miss]
    block_base = np.array([blocked[z[miss] == k].mean() if (z[miss] == k).any() else 0 for k in range(Z)])
    exp_blk = np.zeros(P)
    np.add.at(exp_blk, s_def[miss].ravel(), np.repeat(block_base[z[miss]] / 5 * sw[miss], 5))
    blk_cnt = np.zeros(P)
    b_ids = np.array([lookup.get(int(x), -1) for x in s.block_id[miss][blocked]], dtype=int)
    bw = sw[miss][blocked]
    np.add.at(blk_cnt, b_ids[b_ids >= 0], bw[b_ids >= 0])
    blocker, bl_shape, bl_rate = rate_ratio(blk_cnt, exp_blk, cfg["blk_strength"])

    # ----- steals (on turnovers)
    tmask = (a.kind == "tov").to_numpy()
    tv = a[tmask]
    stolen = tv.steal_id.notna().to_numpy()
    steal_base = float(stolen.mean()) if len(tv) else 0.5
    exp_stl = np.zeros(P)
    tw = aw[tmask]
    np.add.at(exp_stl, dfn[tmask].ravel(), np.repeat(steal_base / 5 * tw, 5))
    stl_cnt = np.zeros(P)
    st_ids = np.array([lookup.get(int(x), -1) for x in tv.steal_id[stolen]], dtype=int)
    stw = tw[stolen]
    np.add.at(stl_cnt, st_ids[st_ids >= 0], stw[st_ids >= 0])
    stealer, st_shape, st_rate = rate_ratio(stl_cnt, exp_stl, cfg["stl_strength"])

    # ----- rebounds: P(offensive) from both lineups, then who gets it
    r = rebounds[rebounds.off_on.map(len).eq(5) & rebounds.def_on.map(len).eq(5)].copy()
    r = r[r.off_on.map(lambda lu: all(p in lookup for p in lu)) & r.def_on.map(lambda lu: all(p in lookup for p in lu))]
    r_off = _lineups(r.off_on, lookup)
    r_def = _lineups(r.def_on, lookup)
    rz = r.shot_zone.map({**{k: i for i, k in enumerate(ZONES)}, "ft": Z}).to_numpy()
    nr = len(r)
    rr = np.arange(nr)
    Xr = sparse.csr_matrix(
        (np.concatenate([np.ones(nr), np.ones(nr * 5), -np.ones(nr * 5)]),
         (np.concatenate([rr, np.repeat(rr, 5), np.repeat(rr, 5)]),
          np.concatenate([rz, (Z + 1 + r_off).ravel(), (Z + 1 + P + r_def).ravel()]))),
        shape=(nr, Z + 1 + 2 * P),
    )
    penr = np.concatenate([np.zeros(Z + 1), np.full(2 * P, cfg["reb_ridge"])])
    rw = r["w"].to_numpy(float) if "w" in r else np.ones(nr)
    br, sdr = ridge_logistic(Xr, r.oreb.astype(float).to_numpy(), penr, weights=rw)
    oreb_base, oreb_off, oreb_def = br[:Z + 1], br[Z + 1:Z + 1 + P], br[Z + 1 + P:]
    oreb_sd = (sdr[Z + 1:Z + 1 + P], sdr[Z + 1 + P:])

    reb_ids = np.array([lookup.get(int(x), -1) if pd.notna(x) else -1 for x in r.rebounder])
    is_o = r.oreb.to_numpy()
    o_ok = is_o & (reb_ids[:, None] == r_off).any(axis=1)
    d_ok = ~is_o & (reb_ids[:, None] == r_def).any(axis=1)
    reb_off_w, ro_s, ro_r = mm_choice_weights(reb_ids[o_ok], r_off[o_ok], P, cfg["reb_prior"], weights=rw[o_ok])
    reb_def_w, rd_s, rd_r = mm_choice_weights(reb_ids[d_ok], r_def[d_ok], P, cfg["reb_prior"], weights=rw[d_ok])
    team_reb_share = (float((reb_ids[is_o] < 0).mean()), float((reb_ids[~is_o] < 0).mean()))

    return PlayerModel(
        players=players,
        usage=usage, usage_post=(u_shape, u_rate),
        mix=mix, mix_post=mix_post, team_tov_rate=team_tov_rate, p_three_ft=p_three_ft,
        zone_base=zone_base, shoot=shoot, shoot_sd=shoot_sd, rim_def=rim_def, rim_def_sd=rim_def_sd,
        ft=ft, ft_post=(ft_a, ft_b), and1=and1,
        ast_rate=ast_rate, passer=passer, passer_post=(pa_shape, pa_rate), pair_ast=pair_ast,
        block_base=block_base, blocker=blocker, blocker_post=(bl_shape, bl_rate),
        steal_base=steal_base, stealer=stealer, stealer_post=(st_shape, st_rate),
        oreb_base=oreb_base, oreb_off=oreb_off, oreb_def=oreb_def, oreb_sd=oreb_sd,
        reb_off_w=reb_off_w, reb_def_w=reb_def_w, reb_off_post=(ro_s, ro_r), reb_def_post=(rd_s, rd_r),
        team_reb_share=team_reb_share, home_adv=home_adv, ctx_coef=ctx_coef,
        team_def=team_def, team_mix_def=team_mix_def,
        meta={"_lookup": lookup, "cfg": cfg, "n_actions": len(a), "n_rebounds": nr},
    )

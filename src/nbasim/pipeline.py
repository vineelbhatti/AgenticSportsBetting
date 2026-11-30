"""End-to-end pipeline: fit every model as of a date, then simulate games from
pre-game information only.

    bundle = fit_bundle("2022-02-15")
    spec = pregame_spec(bundle, season, game_id)        # historical game (backtest)
    box, teams = simulate_game(bundle, spec, n_sims=2000)

Only data from before `as_of` is used, so backtests have no look-ahead.
"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.data.coaches import coach_map, head_coaches
from nbasim.data.minutes import expected_minutes, load_box_minutes, normalize_team_minutes
from nbasim.data.schedule import add_rest, rest_table
from nbasim.model.coach import CoachModel, fit_coach_model
from nbasim.model.endgame import EndgameModel, fit_clutch_gamma, fit_endgame_model
from nbasim.model.player import PlayerModel, fit_player_model
from nbasim.model.team import TeamModel, fit_team_model
from nbasim.sim.calibrate import (calibrate_coach, calibrate_pace, calibrate_score_effect,
                                  real_possessions_per_game)
from nbasim.sim.coach import LearnedCoach
from nbasim.sim.games import game_spec
from nbasim.sim.params import GameParams
from nbasim.sim.run import simulate

TABLES = ("events", "actions", "rebounds", "fouls", "possessions")
# Only the columns the models use (memory: lineup lists are the bulk of each table).
COLUMNS = {
    "events": ["game_id", "period", "t", "clock", "event", "subtype", "team_id", "player_id", "made",
               "steal_id", "home_score", "away_score", "home_on", "away_on", "home_id", "away_id"],
    "possessions": ["game_id", "poss_id", "period", "t_start", "t_end", "off_team", "def_team",
                    "margin_start", "points"],
}


@dataclass
class ModelBundle:
    as_of: str
    pm: PlayerModel
    tm: TeamModel
    cm: CoachModel
    em: EndgameModel
    exp: pd.DataFrame          # expected minutes per (game, player), pre-game only
    size: dict
    meta: dict = field(default_factory=dict)
    rest: pd.DataFrame | None = None  # rest days / back-to-backs per (game, team)
    coach_of: dict | None = None       # (game_id, team_id) -> head coach id
    current_coach: dict | None = None  # team_id -> head coach id, latest season

    def save(self, path: Path | None = None) -> Path:
        path = path or config.DATA_DIR / "models" / f"bundle_{self.as_of}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @staticmethod
    def load(path: Path) -> "ModelBundle":
        with open(path, "rb") as f:
            return pickle.load(f)


# ----------------------------------------------------------------------------- data
def available_seasons() -> list[str]:
    return [s for s in config.SEASONS if (config.PROCESSED_DIR / s / "games.parquet").exists()]


def load_tables(seasons: list[str], event_seasons: int = 2) -> dict[str, pd.DataFrame]:
    """event_seasons: the raw events table is large and only needed for recent games (coach
    model), so it is loaded for the last `event_seasons` seasons only."""
    out = {}
    games = pd.concat([pd.read_parquet(config.PROCESSED_DIR / s / "games.parquet") for s in seasons])
    out["games"] = games
    dates = games.set_index("game_id").date
    for t in TABLES:
        use = seasons[-event_seasons:] if t == "events" else seasons
        cols = COLUMNS.get(t)
        df = pd.concat([pd.read_parquet(config.PROCESSED_DIR / s / f"{t}.parquet", columns=cols) for s in use],
                       ignore_index=True)
        df["date"] = df.game_id.map(dates)
        out[t] = df
    return out


def recency_weights(dates: pd.Series, as_of: str, half_life_days: float) -> np.ndarray:
    age = (pd.Timestamp(as_of) - pd.to_datetime(dates)).dt.days.to_numpy(float)
    return 0.5 ** (np.maximum(age, 0) / half_life_days)


# ----------------------------------------------------------------------------- fitting
def fit_bundle(as_of: str, seasons: list[str] | None = None, half_life_days: float = 240.0,
               coach_games: int = 600, calib_games: int = 30, calibrate: bool = True,
               score_games: int = 150, score_sims: int = 20, drift_days: int = 30,
               score_effect: float | None = None, verbose: bool = True) -> ModelBundle:
    """score_effect: fix the score-effect strength instead of calibrating it (slow)."""
    t0 = time.time()
    log = (lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x)) if verbose else (lambda *x: None)
    seasons = seasons or available_seasons()
    T = load_tables(seasons)
    before = {k: v[v.date < as_of] for k, v in T.items()}
    if before["games"].empty:
        raise ValueError(f"no games before {as_of}")
    for k in ("actions", "rebounds"):
        before[k] = before[k].assign(w=recency_weights(before[k].date, as_of, half_life_days))
    before["actions"] = add_rest(before["actions"], T["games"])
    log(f"fitting on {before['games'].game_id.nunique()} games before {as_of} ({', '.join(seasons)})")

    pm = fit_player_model(before["actions"], before["rebounds"])
    drift = adjust_league_level(pm, before["actions"], as_of, days=drift_days)
    log(f"player model done (league drift adjust: {drift})")
    tm = fit_team_model(before["actions"], before["fouls"])
    em = fit_endgame_model(before["possessions"], before["actions"], before["fouls"],
                           dict(zip(pm.players.tolist(), pm.ft)))
    em.clutch_gamma = fit_clutch_gamma(before["actions"], pm)
    log(f"team + endgame models done (clutch gamma {em.clutch_gamma:.2f})")

    box = pd.concat([load_box_minutes(s) for s in seasons], ignore_index=True)
    exp = expected_minutes(box)  # uses only prior games for each row
    size = dict(zip(pm.players.tolist(), np.log(pm.reb_def_w)))
    recent_games = before["games"].sort_values("date").game_id.iloc[-coach_games:]
    ev = before["events"][before["events"].game_id.isin(recent_games)]
    coach_of = coach_map(seasons, T["games"])
    cm = fit_coach_model(ev, exp[exp.game_id.isin(recent_games)], size, coach_of=coach_of)
    log(f"coach model done ({cm.meta['n_games']} games, {cm.meta['n_coaches']} coaches with own tendencies)")

    bundle = ModelBundle(as_of, pm, tm, cm, em, exp, size, meta=dict(seasons=seasons, half_life=half_life_days))
    bundle.rest = rest_table(T["games"])  # includes future scheduled games we know about
    bundle.coach_of = coach_of
    bundle.current_coach = head_coaches(seasons[-1]).set_index("team_id").coach_id.to_dict()
    if calibrate:
        cal_ids = before["games"].sort_values("date").game_id.iloc[-calib_games:].tolist()
        season_of = before["games"].set_index("game_id").season
        specs = [game_spec(season_of[g], g) for g in cal_ids]
        f = calibrate_pace(pm, tm, specs, real_possessions_per_game(
            before["possessions"][before["possessions"].game_id.isin(recent_games)]))
        log(f"pace calibration x{f:.3f}")

        def run(c):
            rows = [_sim_minutes(bundle, c, s, sims=8) for s in specs]
            r = pd.concat(rows)
            return r.sim_mean.to_numpy(), r.sim_sd.to_numpy(), r.actual.to_numpy(), r.exp_min.to_numpy()

        bundle.cm = calibrate_coach(run, cm, verbose=False)
        log(f"coach calibration {bundle.cm.meta['calib']}")

        if score_effect is not None:
            bundle.pm.ctx_coef["lead"] = score_effect
            log(f"score effect fixed at {score_effect:+.2f}")
            return bundle
        # Score effects: margin spread must match real errors (matters for spreads and
        # for how often blowouts send starters to the bench).
        sc_ids = before["games"].sort_values("date").game_id.iloc[-score_games:].tolist()
        finals = before["events"][before["events"].game_id.isin(sc_ids)].groupby("game_id").tail(1)
        actual = (finals.set_index("game_id").home_score - finals.set_index("game_id").away_score)
        sc_specs = [(g, pregame_inputs(bundle, pregame_spec(season_of[g], g))) for g in sc_ids]

        def run_margin(c):
            bundle.pm.ctx_coef["lead"] = c
            m, sd = [], []
            for g, inp in sc_specs:
                _, t = simulate_game(bundle, inp, n_sims=score_sims, seed=7)
                mg = t.home - t.away
                m.append(mg.mean())
                sd.append(mg.std())
            return np.array(m), np.array(sd), actual.loc[[g for g, _ in sc_specs]].to_numpy()

        bundle.pm.ctx_coef["lead"] = calibrate_score_effect(run_margin, verbose=verbose)
        log(f"score effect {bundle.pm.ctx_coef['lead']:+.2f} log-odds per 10 pts of lead")
    return bundle


def adjust_league_level(pm: PlayerModel, actions: pd.DataFrame, as_of: str, days: int = 30) -> dict:
    """League scoring drifts within a season (e.g. 2021-22 rose from 1.06 to 1.16 points per
    possession). Player effects are kept, but league baselines are moved to the last `days`
    days: make rate by zone (log-odds shift) and the turnover / foul-drawing shares."""
    from nbasim.data.parse import ZONES
    from nbasim.model.player import KINDS
    recent_mask = pd.to_datetime(actions.date) >= pd.Timestamp(as_of) - pd.Timedelta(days=days)
    if recent_mask.sum() < 5000:
        return {}
    w = actions["w"] if "w" in actions else pd.Series(1.0, index=actions.index)
    logit = lambda q: np.log(q / (1 - q))
    out = {}
    f = actions[actions.kind == "fga"]
    for i, z in enumerate(ZONES):
        fz = f[f.zone == z]
        overall = np.average(fz.made.astype(float), weights=w[fz.index])
        recent = fz[recent_mask[fz.index]].made.astype(float).mean()
        pm.zone_base[i] += logit(recent) - logit(overall)
        out[z] = round(float(logit(recent) - logit(overall)), 3)
    kind = np.where(actions.kind == "fga", actions.zone, actions.kind)
    kind = pd.Series(kind, index=actions.index)
    ratio = np.ones(len(KINDS))
    for k in ("tov", "ft_trip"):
        overall = np.average(kind.eq(k), weights=w)
        recent = kind[recent_mask].eq(k).mean()
        ratio[KINDS.index(k)] = recent / overall
        out[k] = round(float(recent / overall), 3)
    for arr in (pm.mix, pm.mix_post):
        tot = arr.sum(1, keepdims=True)
        arr *= ratio
        arr *= tot / arr.sum(1, keepdims=True)
    return out


def _sim_minutes(bundle, cm, spec, sims):
    inp = pregame_inputs(bundle, spec)
    box, _ = simulate_game(bundle, inp, n_sims=sims, cm=cm, seed=1)
    m = box.groupby("player_id")["min"].agg(["mean", "std"]).loc[inp["ids"]]
    return pd.DataFrame({"actual": spec["target_min"], "exp_min": inp["exp_min"],
                         "sim_mean": m["mean"].to_numpy(), "sim_sd": m["std"].to_numpy()})


# ----------------------------------------------------------------------------- prediction
def pregame_inputs(bundle: ModelBundle, spec: dict, exp_overrides: dict | None = None,
                   out: list[int] | None = None) -> dict:
    """Everything the simulator needs, from pre-game knowledge.

    spec: home/away teams, rosters (players available), starters (local indices).
    exp_overrides: {player_id: minutes} to override expected minutes.
    out: player ids ruled out (removed from the roster; teammates' expected minutes rescale to a full game).
    """
    out = set(out or [])
    ex = bundle.exp
    if "date" in spec:
        # Only information from before the game: each player's latest expectation from an
        # earlier game, replaced by this game's own pre-game row when one exists (those rows
        # are computed from prior games only).
        prior = ex[ex.date < spec["date"]].sort_values("date").groupby("player_id").tail(1)
        own = ex[ex.game_id == spec.get("game_id")]
        e = pd.concat([prior[~prior.player_id.isin(own.player_id)], own]).set_index("player_id")
        own_ids = set(own.player_id)
    elif "game_id" in spec and spec["game_id"] in set(ex.game_id):
        e = ex[ex.game_id == spec["game_id"]].set_index("player_id")
        own_ids = set(e.index)
    else:  # future game: latest known expectation per player
        e = ex.sort_values("date").groupby("player_id").tail(1).set_index("player_id")
        own_ids = set()
    # Pre-game expectation: this game's own pre-game row (exp_raw) when there is one, else the
    # expectation carried out of his latest earlier game (exp_next). Older bundles: exp_min.
    if "exp_next" in e:
        val = {p: (r.exp_raw if p in own_ids else r.exp_next) for p, r in e[["exp_raw", "exp_next"]].iterrows()}
    else:
        val = e.exp_min.to_dict()
    exp_of = lambda p: float(val.get(p, 10.0))
    home_ids = [p for p in spec["home_ids"] if p not in out]
    away_ids = [p for p in spec["away_ids"] if p not in out]
    ids = home_ids + away_ids
    exp_min = np.array([exp_of(p) for p in ids])
    starter_rate = np.array([float(e.starter_rate.get(p, 0.0)) for p in ids])
    # Each team's available players share a full game. Absences are handled here: whoever is
    # left absorbs the minutes (teammates' recent averages already reflect long absences).
    fixed = np.array([p in (exp_overrides or {}) for p in ids])
    for p, m in (exp_overrides or {}).items():
        if p in ids:
            exp_min[ids.index(p)] = m
    n_home = len(home_ids)
    for sl in (slice(0, n_home), slice(n_home, len(ids))):
        exp_min[sl] = normalize_team_minutes(exp_min[sl], fixed=fixed[sl])
    # Starters: given by the spec if still available, else highest expected minutes.
    starters = []
    for team, roster in ((0, home_ids), (1, away_ids)):
        offset = 0 if team == 0 else len(home_ids)
        given = [spec["home_ids" if team == 0 else "away_ids"][i - (0 if team == 0 else len(spec["home_ids"]))]
                 for i in spec.get("starters", [[], []])[team]]
        chosen = [p for p in given if p in roster]
        for p in sorted(roster, key=lambda q: -exp_min[ids.index(q)]):
            if len(chosen) >= 5:
                break
            if p not in chosen:
                chosen.append(p)
        starters.append(np.array([offset + roster.index(p) for p in chosen[:5]]))
    b2b = spec.get("b2b")
    if b2b is None and getattr(bundle, "rest", None) is not None and "game_id" in spec:
        r = bundle.rest.set_index(["game_id", "team_id"]).b2b
        b2b = (bool(r.get((spec["game_id"], spec["home"]), False)), bool(r.get((spec["game_id"], spec["away"]), False)))
    coach_of = getattr(bundle, "coach_of", {}) or {}
    current = getattr(bundle, "current_coach", {}) or {}
    coaches = tuple(coach_of.get((spec.get("game_id"), t), current.get(t)) for t in (spec["home"], spec["away"]))
    return dict(home=spec["home"], away=spec["away"], home_ids=home_ids, away_ids=away_ids, ids=ids,
                coaches=coaches,
                b2b=b2b or (False, False),
                exp_min=exp_min, starter_rate=starter_rate, starters=starters,
                size=np.array([bundle.size.get(p, 0.0) for p in ids]))


def simulate_game(bundle: ModelBundle, inp: dict, n_sims: int = 2000, seed: int = 0, cm=None,
                  param_uncertainty: bool = True, n_jobs: int = 1, start: dict | None = None):
    """Simulate one game n_sims times. n_jobs > 1 splits the sims across processes.
    start: continue from a live game state (see Engine._resume)."""
    cm = cm or bundle.cm
    gp = game_params(bundle, inp)
    if n_jobs <= 1 or n_sims < 200:
        return _sim_chunk((gp, cm, bundle.em, inp, n_sims, seed, param_uncertainty, 0, start))
    from concurrent.futures import ProcessPoolExecutor
    sizes = [n_sims // n_jobs + (i < n_sims % n_jobs) for i in range(n_jobs)]
    offsets = np.cumsum([0] + sizes[:-1])
    jobs = [(gp, cm, bundle.em, inp, k, seed, param_uncertainty, int(o), start) for k, o in zip(sizes, offsets)]
    with ProcessPoolExecutor(n_jobs) as ex:
        parts = list(ex.map(_sim_chunk, jobs))
    return pd.concat([b for b, _ in parts], ignore_index=True), pd.concat([t for _, t in parts], ignore_index=True)


def game_params(bundle: ModelBundle, inp: dict) -> GameParams:
    return GameParams.build(bundle.pm, bundle.tm, inp["home_ids"], inp["away_ids"], inp["home"], inp["away"],
                            b2b=inp.get("b2b", (False, False)))


def coach_factory(cm, inp):
    return lambda g, rng: LearnedCoach(g, cm, inp["starters"], inp["exp_min"], inp["starter_rate"],
                                       inp["size"], rng, coach_ids=inp.get("coaches", (None, None)))


def _sim_chunk(args):
    gp, cm, em, inp, n, seed, pu, offset, *rest = args
    return simulate(gp, n_sims=n, seed=seed, coach_factory=coach_factory(cm, inp), endgame=em,
                    param_uncertainty=pu, sim_offset=offset, start=rest[0] if rest else None)


def replay_game(bundle: ModelBundle, inp: dict, seed: int, sim: int, game_info: dict, roster: list[dict],
                shot_locations=None) -> dict:
    """Re-play simulated game `sim` of a run with `seed`, with the event recorder attached.
    Gives exactly the game that the Monte Carlo run produced for that sim."""
    from nbasim.sim.recorder import GameRecorder
    from nbasim.sim.run import play_one
    gp = game_params(bundle, inp)
    rec = GameRecorder(seed, sim, game_info, roster, shot_locations)
    play_one(gp, seed, sim, coach_factory(bundle.cm, inp), bundle.em, True, recorder=rec)
    return rec.to_dict()


def pregame_spec(season: str, game_id: str) -> dict:
    """Spec for a historical game: who was available and who started (known at tip-off)."""
    g = game_spec(season, game_id)
    g.pop("target_min")
    g.pop("box")  # the actual result; never visible to the simulator
    return g


def recent_roster(bundle: ModelBundle, team_id: int, before: str | None = None, n_games: int = 5):
    """Players likely available for a team: appeared in its last n games, and that team is
    the latest team they played for (handles trades). Starters = 5 most frequent recent starters."""
    before = before or bundle.as_of
    ex = bundle.exp[(bundle.exp.date < before) & (bundle.exp["min"] > 0)]
    latest_team = ex.sort_values("date").groupby("player_id").team_id.last()
    t = ex[ex.team_id == team_id]
    last = t.drop_duplicates("game_id").sort_values("date").game_id.tail(n_games)
    t = t[t.game_id.isin(last)]
    ids = [p for p in t.player_id.unique().tolist() if latest_team.get(p) == team_id]
    starts = t[t.player_id.isin(ids)].groupby("player_id").started.mean().sort_values(ascending=False)
    return ids, starts.index[:5].tolist()


def spec_for_matchup(bundle: ModelBundle, home: int, away: int, before: str | None = None,
                     b2b=(False, False)) -> dict:
    h_ids, h_st = recent_roster(bundle, home, before)
    a_ids, a_st = recent_roster(bundle, away, before)
    return dict(home=home, away=away, home_ids=h_ids, away_ids=a_ids, b2b=b2b,
                starters=[[h_ids.index(p) for p in h_st], [len(h_ids) + a_ids.index(p) for p in a_st]])


def availability_groups(spec: dict, out=(), uncertain: dict | None = None, n_sims: int = 2000, seed: int = 0):
    """Who sits in each sim: each player in `uncertain` ({player_id: P(plays)}) plays with that
    probability. Sims sharing an availability pattern form a group simulated together.
    Returns [(sitting player ids, n sims, group seed, first global sim index)]."""
    uncertain = {p: q for p, q in (uncertain or {}).items()
                 if p in spec["home_ids"] + spec["away_ids"] and p not in out}
    rng = np.random.default_rng(seed)
    unc = list(uncertain)
    plays = rng.random((n_sims, len(unc))) < np.array([uncertain[p] for p in unc]) if unc else np.ones((n_sims, 0), bool)
    patterns, counts = np.unique(plays, axis=0, return_counts=True) if unc else (np.ones((1, 0), bool), [n_sims])
    groups, offset = [], 0
    for k, (pat, cnt) in enumerate(zip(patterns, counts)):
        groups.append(([p for p, on in zip(unc, pat) if not on], int(cnt), seed * 7919 + k, offset))
        offset += int(cnt)
    return groups


def simulate_with_availability(bundle: ModelBundle, spec: dict, out=(), uncertain: dict | None = None,
                               n_sims: int = 2000, seed: int = 0, n_jobs: int = 1):
    """Pre-game availability as a source of variance (see availability_groups).
    Players who sit out a sim have no row in it (props on them are void there)."""
    boxes, teams = [], []
    for sit, cnt, gseed, offset in availability_groups(spec, out, uncertain, n_sims, seed):
        inp = pregame_inputs(bundle, spec, out=list(out) + sit)
        b, t = simulate_game(bundle, inp, n_sims=cnt, seed=gseed, n_jobs=n_jobs if cnt >= 200 else 1)
        boxes.append(b.assign(sim=b.sim + offset))
        teams.append(t.assign(sim=t.sim + offset))
    return pd.concat(boxes, ignore_index=True), pd.concat(teams, ignore_index=True)


def live_start(inp: dict, state: dict) -> dict:
    """Engine start state from a live scoreboard state (see nbasim.data.live): score and clock
    are known; each player's minutes so far are estimated as expected minutes x share of the
    game played (so the coach rotates sensibly); other player stats start at zero, so player
    results are rest-of-game production."""
    from nbasim.sim.engine import S, STATS
    period, clock = int(state["period"]), float(state["clock"])
    length = 720.0 if period <= 4 else 300.0
    elapsed = ((period - 1) * 720.0 if period <= 5 else 2880.0 + (period - 5) * 300.0) + (length - clock)
    box = np.zeros((len(inp["ids"]), len(STATS)))
    box[:, S["sec"]] = np.asarray(inp["exp_min"], dtype=float) * 60 * min(elapsed / 2880.0, 1.0)
    return dict(period=period, clock=clock, score=state["score"], box=box)


def simulate_live(bundle: ModelBundle, spec: dict, state: dict, out=(), n_sims: int = 1000, seed: int = 0,
                  n_jobs: int = 1):
    """Simulate the rest of a game in progress. Returns (box, teams) like simulate_game, with
    final scores in teams and rest-of-game player stats in box (minutes include the estimate
    of minutes already played)."""
    inp = pregame_inputs(bundle, spec, out=list(out))
    return simulate_game(bundle, inp, n_sims=n_sims, seed=seed, n_jobs=n_jobs if n_sims >= 200 else 1,
                         start=live_start(inp, state))

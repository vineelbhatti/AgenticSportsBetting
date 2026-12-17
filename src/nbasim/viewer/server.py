"""Local API for the court viewer. The simulation engine never imports this module.

    python scripts/serve_viewer.py --bundle data/models/bundle_2026-11-16_week.pkl
    -> http://localhost:8000

Endpoints
  GET  /api/teams                                  teams with colors
  GET  /api/slate?days=3                           upcoming games (stats.nba.com scoreboard v3), refreshed every 2 min
  GET  /api/matchup?home&away                      rosters + official injury report statuses
  POST /api/simulate     {home, away, seed}        one game's event log (sim 0 of that seed)
  POST /api/montecarlo   {home, away, n, seed}     headless run: markets, player props, per-sim results
  GET  /api/replay?home&away&seed&sim              event log of one sim from a Monte Carlo run
  GET  /api/shotchart/{player_id}                  real shot locations (sample) for overlays
  GET  /api/logo/{abbr}                            team logo SVG (fetched once from the NBA CDN, cached)
  GET  /api/lines?home&away                        real market lines for one game (sportsbooks, Kalshi)
  POST /api/daily/run    {date, n}                 simulate every game on that date (background job)
  GET  /api/daily?date                             job progress + best bets vs live Kalshi prices
Injuries: the latest official NBA injury report listing each team (refreshed every 10 min).
Out players are removed; Questionable/Doubtful/Probable play in each sim with their learned
probability, so a sim's availability is part of its seed.
Logs are reproducible: (bundle, injury report, matchup, seed, sim) always gives the same game.
"""
from __future__ import annotations

import datetime as dt
import functools
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from nbasim import config
from nbasim.data.coaches import team_rosters
from nbasim.data.injuries import ET, download, find_latest, match_players, parse
from nbasim.data.kalshi import fee
from nbasim.pipeline import (ModelBundle, availability_groups, pregame_inputs, replay_game,
                             simulate_with_availability, spec_for_matchup)
from nbasim.report import player_directory
from nbasim.sim.recorder import ShotLocations
from nbasim.viewer.teams import all_teams, matchup_colors

DIST = config.ROOT / "viewer" / "dist"
app = FastAPI(title="nbasim viewer")


@functools.lru_cache(maxsize=1)
def bundle() -> ModelBundle:
    path = os.environ.get("NBASIM_BUNDLE")
    if not path:
        raise RuntimeError("set NBASIM_BUNDLE (scripts/serve_viewer.py does this)")
    return ModelBundle.load(Path(path))


# --- Daily model update, run by the server itself (macOS blocks scheduled background jobs
# from reading ~/Desktop, so launchd/cron can't do it). Every morning after UPDATE_HOUR local
# time, if the newest model is older than today: fetch new games, refit, then hot-swap the model.
UPDATE_HOUR = 6
_update = {"status": "idle", "last": None, "error": None}


def _models_dir() -> Path:
    return config.DATA_DIR / "models"


def _use_latest_model() -> str | None:
    """Point the server at data/models/latest.txt's model and drop everything derived from the old one."""
    latest = _models_dir() / "latest.txt"
    if not latest.exists():
        return None
    path = str(_models_dir() / latest.read_text().strip())
    if path != os.environ.get("NBASIM_BUNDLE"):
        from nbasim.viewer.gamelog import season_log
        os.environ["NBASIM_BUNDLE"] = path
        for f in (bundle, directory, rosters, shot_locations, season_log):
            f.cache_clear()
    return path


def _model_date() -> str:
    return Path(os.environ.get("NBASIM_BUNDLE", "")).stem.removeprefix("bundle_")[:10]


def _update_loop():
    import subprocess
    import sys
    while True:
        now = dt.datetime.now()
        if now.hour >= UPDATE_HOUR and _model_date() < now.date().isoformat() and _update["last"] != now.date():
            _update.update(status="running", last=now.date(), error=None)
            print(f"[{now:%H:%M}] daily model update starting", flush=True)
            with open(config.ROOT / "logs" / "update_model.log", "w") as log:
                r = subprocess.run([sys.executable, str(config.ROOT / "scripts" / "update_model.py")],
                                   stdout=log, stderr=subprocess.STDOUT, cwd=config.ROOT)
            if r.returncode == 0:
                print(f"daily model update done -> {_use_latest_model()}", flush=True)
                _update.update(status="done")
            else:
                print("daily model update failed (see logs/update_model.log); keeping the current model", flush=True)
                _update.update(status="failed", error=f"exit {r.returncode}")
        time.sleep(600)


@app.on_event("startup")
def _start_updater():
    (config.ROOT / "logs").mkdir(exist_ok=True)
    threading.Thread(target=_update_loop, daemon=True, name="model-update").start()


@app.get("/api/model")
def model_info():
    """Which model the server is using and the daily-update status."""
    return {"model": Path(os.environ.get("NBASIM_BUNDLE", "")).name, "as_of": _model_date(),
            "update": {**_update, "last": str(_update["last"]) if _update["last"] else None}}


@functools.lru_cache(maxsize=1)
def directory() -> pd.DataFrame:
    return player_directory(bundle().meta["seasons"][-2:])


@functools.lru_cache(maxsize=1)
def rosters() -> pd.DataFrame:
    return team_rosters(bundle().meta["seasons"][-1]).drop_duplicates("player_id").set_index("player_id")


@functools.lru_cache(maxsize=1)
def shot_locations() -> ShotLocations:
    ev = pd.concat([pd.read_parquet(config.PROCESSED_DIR / s / "events.parquet",
                                    columns=["event", "player_id", "zone", "x", "y"])
                    for s in bundle().meta["seasons"][-2:]])
    return ShotLocations(ev)


TEAMS = {t["abbr"]: t for t in all_teams()}


_injury_cache: dict = {"at": 0.0, "teams": {}}
_injury_lock = threading.Lock()


def injury_reports(max_days: int = 5, ttl: float = 600) -> dict:
    """team_id -> (report rows for that team, report file name): the latest official report
    that lists each team, searching back up to max_days. Cached for ttl seconds."""
    with _injury_lock:
        if time.time() - _injury_cache["at"] < ttl:
            return _injury_cache["teams"]
        teams, t = {}, dt.datetime.now(ET)
        for day in range(max_days):
            found = find_latest(t, lookback_hours=30 if day == 0 else 24)
            if not found:
                break
            url, when = found
            rep = match_players(parse(download(url)), directory())
            for tid, g in rep.dropna(subset=["team_id"]).groupby("team_id"):
                teams.setdefault(int(tid), (g, url.rsplit("/", 1)[1]))
            if len(teams) >= 30:
                break
            t = when.replace(hour=0, minute=0) - dt.timedelta(minutes=1)
        _injury_cache.update(at=time.time(), teams=teams)
        return teams


def _check(home: str, away: str):
    if home not in TEAMS or away not in TEAMS or home == away:
        raise HTTPException(400, "unknown or identical teams")


def _matchup(home: str, away: str):
    """Spec (recent rosters), injury statuses, and who is out / uncertain for this matchup."""
    _check(home, away)
    b = bundle()
    hid, aid = TEAMS[home]["id"], TEAMS[away]["id"]
    spec = spec_for_matchup(b, hid, aid)
    names = directory()
    report = injury_reports()
    status, reports = {}, {}
    for side, tid in (("home", hid), ("away", aid)):
        if tid not in report:
            continue
        g, name = report[tid]
        reports[side] = name
        ids = spec[f"{side}_ids"]
        for r in g.itertuples():
            pid = None if pd.isna(r.player_id) else int(r.player_id)
            # Back from injury but not in recent games: add him if he is expected to play.
            if pid is not None and pid not in ids and r.play_prob > 0 and names.team_id.get(pid) == tid:
                ids.append(pid)
            status[pid if pid is not None else f"{side}:{r.player}"] = dict(
                id=pid, name=str(names.name.get(pid, r.player)) if pid else str(r.player), team=side,
                status=str(r.status), reason=str(r.reason or ""), play_prob=round(float(r.play_prob), 3),
                game=str(r.matchup), date=str(r.date), on_roster=pid in ids)
    ids = spec["home_ids"] + spec["away_ids"]
    out = [p for p, s in status.items() if isinstance(p, int) and p in ids and s["play_prob"] == 0]
    unc = {p: s["play_prob"] for p, s in status.items() if isinstance(p, int) and p in ids and 0 < s["play_prob"] < 1}
    hc, ac = matchup_colors(TEAMS[home], TEAMS[away])
    info = {"home": {**TEAMS[home], "color": hc}, "away": {**TEAMS[away], "color": ac}, "models_as_of": b.as_of,
            "injury_reports": reports,
            "note": "rosters from recent games; official injury report applied" if reports else
                    "rosters from recent games; no injury report found for these teams"}
    return spec, out, unc, info, status


def _roster(inp: dict, status: dict) -> list[dict]:
    names, ros = directory(), rosters()
    starters = set(np.concatenate(inp["starters"]).tolist())
    roster = []
    for k, pid in enumerate(inp["ids"]):
        r = ros.loc[pid] if pid in ros.index else None
        s = status.get(pid)
        roster.append(dict(id=int(pid), name=str(names.name.get(pid, pid)),
                           team="home" if pid in inp["home_ids"] else "away",
                           jersey=None if r is None else str(r.jersey),
                           position=None if r is None else str(r.position),
                           starter=k in starters, status=s["status"] if s else None))
    return roster


def _game_of_sim(home: str, away: str, seed: int, sim: int, n: int):
    """Pre-game inputs and per-group seed for global sim `sim` of a run (matches /api/montecarlo)."""
    spec, out, unc, info, status = _matchup(home, away)
    for sit, cnt, gseed, offset in availability_groups(spec, out, unc, n, seed):
        if offset <= sim < offset + cnt:
            inp = pregame_inputs(bundle(), spec, out=out + sit)
            return inp, gseed, sim - offset, info, status
    raise HTTPException(400, "sim out of range")


_slate_cache: dict = {"at": 0.0, "days": 0, "day": None, "games": []}


def _scoreboard_v3(date: str, tries: int = 3) -> list[dict]:
    """Games on `date` from stats.nba.com's v3 scoreboard, retrying connection resets."""
    from nba_api.stats.library.http import NBAStatsHTTP
    for k in range(tries):
        try:
            return NBAStatsHTTP().send_api_request(endpoint="scoreboardv3", parameters={"GameDate": date, "LeagueID": "00"},
                                                   timeout=config.REQUEST_TIMEOUT).get_dict()["scoreboard"]["games"]
        except Exception:  # noqa: BLE001 - stats.nba.com sometimes resets connections
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))
    return []


@app.get("/api/slate")
def slate(days: int = 3):
    """Upcoming games: today's (ET) slate and the next few days that have games (incl. NBA Cup)."""
    today = dt.datetime.now(ET).date()
    # Live schedule: re-pulled every 2 minutes, and immediately when the ET date rolls over.
    if time.time() - _slate_cache["at"] < 120 and _slate_cache["days"] == days and _slate_cache["day"] == today:
        return _slate_cache["games"]
    games, found, failed = [], 0, []
    for k in range(days + 4):
        if found >= days:
            break
        d = today + dt.timedelta(days=k)
        try:
            day = _scoreboard_v3(d.isoformat())
        except Exception as e:  # noqa: BLE001
            print(f"slate: scoreboard for {d} failed: {e!r}", flush=True)
            failed.append(d)
            continue
        if not day:
            continue
        found += 1
        for g in day:
            home, away = g["homeTeam"]["teamTricode"], g["awayTeam"]["teamTricode"]
            if home in TEAMS and away in TEAMS:
                games.append({"id": str(g["gameId"]), "date": d.isoformat(), "status": str(g.get("gameStatusText") or "").strip(),
                              "home": home, "away": away})
    # A failed day would silently drop that day's games: don't cache, retry on the next request.
    _slate_cache.update(at=0.0 if failed else time.time(), days=days, day=today, games=games)
    return games


class SimRequest(BaseModel):
    home: str
    away: str
    seed: int = 1
    n: int = 1000


@app.get("/api/matchup")
def matchup(home: str, away: str):
    spec, out, unc, info, status = _matchup(home, away)
    inp = pregame_inputs(bundle(), spec, out=out)
    exp = dict(zip(inp["ids"], inp["exp_min"]))
    roster = _roster(inp, status)
    for r in roster:
        r["exp_min"] = round(float(exp[r["id"]]), 1)
    inj = sorted(status.values(), key=lambda s: (s["team"], s["play_prob"]))
    return {"game": info, "roster": roster, "injuries": inj}


@app.get("/api/teams")
def teams():
    return list(TEAMS.values())


@app.post("/api/simulate")
def simulate_one(req: SimRequest):
    return replay(req.home, req.away, req.seed, 0, req.n)


@app.get("/api/replay")
def replay(home: str, away: str, seed: int, sim: int, n: int = 1000):
    inp, gseed, local, info, status = _game_of_sim(home, away, seed, sim, n)
    log = replay_game(bundle(), inp, gseed, local, info, _roster(inp, status), shot_locations())
    log["run"] = {"seed": seed, "sim": sim, "n": n}
    return log


def _ccdf(x: np.ndarray) -> dict:
    x = np.round(x).astype(int)
    lo = int(x.min())
    counts = np.bincount(x - lo)
    return {"lo": lo, "p": np.round(counts[::-1].cumsum()[::-1] / len(x), 4).tolist()}


def american(p: float) -> int | None:
    """Fair (no-vig) American odds for probability p."""
    if p <= 0 or p >= 1:
        return None
    return int(round(-100 * p / (1 - p))) if p >= 0.5 else int(round(100 * (1 - p) / p))


def half_line(x: np.ndarray) -> float:
    """Book-style line: the .5 just below the median (so it can't push)."""
    return float(np.floor(np.median(x)) + 0.5)


@app.post("/api/montecarlo")
def montecarlo(req: SimRequest):
    if not 10 <= req.n <= 20000:
        raise HTTPException(400, "n must be between 10 and 20000")
    spec, out, unc, info, status = _matchup(req.home, req.away)
    box, t = simulate_with_availability(bundle(), spec, out=out, uncertain=unc, n_sims=req.n, seed=req.seed,
                                        n_jobs=min(6, os.cpu_count() or 1))
    return _mc_result(box, t, spec, info, status, req.n, req.seed)


def _mc_result(box, t, spec, info, status, n: int, seed: int) -> dict:
    """Monte Carlo summary (markets, score, distributions, players) for the viewer."""
    t = t.sort_values("sim")
    margin = (t.home - t.away).to_numpy()
    total = (t.home + t.away).to_numpy()
    edges = np.arange(np.floor(margin.min() / 3) * 3, np.ceil(margin.max() / 3) * 3 + 3, 3)
    hist, _ = np.histogram(margin, edges)
    names = directory().name
    p_home = float((margin > 0).mean())
    m_line = half_line(margin)  # home wins by more than this about half the time
    tot_line = half_line(total)
    markets = {
        "moneyline": {"home": {"p": round(p_home, 4), "odds": american(p_home)},
                      "away": {"p": round(1 - p_home, 4), "odds": american(1 - p_home)}},
        "spread": {"home_line": -m_line, "p_home_cover": round(float((margin > m_line).mean()), 4),
                   "mean_margin": round(float(margin.mean()), 1)},
        "total": {"line": tot_line, "p_over": round(float((total > tot_line).mean()), 4),
                  "mean": round(float(total.mean()), 1)},
    }
    box = box.assign(pra=box.pts + box.reb + box.ast)
    players = []
    for pid, g in box.groupby("player_id"):
        stats = {}
        for s in ("pts", "reb", "ast", "fg3m", "pra", "min"):
            x = g[s].to_numpy()
            hi = int(np.ceil(x.max())) if s != "min" else 48
            h, e = np.histogram(x, bins=min(hi + 1, 25), range=(0, max(hi, 1) + (1 if s != "min" else 0)))
            st = {"mean": round(float(x.mean()), 2), "p10": float(np.percentile(x, 10)),
                  "p50": float(np.median(x)), "p90": float(np.percentile(x, 90)),
                  "hist": h.tolist(), "edges": np.round(e, 2).tolist()}
            if s != "min":
                line = half_line(x)
                counts = np.bincount(np.round(x).astype(int))
                st.update(line=line, p_over=round(float((x > line).mean()), 4),
                          # P(X >= k) for k = 0..max: P(over any line L) = ccdf[floor(L) + 1]
                          ccdf=np.round(counts[::-1].cumsum()[::-1] / len(x), 4).tolist())
            stats[s] = st
        players.append({"id": int(pid), "name": str(names.get(pid, pid)),
                        "team": "home" if pid in spec["home_ids"] else "away",
                        "play_pct": round(g.sim.nunique() / n, 3),
                        "status": status.get(pid, {}).get("status"), "stats": stats})
    players.sort(key=lambda p: -p["stats"]["min"]["mean"] * p["play_pct"])
    return {"game": info, "seed": seed, "n": n,
            "home_win_pct": round(p_home * 100, 1),
            "mean_score": {"home": round(float(t.home.mean()), 1), "away": round(float(t.away.mean()), 1)},
            "margin_hist": {"counts": hist.tolist(), "edges": edges.tolist()},
            "markets": markets,
            # P(X >= k) for k = lo, lo+1, ...: lets the page price any book line
            "margin_ccdf": _ccdf(margin), "total_ccdf": _ccdf(total),
            "injuries": sorted(status.values(), key=lambda s: (s["team"], s["play_prob"])),
            "sims": t[["sim", "home", "away", "periods"]].to_dict("records"),
            "players": players}


# ---------------------------------------------------------------- live re-simulation
@app.get("/api/live/state")
def live_game_state(home: str, away: str):
    """Current score / period / clock for a game on the slate (stats.nba.com scoreboard)."""
    from nbasim.data.live import live_state
    g = next((x for x in slate() if x["home"] == home and x["away"] == away), None)
    if not g:
        raise HTTPException(404, "game not on the slate")
    try:
        return live_state(g["id"], g["date"])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"live scoreboard unavailable: {e}")


@app.post("/api/live/simulate")
def live_simulate(req: SimRequest):
    """Re-simulate the rest of a game in progress from its current score and clock. Only run
    when the user asks (button on the game page)."""
    from nbasim.pipeline import simulate_live
    if not 10 <= req.n <= 20000:
        raise HTTPException(400, "n must be between 10 and 20000")
    state = live_game_state(req.home, req.away)
    if state["status"] != "live":
        raise HTTPException(400, f"game is not in progress ({state['status_text']})")
    spec, out, unc, info, status = _matchup(req.home, req.away)
    # In-game, questionable players who aren't playing are unknown here: keep those likely to play.
    out = list(out) + [p for p, q in (unc or {}).items() if q < 0.5]
    box, t = simulate_live(bundle(), spec, state, out=out, n_sims=req.n, seed=req.seed,
                           n_jobs=min(6, os.cpu_count() or 1))
    res = _mc_result(box, t, spec, info, status, req.n, req.seed)
    res["live"] = state
    return res


# ---------------------------------------------------------------- best bets of the day
_daily: dict = {}  # date -> {"status", "done", "total", "n", "sims": {game: summary}, "errors": []}
_daily_lock = threading.Lock()
_kalshi_cache: dict = {}


class DailyRequest(BaseModel):
    date: str
    n: int = 1000
    seed: int = 1


def _run_daily(date: str, n: int, seed: int):
    from nbasim.viewer.daily import summarize_game
    job = _daily[date]
    for g in [x for x in slate() if x["date"] == date]:
        key = f"{g['away']}@{g['home']}"
        try:
            spec, out, unc, info, status = _matchup(g["home"], g["away"])
            box, t = simulate_with_availability(bundle(), spec, out=out, uncertain=unc, n_sims=n, seed=seed,
                                                n_jobs=min(6, os.cpu_count() or 1))
            job["sims"][key] = summarize_game(box, t, spec["home_ids"], directory().name, n)
        except Exception as e:  # noqa: BLE001 - keep going; report which games failed
            job["errors"].append(f"{key}: {e}")
        job["done"] += 1
    job["status"] = "done"
    job["finished_at"] = dt.datetime.now(ET).strftime("%H:%M ET")


@app.post("/api/daily/run")
def daily_run(req: DailyRequest):
    if not 100 <= req.n <= 20000:
        raise HTTPException(400, "n must be between 100 and 20000")
    with _daily_lock:
        job = _daily.get(req.date)
        if job and job["status"] == "running":
            return {"status": "running"}
        games = [x for x in slate() if x["date"] == req.date]
        if not games:
            raise HTTPException(404, f"no games on {req.date}")
        _daily[req.date] = {"status": "running", "done": 0, "total": len(games), "n": req.n, "sims": {}, "errors": []}
        threading.Thread(target=_run_daily, args=(req.date, req.n, req.seed), daemon=True).start()
    return {"status": "running"}


_book_cache: dict = {}


def _kalshi(date: str, out: dict, ttl: float = 60) -> tuple[pd.DataFrame, str]:
    """Open Kalshi NBA markets for `date`, cached for a minute."""
    from nbasim.data.kalshi import fetch_markets
    cached = _kalshi_cache.get(date)
    if not cached or time.time() - cached[0] > ttl:
        try:
            cached = (time.time(), fetch_markets(date, set(TEAMS)))
        except requests.RequestException as e:
            out.setdefault("errors", []).append(f"Kalshi: {e}")
            cached = cached or (time.time(), pd.DataFrame())
        _kalshi_cache[date] = cached
    return cached[1], dt.datetime.fromtimestamp(cached[0], ET).strftime("%H:%M:%S ET")


def _game_date(home: str, away: str) -> str:
    g = next((x for x in slate() if x["home"] == home and x["away"] == away), None)
    return g["date"] if g else dt.datetime.now(ET).date().isoformat()


@app.get("/api/lines")
def lines(home: str, away: str):
    """Real market lines for one game: consensus line + best price per side across sportsbooks
    (when an odds API key is set), with Kalshi as the fallback for game lines."""
    from nbasim.data.sportsbooks import american_to_decimal
    from nbasim.viewer.daily import norm_name
    _check(home, away)
    date = _game_date(home, away)
    out: dict = {"date": date, "errors": [], "game": {}, "props": {}, "source": None}
    from nbasim.data.sportsbooks import bet_books, consensus_books
    books = _book_odds(date, out)
    g = books[(books.home == home) & (books.away == away) & books.book.isin(consensus_books())] if len(books) else books
    if len(g) and "alt" in g:
        g = g[~g.alt.fillna(False).astype(bool)]  # main lines only (alternates are ladders in the tails)

    def best_side(rows):
        rows = rows[rows.book.isin(bet_books())]
        if rows.empty:
            return None
        r = rows.loc[rows.price.map(american_to_decimal).idxmax()]
        return {"price": int(r.price), "book": str(r.book), "n_books": int(rows.book.nunique())}

    def fair(rows_yes, rows_no):
        """No-vig probability of the yes side, averaged over books quoting both sides."""
        ps = []
        for bk in set(rows_yes.book) & set(rows_no.book):
            iy = 1 / american_to_decimal(rows_yes[rows_yes.book == bk].price.iloc[0])
            ino = 1 / american_to_decimal(rows_no[rows_no.book == bk].price.iloc[0])
            ps.append(iy / (iy + ino))
        return round(float(np.mean(ps)), 4) if ps else None

    if len(g):
        out["source"] = out.get("odds_provider")
        ml = g[g.market == "moneyline"]
        if len(ml):
            h, a = ml[ml.team == home], ml[ml.team == away]
            out["game"]["moneyline"] = {"home": best_side(h), "away": best_side(a), "p_home_fair": fair(h, a)}
        sp = g[g.market == "spread"]
        if len(sp):
            hl = sp[(sp.team == home) & sp.book.isin(bet_books())].line.mode()  # main line at US books
            if len(hl):
                L = float(hl.iloc[0])
                h, a = sp[(sp.team == home) & (sp.line == L)], sp[(sp.team == away) & (sp.line == -L)]
                out["game"]["spread"] = {"home_win_by": L, "home": best_side(h), "away": best_side(a), "p_home_fair": fair(h, a)}
        tt = g[g.market == "total"]
        if len(tt):
            L = float((tt[tt.book.isin(bet_books())].line if tt.book.isin(bet_books()).any() else tt.line).mode().iloc[0])
            o, u = tt[(tt.line == L) & (tt.side == "yes")], tt[(tt.line == L) & (tt.side == "no")]
            out["game"]["total"] = {"line": L, "over": best_side(o), "under": best_side(u), "p_over_fair": fair(o, u)}
        spec, *_ = _matchup(home, away)
        names = directory().name
        ids = {norm_name(str(names.get(p, ""))): int(p) for p in spec["home_ids"] + spec["away_ids"]}
        props = g[g.player.notna() & (g.player != "")]
        for (player, stat), pr in props.groupby(["player", "market"]):
            pid = ids.get(norm_name(player))
            if pid is None:
                continue
            us = pr[pr.book.isin(bet_books())]
            L = float((us.line if len(us) else pr.line).mode().iloc[0])
            o, u = pr[(pr.line == L) & (pr.side == "yes")], pr[(pr.line == L) & (pr.side == "no")]
            out["props"].setdefault(str(pid), {})[stat] = {"line": L, "over": best_side(o), "under": best_side(u),
                                                            "p_over_fair": fair(o, u)}
    # Kalshi fallback for game lines (moneyline only: its spread/total are ladders, not one line).
    km, _ = _kalshi(date, out)
    k = km[(km.home == home) & (km.away == away) & (km.market == "moneyline")] if len(km) else km
    if len(k) and "moneyline" not in out["game"]:
        out["source"] = out["source"] or "kalshi"
        def kside(team):
            r = k[k.team == team]
            if r.empty or r.yes_ask.iloc[0] is None:
                return None
            c = float(r.yes_ask.iloc[0]) + fee(float(r.yes_ask.iloc[0]))
            return {"price": int(round(-100 * c / (1 - c))) if c >= 0.5 else int(round(100 * (1 - c) / c)), "book": "Kalshi", "n_books": 1}
        out["game"]["moneyline"] = {"home": kside(home), "away": kside(away), "p_home_fair": None}
    return out


def _book_odds(date: str, out: dict, ttl: float = 600) -> pd.DataFrame:
    """Sportsbook odds (game lines + player props) when an odds API key is set; cached 10 min to
    stay inside free-tier quotas. Adds provider status to `out` for the page."""
    from nbasim.data.sportsbooks import available_provider, fetch_odds
    provider = available_provider()
    out["odds_provider"] = provider
    if not provider:
        return pd.DataFrame()
    cached = _book_cache.get(date)
    if not cached or time.time() - cached[0] > ttl:
        try:
            df = fetch_odds(date, list(TEAMS.values()))
            cached = (time.time(), df)
        except (requests.RequestException, RuntimeError) as e:
            out["errors"].append(f"{provider}: {e}")
            cached = cached or (time.time(), pd.DataFrame())
        _book_cache[date] = cached
    df = cached[1]
    from nbasim.data.sportsbooks import bet_books
    usable = df[df.book.isin(bet_books())] if len(df) else df
    out.update(odds_remaining=df.attrs.get("remaining"), book_rows=int(len(usable)),
               book_counts=usable.market.value_counts().to_dict() if len(usable) else {},
               books=sorted(usable.book.unique().tolist()) if len(usable) else [],
               book_prices_at=dt.datetime.fromtimestamp(cached[0], ET).strftime("%H:%M:%S ET"))
    return df


# Fixed column order for data/picks/<date>.csv, so rows from Kalshi and sportsbooks (and
# future code changes) always line up. Missing values are left blank; extra columns dropped.
PICK_COLS = ["game", "away", "home", "market", "side", "bet", "player", "team", "line", "ask", "cost",
             "p_model", "p_market", "p_used", "edge", "ev", "kelly_q", "size", "volume", "ticker",
             "source", "book", "price", "n_books", "logged_at", "model_as_of", "n_sims"]


def _log_prices(date: str, priced: pd.DataFrame, job: dict, every: float = 1800):
    """Append every priced market to data/picks/<date>.csv at most every 30 min, so picks can be
    scored later against results and closing prices (CLV)."""
    if priced.empty or time.time() - job.get("logged_at", 0) < every:
        return
    job["logged_at"] = time.time()
    path = config.DATA_DIR / "picks" / f"{date}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.open().readline().strip().split(",") != PICK_COLS:
        repair_picks_log(path)  # written by an older version: migrate to PICK_COLS first
    rows = priced.assign(logged_at=dt.datetime.now(ET).isoformat(timespec="seconds"), model_as_of=bundle().as_of,
                         n_sims=job["n"]).reindex(columns=PICK_COLS)
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)


def repair_picks_log(path: Path) -> int:
    """Rewrite a picks log whose rows have different column sets (older versions appended rows
    without a fixed schema). Rows are matched to the layout of their length. Returns rows kept."""
    import csv
    base = PICK_COLS[:20]
    tail = PICK_COLS[-3:]
    layouts = {23: base + tail, 26: base + ["source", "book", "price"] + tail, 27: PICK_COLS}
    with path.open(newline="") as f:
        rd = csv.reader(f)
        next(rd)
        recs = [dict(zip(layouts[len(r)], r)) for r in rd if len(r) in layouts]
    df = pd.DataFrame(recs).reindex(columns=PICK_COLS)
    df.loc[df.source.isna() | (df.source == ""), ["source", "book"]] = ["kalshi", "Kalshi"]
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return len(df)


_started_cache: dict = {}  # date -> (fetched_at, {"AWY@HOM": status_text})


def _started_games(date: str) -> dict:
    """Games on `date` that have tipped off (live or final), from the fresh v3 scoreboard
    (cached 60 s). Falls back to the slate's status text if the scoreboard is unreachable."""
    hit = _started_cache.get(date)
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    try:
        from nba_api.stats.library.http import NBAStatsHTTP
        d = NBAStatsHTTP().send_api_request(endpoint="scoreboardv3", parameters={"GameDate": date, "LeagueID": "00"},
                                            timeout=config.REQUEST_TIMEOUT).get_dict()
        started = {f"{g['awayTeam']['teamTricode']}@{g['homeTeam']['teamTricode']}": str(g.get("gameStatusText") or "").strip()
                   for g in d["scoreboard"]["games"] if int(g.get("gameStatus") or 1) >= 2}
    except Exception:  # noqa: BLE001 - fall back to the (slower-updating) slate statuses
        started = {f"{g['away']}@{g['home']}": g["status"] for g in slate()
                   if g["date"] == date and not re.search(r"\d:\d\d\s*[ap]m|^\s*$|ppd|postponed", g["status"], re.I)}
    _started_cache[date] = (time.time(), started)
    return started


@app.get("/api/daily")
def daily(date: str, top: int = 60, alt: bool = False, sort: str = "confidence"):
    from nbasim.viewer.daily import best, price, price_books
    job = _daily.get(date)
    out = {"date": date, "status": job["status"] if job else "idle", "done": job["done"] if job else 0,
           "total": job["total"] if job else len([x for x in slate() if x["date"] == date]),
           "n": job["n"] if job else None, "errors": job["errors"] if job else [], "bets": [], "markets": 0}
    if not job or not job["sims"]:
        return out
    markets, kalshi_at = _kalshi(date, out)
    sims = dict(job["sims"])
    priced = price(markets, sims, include_alt=alt) if len(markets) else pd.DataFrame()
    books = _book_odds(date, out)
    if len(books):
        priced = pd.concat([priced, price_books(books, sims, include_alt=alt)], ignore_index=True)
    _log_prices(date, priced, job)
    # Once a game tips off its prices reflect the score, so its "best" bets are just decided
    # outcomes. Only pregame games are ranked.
    started = _started_games(date)
    if len(priced) and started:
        priced = priced[~priced.game.isin(started)]
    out["started"] = [dict(game=k, status=v) for k, v in started.items()]
    b = best(priced, top, sort)
    out.update(markets=int(len(markets)), priced=int(len(priced)),
               prices_at=kalshi_at,
               market_counts=markets.market.value_counts().to_dict() if len(markets) else {},
               bets=b.replace({np.nan: None}).to_dict("records") if len(b) else [])
    return out


@app.get("/api/player/{player_id}/gamelog")
def gamelog(player_id: int, home: str | None = None, away: str | None = None, n: int = 20):
    """Last n games before this matchup's date (or today), newest first."""
    from nbasim.viewer.gamelog import player_log
    before = _game_date(home, away) if home and away else dt.datetime.now(ET).date().isoformat()
    out = player_log(player_id, before, n)
    if not out["games"]:
        raise HTTPException(404, "no games found for that player")
    return out


# --- Kalshi account (bets placed only when you click Bet and confirm) ---

def _trader():
    from nbasim.data.kalshi_trade import KalshiTrader
    try:
        return KalshiTrader()
    except RuntimeError as e:
        raise HTTPException(400, str(e))


@app.get("/api/kalshi/account")
def kalshi_account():
    from nbasim.data.kalshi_trade import env, limits, orders_today, spent_today
    out = {"env": env(), "limits": limits(), "spent_today": spent_today(), "ready": False}
    try:
        t = _trader()
        shards = t.shard_balances()
        out.update(ready=True, balance=round(sum(shards.values()), 2), shards=shards, positions=t.positions()[:50])
    except HTTPException as e:
        out["error"] = e.detail
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    o = orders_today()
    out["orders"] = o.tail(20).replace({np.nan: None}).to_dict("records") if len(o) else []
    return out


@app.get("/api/kalshi/quote")
def kalshi_quote(ticker: str, side: str):
    if side not in ("yes", "no"):
        raise HTTPException(400, "side must be yes or no")
    try:
        return _trader().quote(ticker, side)
    except RuntimeError as e:
        raise HTTPException(502, str(e))


class OrderRequest(BaseModel):
    ticker: str
    side: str
    count: int
    price: float  # limit: max price per contract for our side (dollars)
    note: str = ""


@app.post("/api/kalshi/order")
def kalshi_order(req: OrderRequest, request: Request):
    # Only this app may place orders: require same-origin + a custom header (blocks other sites
    # from posting to localhost through your browser).
    origin = request.headers.get("origin")
    host = request.headers.get("host", "")
    if request.headers.get("x-nbasim-confirm") != "place-order" or (origin and origin.split("://", 1)[-1] != host):
        raise HTTPException(403, "orders must come from the viewer's confirm dialog")
    if req.side not in ("yes", "no"):
        raise HTTPException(400, "side must be yes or no")
    t = _trader()
    try:
        return t.place(req.ticker, req.side, req.count, req.price, req.note)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(502, str(e))


LOGO_DIR = config.DATA_DIR / "logos"


@app.get("/api/logo/{abbr}")
def logo(abbr: str):
    if abbr not in TEAMS:
        raise HTTPException(404, "unknown team")
    path = LOGO_DIR / f"{abbr}.svg"
    if not path.exists():
        r = requests.get(f"https://cdn.nba.com/logos/nba/{TEAMS[abbr]['id']}/primary/L/logo.svg", timeout=20)
        if r.status_code != 200 or b"<svg" not in r.content[:2000]:
            raise HTTPException(502, "logo not available")
        LOGO_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    return Response(path.read_bytes(), media_type="image/svg+xml", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/shotchart/{player_id}")
def shotchart(player_id: int, limit: int = 400):
    locs = shot_locations()
    pts = [p for (pid, _), arr in locs.by_player.items() if pid == player_id for p in arr.tolist()]
    if not pts:
        raise HTTPException(404, "no shots for that player")
    rng = np.random.default_rng(0)
    if len(pts) > limit:
        pts = [pts[i] for i in rng.choice(len(pts), limit, replace=False)]
    return {"player_id": player_id, "shots": [{"x": round(x, 1), "y": round(y, 1)} for x, y in pts]}


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else DIST / "index.html")

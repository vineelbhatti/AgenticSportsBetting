"""Local API for the court viewer. The simulation engine never imports this module.

    python scripts/serve_viewer.py --bundle data/models/bundle_2026-11-16_week.pkl
    -> http://localhost:8000

Endpoints
  GET  /api/teams                                  teams with colors
  POST /api/simulate     {home, away, seed}        one game's event log (sim 0 of that seed)
  POST /api/montecarlo   {home, away, n, seed}     headless run: summary + per-sim results
  GET  /api/replay?home&away&seed&sim              event log of one sim from a Monte Carlo run
  GET  /api/shotchart/{player_id}                  real shot locations (sample) for overlays
Logs are reproducible: (bundle, matchup, seed, sim) always gives the same game.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from nbasim import config
from nbasim.data.coaches import team_rosters
from nbasim.pipeline import ModelBundle, pregame_inputs, replay_game, simulate_game, spec_for_matchup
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


@functools.lru_cache(maxsize=64)
def _inputs(home: str, away: str):
    if home not in TEAMS or away not in TEAMS or home == away:
        raise HTTPException(400, "unknown or identical teams")
    b = bundle()
    spec = spec_for_matchup(b, TEAMS[home]["id"], TEAMS[away]["id"])
    inp = pregame_inputs(b, spec)
    hc, ac = matchup_colors(TEAMS[home], TEAMS[away])
    info = {"home": {**TEAMS[home], "color": hc}, "away": {**TEAMS[away], "color": ac},
            "models_as_of": b.as_of, "note": "rosters from recent games; no injury report applied"}
    names, ros = directory(), rosters()
    roster = []
    for pid in inp["ids"]:
        r = ros.loc[pid] if pid in ros.index else None
        roster.append(dict(id=int(pid), name=str(names.name.get(pid, pid)),
                           team="home" if pid in inp["home_ids"] else "away",
                           jersey=None if r is None else str(r.jersey),
                           position=None if r is None else str(r.position),
                           starter=bool(inp["ids"].index(pid) in set(np.concatenate(inp["starters"]).tolist()))))
    return inp, info, roster


class SimRequest(BaseModel):
    home: str
    away: str
    seed: int = 1
    n: int = 1000


@app.get("/api/teams")
def teams():
    return list(TEAMS.values())


@app.post("/api/simulate")
def simulate_one(req: SimRequest):
    inp, info, roster = _inputs(req.home, req.away)
    return replay_game(bundle(), inp, req.seed, 0, info, roster, shot_locations())


@app.get("/api/replay")
def replay(home: str, away: str, seed: int, sim: int):
    inp, info, roster = _inputs(home, away)
    return replay_game(bundle(), inp, seed, sim, info, roster, shot_locations())


@app.post("/api/montecarlo")
def montecarlo(req: SimRequest):
    if not 10 <= req.n <= 20000:
        raise HTTPException(400, "n must be between 10 and 20000")
    inp, info, roster = _inputs(req.home, req.away)
    box, t = simulate_game(bundle(), inp, n_sims=req.n, seed=req.seed, n_jobs=min(6, os.cpu_count() or 1))
    margin = (t.home - t.away).to_numpy()
    edges = np.arange(np.floor(margin.min() / 3) * 3, np.ceil(margin.max() / 3) * 3 + 3, 3)
    hist, _ = np.histogram(margin, edges)
    names = {r["id"]: r["name"] for r in roster}
    players = []
    for pid, g in box.groupby("player_id"):
        stats = {}
        for s in ("pts", "reb", "ast", "fg3m", "min"):
            x = g[s].to_numpy()
            hi = int(np.ceil(x.max())) if s != "min" else 48
            h, e = np.histogram(x, bins=min(hi + 1, 25), range=(0, max(hi, 1) + (1 if s != "min" else 0)))
            stats[s] = {"mean": round(float(x.mean()), 2), "p10": float(np.percentile(x, 10)),
                        "p50": float(np.median(x)), "p90": float(np.percentile(x, 90)),
                        "hist": h.tolist(), "edges": np.round(e, 2).tolist()}
        players.append({"id": int(pid), "name": names.get(pid, str(pid)),
                        "team": "home" if pid in inp["home_ids"] else "away", "stats": stats})
    players.sort(key=lambda p: -p["stats"]["min"]["mean"])
    return {"game": info, "seed": req.seed, "n": req.n,
            "home_win_pct": round(float((margin > 0).mean() * 100), 1),
            "mean_score": {"home": round(float(t.home.mean()), 1), "away": round(float(t.away.mean()), 1)},
            "margin_hist": {"counts": hist.tolist(), "edges": edges.tolist()},
            "sims": t.sort_values("sim")[["sim", "home", "away", "periods"]].to_dict("records"),
            "players": players}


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

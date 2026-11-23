"""Replay guarantees: same seed -> identical log; recording never changes results; the
engine runs headless without importing any viewer/server code."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from nbasim import config
from nbasim.model.endgame import fit_endgame_model
from nbasim.model.player import fit_player_model
from nbasim.model.team import fit_team_model
from nbasim.sim.coach import RuleCoach
from nbasim.sim.games import game_spec
from nbasim.sim.params import GameParams
from nbasim.sim.recorder import GameRecorder, ShotLocations
from nbasim.sim.run import play_one, simulate

SEASON = "2021-22"
D = config.PROCESSED_DIR / SEASON
pytestmark = pytest.mark.skipif(not (D / "actions.parquet").exists(), reason="no processed data")


@pytest.fixture(scope="module")
def setup():
    games = pd.read_parquet(D / "games.parquet").sort_values("date")
    ids = set(games.game_id.iloc[:150])
    load = lambda f: (x := pd.read_parquet(D / f))[x.game_id.isin(ids)]
    a, r, f, p = load("actions.parquet"), load("rebounds.parquet"), load("fouls.parquet"), load("possessions.parquet")
    pm, tm = fit_player_model(a, r), fit_team_model(a, f)
    em = fit_endgame_model(p, a, f, dict(zip(pm.players.tolist(), pm.ft)))
    spec = game_spec(SEASON, games.game_id.iloc[200])
    gp = GameParams.build(pm, tm, spec["home_ids"], spec["away_ids"], spec["home"], spec["away"])
    factory = lambda g, rng: RuleCoach(g, spec["starters"], spec["target_min"])
    roster = [dict(id=int(i), name=str(i), team="home" if t == 0 else "away", position=None, jersey=None)
              for i, t in zip(gp.ids, gp.team)]
    info = {"home": {"id": spec["home"]}, "away": {"id": spec["away"]}}
    return gp, factory, em, ShotLocations(load("events.parquet")), roster, info


def _log(setup, seed, sim):
    gp, factory, em, locs, roster, info = setup
    rec = GameRecorder(seed, sim, info, roster, locs)
    st = play_one(gp, seed, sim, factory, em, recorder=rec)
    return rec.to_dict(), st


def test_same_seed_identical_log(setup):
    a, _ = _log(setup, 42, 3)
    b, _ = _log(setup, 42, 3)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c, _ = _log(setup, 43, 3)
    assert json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True)


def test_recording_does_not_change_results(setup):
    gp, factory, em, *_ = setup
    box, teams = simulate(gp, n_sims=5, seed=42, coach_factory=factory, endgame=em)
    for sim in range(5):
        log, st = _log(setup, 42, sim)
        row = teams[teams.sim == sim].iloc[0]
        assert (log["final_score"]["home"], log["final_score"]["away"]) == (row.home, row.away)
        assert np.allclose(st.box[:, 0], box[box.sim == sim].pts.to_numpy())


def test_log_is_consistent(setup):
    log, st = _log(setup, 7, 0)
    events = [e for p in log["possessions"] for e in p["events"]]
    pts = {"home": 0, "away": 0}
    for e in events:
        if e["type"] == "shot" and e["made"]:
            pts[e["team"]] += 3 if e["shot_type"] == "3PT" else 2
        if e["type"] == "free_throw" and e["made"]:
            pts[e["team"]] += 1
    assert pts == log["final_score"]
    assert events[-1]["score"] == [log["final_score"]["home"], log["final_score"]["away"]]
    assert all(0 <= e["x"] <= 50 and 0 <= e["y"] <= 47 for e in events if e["type"] == "shot")
    assert [e["i"] for e in events] == list(range(len(events)))


def test_engine_headless_imports_no_viewer_code():
    code = ("import sys, nbasim.pipeline, nbasim.sim.engine, nbasim.sim.run; "
            "bad = [m for m in sys.modules if m.startswith(('nbasim.viewer', 'fastapi', 'uvicorn'))]; "
            "print(bad); sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0

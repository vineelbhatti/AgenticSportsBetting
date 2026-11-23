"""Invariants every simulated game must satisfy, using a small model fit on cached data."""
import numpy as np
import pandas as pd
import pytest

from nbasim import config
from nbasim.model.endgame import fit_endgame_model
from nbasim.model.player import fit_player_model
from nbasim.model.team import fit_team_model
from nbasim.sim.coach import RuleCoach
from nbasim.sim.engine import S, Engine
from nbasim.sim.games import game_spec
from nbasim.sim.params import GameParams

SEASON = "2021-22"
D = config.PROCESSED_DIR / SEASON
pytestmark = pytest.mark.skipif(not (D / "actions.parquet").exists(), reason="no processed data")


@pytest.fixture(scope="module")
def setup():
    games = pd.read_parquet(D / "games.parquet").sort_values("date")
    ids = set(games.game_id.iloc[:150])
    load = lambda f: (x := pd.read_parquet(D / f))[x.game_id.isin(ids)]
    a, r, f, p = load("actions.parquet"), load("rebounds.parquet"), load("fouls.parquet"), load("possessions.parquet")
    pm = fit_player_model(a, r)
    tm = fit_team_model(a, f)
    em = fit_endgame_model(p, a, f, dict(zip(pm.players.tolist(), pm.ft)))
    spec = game_spec(SEASON, games.game_id.iloc[200])
    return pm, tm, em, spec


def test_game_invariants(setup):
    pm, tm, em, spec = setup
    gp = GameParams.build(pm, tm, spec["home_ids"], spec["away_ids"], spec["home"], spec["away"])
    rng = np.random.default_rng(0)
    for _ in range(20):
        g = gp.draw(rng)
        eng = Engine(g, RuleCoach(g, spec["starters"], spec["target_min"]), rng, endgame=em)
        st = eng.play()
        box = st.box
        for team in (0, 1):
            rows = gp.team == team
            assert box[rows, S["pts"]].sum() == st.score[team]
            assert box[rows, S["pts"]].sum() == (2 * (box[rows, S["fgm"]] - box[rows, S["fg3m"]]).sum()
                                                 + 3 * box[rows, S["fg3m"]].sum() + box[rows, S["ftm"]].sum())
            secs = 2880 + 300 * max(0, st.period - 4)
            assert abs(box[rows, S["sec"]].sum() - 5 * secs) < 1e-6
            assert len(set(st.on[team])) == 5
        assert st.score[0] != st.score[1]  # no ties
        assert (box[:, S["fgm"]] <= box[:, S["fga"]]).all()
        assert (box[:, S["ftm"]] <= box[:, S["fta"]]).all()
        assert (box[:, S["pf"]] <= 6).all()

"""Check the parser against official box scores on whatever games are cached."""
import pandas as pd
import pytest

from nbasim import config
from nbasim.data.parse import box_from_events, load_raw, parse_game, shot_zone

CACHED = sorted((config.RAW_DIR / "2025-26" / "box").glob("*.parquet"))[:20]


def test_shot_zones():
    assert shot_zone(0, 10, 1, 2) == "rim"
    assert shot_zone(-230, 20, 23, 3) == "corner3"
    assert shot_zone(0, 250, 25, 3) == "above3"
    assert shot_zone(50, 100, 11, 2) == "paint"
    assert shot_zone(150, 100, 18, 2) == "mid"


@pytest.mark.skipif(not CACHED, reason="no cached games")
@pytest.mark.parametrize("path", CACHED, ids=lambda p: p.stem)
def test_box_matches(path):
    pbp, rot, box = load_raw("2025-26", path.stem)
    g = parse_game(pbp, rot, box)
    mine = box_from_events(g.events)
    official = box.set_index("personId").rename(
        columns={"points": "pts", "reboundsTotal": "reb", "assists": "ast", "threePointersMade": "fg3m",
                 "steals": "stl", "blocks": "blk", "turnovers": "tov", "fieldGoalsAttempted": "fga"}
    )
    for stat in ["pts", "reb", "ast", "fg3m", "stl", "blk", "tov", "fga"]:
        o = official[stat]
        m = mine[stat].reindex(o.index, fill_value=0) if stat in mine else pd.Series(0, index=o.index)
        bad = (o != m)
        assert not bad.any(), f"{stat} mismatch:\n{pd.DataFrame({'official': o[bad], 'parsed': m[bad]})}"

    # Every event should have exactly 5 players per side.
    sizes = g.events.home_on.map(len).value_counts()
    assert set(sizes.index) == {5}, f"home lineup sizes: {sizes.to_dict()}"
    assert set(g.events.away_on.map(len).unique()) == {5}

    # Possession points should sum to the final score.
    final = g.events.iloc[-1]
    total = g.possessions.points.sum() + g.possessions.def_points.sum()
    assert total == final.home_score + final.away_score

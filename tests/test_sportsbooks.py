"""Sportsbook odds parsing and pricing (no network: a fixed sample payload)."""
import numpy as np
import pandas as pd

from nbasim.data.sportsbooks import _rows, american_to_decimal, team_lookup
from nbasim.viewer.daily import best, price_books

TEAMS = [{"abbr": "BOS", "name": "Boston Celtics"}, {"abbr": "ATL", "name": "Atlanta Hawks"}]
EVENT = {"bookmakers": [
    {"key": "draftkings", "title": "DraftKings", "markets": [
        {"key": "h2h", "outcomes": [{"name": "Boston Celtics", "price": -200}, {"name": "Atlanta Hawks", "price": 170}]},
        {"key": "spreads", "outcomes": [{"name": "Boston Celtics", "price": -110, "point": -5.5},
                                        {"name": "Atlanta Hawks", "price": -110, "point": 5.5}]},
        {"key": "totals", "outcomes": [{"name": "Over", "price": -110, "point": 230.5}, {"name": "Under", "price": -110, "point": 230.5}]},
        {"key": "totals", "team": "Boston Celtics", "outcomes": [{"name": "Over", "price": 3000, "point": 136.5},
                                                                 {"name": "Under", "price": -5000, "point": 136.5}]},
        {"key": "player_points", "outcomes": [{"name": "Over", "description": "Jayson Tatum", "price": -115, "point": 27.5},
                                              {"name": "Under", "description": "Jayson Tatum", "price": -105, "point": 27.5}]},
    ]},
    {"key": "fanduel", "title": "FanDuel", "markets": [
        {"key": "player_points", "outcomes": [{"name": "Over", "description": "Jayson Tatum", "price": 100, "point": 27.5},
                                              {"name": "Under", "description": "Jayson Tatum", "price": -120, "point": 27.5}]},
    ]},
]}


def sims():
    rng = np.random.default_rng(0)
    n = 4000
    margin = rng.normal(6, 12, n).round()
    margin[margin == 0] = 1
    return {"ATL@BOS": {"margin": margin, "total": rng.normal(232, 14, n).round(),
                        "players": {1: {"name": "Jayson Tatum", "key": "jayson tatum", "team": "home", "play_pct": 1.0,
                                        "stats": {"pts": rng.poisson(30, n), "reb": rng.poisson(8, n), "ast": rng.poisson(5, n),
                                                  "fg3m": rng.poisson(3, n), "pra": rng.poisson(43, n)}}}}}


def test_parse_outcomes():
    df = pd.DataFrame(_rows(EVENT, "ATL", "BOS", team_lookup(TEAMS)))
    assert set(df.market) == {"moneyline", "spread", "total", "pts"}
    assert (df[df.market == "total"].line == 230.5).all()  # team total skipped
    sp = df[df.market == "spread"].set_index("team").line
    assert sp["BOS"] == 5.5 and sp["ATL"] == -5.5  # BOS must win by > 5.5; ATL by > -5.5
    tat = df[(df.market == "pts") & (df.book == "DraftKings")]
    assert set(tat.side) == {"yes", "no"} and (tat.line == 27.5).all()


def test_price_books_devig_and_best_price():
    df = pd.DataFrame(_rows(EVENT, "ATL", "BOS", team_lookup(TEAMS)))
    p = price_books(df, sims())
    over = p[(p.market == "pts") & (p.side == "yes")].iloc[0]
    assert over.book == "FanDuel" and over.price == 100  # best price across books
    # vig-free over prob averaged over books: DK 0.535/(0.535+0.512), FD 0.5/(0.5+0.545)
    dk = (1 / american_to_decimal(-115)) / (1 / american_to_decimal(-115) + 1 / american_to_decimal(-105))
    fd = 0.5 / (0.5 + 1 / american_to_decimal(-120))
    assert abs(over.p_market - (dk + fd) / 2) < 1e-3
    assert abs(over.ev - (over.p_used * 2.0 - 1)) < 1e-3
    assert len(best(p)) >= 1


def test_pickem_apps_and_foreign_books_ignored():
    df = pd.DataFrame(_rows(EVENT, "ATL", "BOS", team_lookup(TEAMS)))
    fake = df[df.book == "FanDuel"].assign(book="PrizePicks", price=500.0)  # absurd price, must not win
    foreign = df[df.book == "FanDuel"].assign(book="Bet9ja", price=400.0)
    p = price_books(pd.concat([df, fake, foreign]), sims())
    assert not p.book.isin(["PrizePicks", "Bet9ja"]).any()

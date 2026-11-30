"""Sportsbook odds (DraftKings, FanDuel, ...) incl. NBA player props, via an odds API.

Providers (same response format, keys in .env):
  propline     https://prop-line.com      PROPLINE_API_KEY  free: 1,000 requests/day
  theoddsapi   https://the-odds-api.com   ODDS_API_KEY      free: 500 credits/month
               (cost per call = markets x regions, so 5 prop markets x 1 region = 5 credits per game)

Flow: list upcoming NBA events -> keep the date's games -> one call for game lines (all games)
-> one call per game for player props. Books post props ~12-24 h before tip.

Output (long, one row per bookmaker outcome):
  market   moneyline | spread | total | pts | reb | ast | fg3m | pra
  away, home, book, player (props), team (moneyline/spread),
  side     'yes' = over / that team covers or wins, 'no' = under
  line     total/prop line; spread: the team must win by MORE than `line` (e.g. -4.5 -> 4.5)
  price    American odds
"""
from __future__ import annotations

import datetime as dt
import os
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from nbasim import config  # noqa: F401  (loads API keys from .env)

ET = ZoneInfo("America/New_York")
PROVIDERS = {
    "propline": {"base": "https://api.prop-line.com/v1", "env": "PROPLINE_API_KEY"},
    "theoddsapi": {"base": "https://api.the-odds-api.com/v4", "env": "ODDS_API_KEY"},
}
SPORT = "basketball_nba"
PROP_MARKETS = {"player_points": "pts", "player_rebounds": "reb", "player_assists": "ast",
                "player_threes": "fg3m", "player_points_rebounds_assists": "pra"}
GAME_MARKETS = {"h2h": "moneyline", "spreads": "spread", "totals": "total"}

# Books you can bet at (US regulated). Override with BET_BOOKS="DraftKings,FanDuel" in .env.
US_BOOKS = ["DraftKings", "FanDuel", "BetMGM", "Caesars", "BetRivers", "Fanatics", "Hard Rock Bet",
            "theScore Bet", "ESPN BET", "bet365"]
# Sharp books and exchanges: used (with the US books) for the market's vig-free probability.
SHARP_BOOKS = ["BetOnline.ag", "LowVig.ag", "Bovada", "Pinnacle", "Novig", "ProphetX", "SX Bet",
               "Polymarket", "Polymarket US", "Betfair Exchange", "Smarkets", "Circa Sports"]
# Pick'em / DFS apps: fixed payouts, not odds. Never used.
DFS_APPS = ["PrizePicks", "Underdog Fantasy", "Sleeper", "Dabble", "ParlayPlay", "DraftKings Pick6",
            "Betr AU", "Thrillzz", "Sportzino", "Fliff", "BetOnline / Bovada Prop Builder"]


def bet_books() -> list[str]:
    env = os.environ.get("BET_BOOKS", "").strip()
    return [b.strip() for b in env.split(",") if b.strip()] if env else US_BOOKS


def consensus_books() -> list[str]:
    return list(dict.fromkeys(bet_books() + SHARP_BOOKS))


def available_provider() -> str | None:
    """First provider with a key set in the environment / .env."""
    return next((p for p, c in PROVIDERS.items() if os.environ.get(c["env"])), None)


class OddsClient:
    def __init__(self, provider: str | None = None, timeout: float = 30):
        self.provider = provider or available_provider()
        if not self.provider:
            raise RuntimeError("no odds API key: set PROPLINE_API_KEY (or ODDS_API_KEY) in .env")
        cfg = PROVIDERS[self.provider]
        self.base, self.key, self.timeout = cfg["base"], os.environ[cfg["env"]], timeout
        self.remaining: str | None = None  # quota left, from response headers when provided

    def get(self, path: str, **params):
        r = requests.get(f"{self.base}{path}", params={"apiKey": self.key, **params}, timeout=self.timeout)
        self.remaining = r.headers.get("x-requests-remaining", self.remaining)
        r.raise_for_status()
        return r.json()


def team_lookup(teams: list[dict]) -> dict[str, str]:
    """Full name / nickname / city variants -> abbreviation ('LA Clippers' -> 'LAC')."""
    out = {}
    for t in teams:
        out[t["name"].lower()] = t["abbr"]
        out[t["name"].split()[-1].lower()] = t["abbr"]  # nickname (Trail Blazers -> 'blazers')
    out["la clippers"] = "LAC"
    out["la lakers"] = "LAL"
    return out


def _abbr(name: str, lookup: dict[str, str]) -> str | None:
    n = (name or "").lower().strip()
    return lookup.get(n) or lookup.get(n.split()[-1] if n else "")


def _rows(event: dict, away: str, home: str, lookup: dict[str, str]) -> list[dict]:
    rows = []
    for bk in event.get("bookmakers", []):
        book = bk.get("title") or bk.get("key")
        for mk in bk.get("markets", []):
            key = mk.get("key")
            # Full-game markets only: skip team totals ("team" set) and halves/quarters ("period").
            if mk.get("team") or mk.get("period") not in (None, "", "game", "full_game"):
                continue
            market = PROP_MARKETS.get(key) or GAME_MARKETS.get(key)
            if not market:
                continue
            for o in mk.get("outcomes", []):
                name, price, point = o.get("name"), o.get("price"), o.get("point")
                if price is None:
                    continue
                row = dict(market=market, away=away, home=home, book=book, player=None, team=None,
                           side=None, line=None, price=float(price), alt=mk.get("line_type") == "alternate")
                if market in PROP_MARKETS.values():
                    if point is None or name not in ("Over", "Under"):
                        continue
                    row.update(player=o.get("description"), side="yes" if name == "Over" else "no", line=float(point))
                elif market == "total":
                    if point is None or name not in ("Over", "Under"):
                        continue
                    row.update(side="yes" if name == "Over" else "no", line=float(point))
                else:  # moneyline / spread: one outcome per team
                    team = _abbr(name, lookup)
                    if team not in (away, home):
                        continue
                    row.update(team=team, side="yes", line=0.0 if market == "moneyline" else -float(point or 0))
                rows.append(row)
    return rows


def fetch_odds(date: str, teams: list[dict], client: OddsClient | None = None, props: bool = True,
               regions: str = "us") -> pd.DataFrame:
    """All bookmaker prices for NBA games on `date` (ET), game lines + player props."""
    client = client or OddsClient()
    lookup = team_lookup(teams)
    events = client.get(f"/sports/{SPORT}/events")
    games = {}
    for e in events:
        tip = dt.datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")).astimezone(ET)
        a, h = _abbr(e.get("away_team"), lookup), _abbr(e.get("home_team"), lookup)
        if tip.date().isoformat() == date and a and h:
            games[e["id"]] = (a, h)
    rows = []
    if games:
        for e in client.get(f"/sports/{SPORT}/odds", regions=regions, markets=",".join(GAME_MARKETS), oddsFormat="american"):
            if e.get("id") in games:
                rows += _rows(e, *games[e["id"]], lookup)
    if props:
        for eid, (a, h) in games.items():
            try:
                e = client.get(f"/sports/{SPORT}/events/{eid}/odds", regions=regions,
                               markets=",".join(PROP_MARKETS), oddsFormat="american")
            except requests.HTTPError:
                continue  # props not posted yet for this game
            rows += _rows(e, a, h, lookup)
    df = pd.DataFrame(rows)
    df.attrs.update(provider=client.provider, remaining=client.remaining, games=len(games))
    return df


def american_to_decimal(a: float) -> float:
    return 1 + (a / 100 if a > 0 else 100 / -a)

"""Best bets of the day: model probabilities from Monte Carlo runs vs. live market prices
(Kalshi contracts and, with an odds API key, sportsbook lines incl. player props).

For every Kalshi market on a game we simulated, both sides are priced:
  model p   = share of sims where that side wins (props: among sims where the player plays)
  market p  = midpoint of the yes bid/ask (the market's own estimate)
  blended p = (model p + market p) / 2  -- our backtests show the books are about as accurate
              as the model, so we never trust the model alone. All edges use the blended p.
  cost      = ask + Kalshi fee (sportsbooks: 1 / decimal odds of the best price across books;
              market p there = vig-free two-sided prices averaged over books)
  EV        = blended p / cost - 1 (return per $1 staked)
  Kelly     = (blended p - cost) / (1 - cost); a quarter of it is shown as the stake.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from nbasim.data.kalshi import fee
from nbasim.data.sportsbooks import american_to_decimal, bet_books, consensus_books

PROP_STATS = ("pts", "reb", "ast", "fg3m", "pra")
LABEL = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3m": "Threes", "pra": "Pts+Reb+Ast"}


def norm_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'\-]", " ", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return " ".join(s.split())


def summarize_game(box: pd.DataFrame, teams: pd.DataFrame, home_ids: list[int], names, n: int) -> dict:
    """Compact per-game sim results: margins, totals, and per-player stat samples."""
    t = teams.sort_values("sim")
    box = box.assign(pra=box.pts + box.reb + box.ast)
    players = {}
    for pid, g in box.groupby("player_id"):
        players[int(pid)] = dict(id=int(pid), name=str(names.get(pid, pid)), key=norm_name(str(names.get(pid, pid))),
                                 team="home" if pid in home_ids else "away", play_pct=g.sim.nunique() / n,
                                 stats={s: g[s].to_numpy() for s in PROP_STATS})
    return dict(margin=(t.home - t.away).to_numpy(), total=(t.home + t.away).to_numpy(), players=players)


def price(markets: pd.DataFrame, sims: dict, min_play: float = 0.95, max_ask: float = 0.97,
          min_ask: float = 0.03, include_alt: bool = False) -> pd.DataFrame:
    """One row per (market, side) we can price. sims: 'AWY@HOM' -> summarize_game(...)."""
    rows = []
    for m in markets.itertuples():
        g = sims.get(f"{m.away}@{m.home}")
        if g is None or m.yes_ask is None or m.no_ask is None:
            continue
        pid = proj = None
        if m.market == "moneyline":
            side_home = m.team == m.home
            p = float(((g["margin"] > 0) if side_home else (g["margin"] < 0)).mean())
            what = f"{m.team} to win"
        elif m.market == "spread":
            margin = g["margin"] if m.team == m.home else -g["margin"]
            p = float((margin > m.line).mean())
            what = f"{m.team} -{m.line:g}"
        elif m.market == "total":
            p = float((g["total"] > m.line).mean())
            what = f"Over {m.line:g} total"
        else:
            key = norm_name(m.player or "")
            pl = next((v for v in g["players"].values() if v["key"] == key), None)
            if pl is None or pl["play_pct"] < min_play:
                continue
            p = float((pl["stats"][m.market] > m.line).mean())
            what = f"{m.player} over {m.line:g} {LABEL[m.market].lower()}"
            pid, proj = pl.get("id"), round(float(pl["stats"][m.market].mean()), 2)
        mid = None if m.yes_bid is None else (m.yes_bid + m.yes_ask) / 2
        if not include_alt and (mid is None or not 0.2 <= mid <= 0.8):
            continue  # Kalshi ladders: keep the rungs near 50/50 (the "main" lines)
        for side, p_side, ask, size in (("yes", p, m.yes_ask, m.yes_ask_size), ("no", 1 - p, m.no_ask, m.no_ask_size)):
            if not (min_ask <= ask <= max_ask) or not size:
                continue
            p_mkt = None if mid is None else (mid if side == "yes" else 1 - mid)
            p_used = p_side if p_mkt is None else (p_side + p_mkt) / 2
            cost = ask + fee(ask)
            rows.append(dict(
                game=f"{m.away}@{m.home}", away=m.away, home=m.home, market=m.market, side=side,
                bet=what if side == "yes" else _negate(what, m),
                player=m.player, team=m.team, line=m.line, ask=ask, cost=round(cost, 4),
                p_model=round(p_side, 4), p_market=None if p_mkt is None else round(p_mkt, 4),
                p_used=round(p_used, 4), edge=round(p_used - cost, 4), ev=round(p_used / cost - 1, 4),
                kelly_q=round(max(0.0, (p_used - cost) / (1 - cost)) / 4, 4),
                size=size, volume=m.volume, ticker=m.ticker, source="kalshi", book="Kalshi",
                price=_american(cost), player_id=pid, proj=proj))
    return pd.DataFrame(rows)


def _american(cost: float) -> int:
    return int(round(-100 * cost / (1 - cost))) if cost >= 0.5 else int(round(100 * (1 - cost) / cost))


def _player(g: dict, name: str | None, min_play: float):
    key = norm_name(name or "")
    pl = next((v for v in g["players"].values() if v["key"] == key), None)
    return pl if pl is not None and pl["play_pct"] >= min_play else None


def price_books(odds: pd.DataFrame, sims: dict, min_play: float = 0.95, min_books: int = 1,
                include_alt: bool = False) -> pd.DataFrame:
    """Sportsbook outcomes vs. the model. Market probability = each book's two-sided prices with
    the vig removed, averaged over US + sharp books; the bet uses the best price among the books
    you can bet at (bet_books). Pick'em apps are ignored.
    Whole-number lines can push (stake back); that is included in EV."""
    if odds.empty:
        return pd.DataFrame()
    o = odds[odds.book.isin(consensus_books())].copy()
    if not include_alt and "alt" in o:
        # Alternate lines sit in the tails, where the model's too-wide ranges create fake edges.
        o = o[~o.alt.fillna(False).astype(bool)]
    if o.empty:
        return pd.DataFrame()
    o["dec"] = o.price.map(american_to_decimal)
    o["imp"] = 1 / o.dec
    # Pair the two sides of each book's market to remove the vig.
    pair = np.where(o.market.isin(["moneyline"]), "",
                    np.where(o.market == "spread", o.line.abs().astype(str), o.line.astype(str)))
    o["pair"] = o.away + o.home + o.market + o.player.fillna("") + pd.Series(pair, index=o.index) + o.book
    o["fair"] = o.imp / o.groupby("pair").imp.transform("sum")
    o.loc[o.groupby("pair").imp.transform("size") != 2, "fair"] = np.nan  # one-sided: no fair price
    keys = ["away", "home", "market", "player", "team", "side", "line"]
    o[["player", "team"]] = o[["player", "team"]].fillna("")
    rows = []
    for k, grp in o.groupby(keys):
        away, home, market, player, team, side, line = k
        g = sims.get(f"{away}@{home}")
        if g is None or len(grp) < min_books:
            continue
        pid = proj = None
        if market in ("moneyline", "spread"):
            m = g["margin"] if team == home else -g["margin"]
            win, push = (m > line).mean(), (m == line).mean()
            what = f"{team} to win" if market == "moneyline" else f"{team} {'-' if line >= 0 else '+'}{abs(line):g}"
        elif market == "total":
            x = g["total"]
            win, push = ((x > line) if side == "yes" else (x < line)).mean(), (x == line).mean()
            what = f"{'Over' if side == 'yes' else 'Under'} {line:g} total"
        else:
            pl = _player(g, player, min_play)
            if pl is None:
                continue
            x = pl["stats"][market]
            pid, proj = pl.get("id"), round(float(x.mean()), 2)
            win, push = ((x > line) if side == "yes" else (x < line)).mean(), (x == line).mean()
            what = f"{player} {'over' if side == 'yes' else 'under'} {line:g} {LABEL[market].lower()}"
        usable = grp[grp.book.isin(bet_books())]  # bet only where you can; consensus uses all
        if usable.empty:
            continue
        best_row = usable.loc[usable.dec.idxmax()]
        dec = float(best_row.dec)
        if not grp.fair.notna().any():
            continue  # no book quotes both sides (e.g. one-sided alt ladders): no market check
        p_mkt = float(grp.fair.mean())
        p_used = (float(win) + p_mkt) / 2
        ev = p_used * dec + float(push) - 1
        b = dec - 1
        kelly = max(0.0, (b * p_used - (1 - p_used - float(push))) / b)
        rows.append(dict(
            game=f"{away}@{home}", away=away, home=home, market=market, side=side, bet=what,
            player=player or None, team=team or None, line=line, ask=round(1 / dec, 4), cost=round(1 / dec, 4),
            p_model=round(float(win), 4), p_market=None if p_mkt is None else round(p_mkt, 4),
            p_used=round(p_used, 4), edge=round(p_used - 1 / dec, 4), ev=round(ev, 4), kelly_q=round(kelly / 4, 4),
            size=None, volume=None, ticker=f"{away}@{home}:{market}:{player}{team}:{side}:{line}",
            source="book", book=str(best_row.book), price=int(best_row.price), n_books=int(usable.book.nunique()),
            player_id=pid, proj=proj))
    return pd.DataFrame(rows)


def _negate(what: str, m) -> str:
    if m.market == "moneyline":
        return f"{m.home if m.team == m.away else m.away} to win (via {m.team} NO)"
    if m.market == "spread":
        return f"{m.team} not to cover -{m.line:g}"
    if m.market == "total":
        return f"Under {m.line:g} total"
    return what.replace(" over ", " under ")


def best(priced: pd.DataFrame, top: int = 60, sort: str = "confidence") -> pd.DataFrame:
    """Positive-EV bets, keeping the best line per (game, market, player/team, side) so a
    ladder of nearby lines doesn't flood the list. sort: 'confidence' = most likely to win
    first (blended probability), 'ev' = biggest expected value first."""
    if priced.empty:
        return priced
    p = priced[priced.ev > 0].copy()
    # Same outcome = same group: "UTA YES" and "DEN NO" on the moneyline both mean UTA wins.
    winner = np.where(p.side == "yes", p.team, np.where(p.team == p.home, p.away, p.home))
    outcome = np.where(p.market == "moneyline", winner, p.player.fillna("") + p.team.fillna("") + p.side)
    p["grp"] = p.game + p.market + pd.Series(outcome, index=p.index).fillna("")
    p = p.sort_values("ev", ascending=False).drop_duplicates("grp").drop(columns="grp")
    key = ["p_used", "ev"] if sort == "confidence" else ["ev", "p_used"]
    return p.sort_values(key, ascending=False).head(top)

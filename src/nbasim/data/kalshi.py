"""Live NBA prices from Kalshi's public market-data API (no account or key needed).

Each Kalshi market is a yes/no contract paying $1. "Over" markets resolve yes when the stat is
greater than floor_strike (e.g. "15+ points" = over 14.5). The ask is what it costs to buy
right now, so it is the price to compare against the model.

Docs: https://docs.kalshi.com (GET /trade-api/v2/markets, public)
"""
from __future__ import annotations

import re

import pandas as pd
import requests

API = "https://api.elections.kalshi.com/trade-api/v2/markets"
SERIES = {
    "KXNBAGAME": "moneyline", "KXNBASPREAD": "spread", "KXNBATOTAL": "total",
    "KXNBAPTS": "pts", "KXNBAREB": "reb", "KXNBAAST": "ast", "KXNBA3PT": "fg3m", "KXNBAPRA": "pra",
}
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
# Kalshi team codes that differ from NBA tricodes.
TEAM_FIX = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "PHO": "PHX", "BRK": "BKN", "UTAH": "UTA", "WSH": "WAS"}


def fee(price: float) -> float:
    """Kalshi taker fee per $1 contract: 7% x P x (1 - P), rounded up to the cent."""
    import math
    return math.ceil(0.07 * price * (1 - price) * 100 - 1e-9) / 100


def _event(event_ticker: str, teams: set[str]):
    """'KXNBATOTAL-26NOV27MEMMIN' -> ('2026-11-27', away 'MEM', home 'MIN')."""
    m = re.match(r"^[A-Z0-9]+-(\d{2})([A-Z]{3})(\d{2})([A-Z]+)$", event_ticker)
    if not m:
        return None
    yy, mon, dd, codes = m.groups()
    date = f"20{yy}-{MONTHS[mon]:02d}-{int(dd):02d}"
    for k in range(2, len(codes) - 1):  # split the two team codes (2-4 letters each)
        a, h = TEAM_FIX.get(codes[:k], codes[:k]), TEAM_FIX.get(codes[k:], codes[k:])
        if a in teams and h in teams:
            return date, a, h
    return None


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fetch_markets(date: str, teams: set[str], timeout: float = 30) -> pd.DataFrame:
    """Open NBA markets for games on `date` (YYYY-MM-DD) with current prices.

    Columns: market (moneyline/spread/total/pts/...), away, home, player (props), team (moneyline /
    spread side), line (over this number = yes), yes_ask, no_ask, yes_bid, ask sizes, volume, ticker.
    """
    rows = []
    for series, kind in SERIES.items():
        cursor = None
        for _ in range(20):  # pages of 1000
            params = {"series_ticker": series, "status": "open", "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            r = requests.get(API, params=params, timeout=timeout)
            r.raise_for_status()
            d = r.json()
            for m in d.get("markets", []):
                ev = _event(m.get("event_ticker", ""), teams)
                if not ev or ev[0] != date:
                    continue
                _, away, home = ev
                sub = m.get("yes_sub_title") or ""
                row = dict(market=kind, away=away, home=home, ticker=m["ticker"], title=m.get("title"),
                           line=_num(m.get("floor_strike")), yes_ask=_num(m.get("yes_ask_dollars")),
                           no_ask=_num(m.get("no_ask_dollars")), yes_bid=_num(m.get("yes_bid_dollars")),
                           yes_ask_size=_num(m.get("yes_ask_size_fp")),  # contracts offered at the ask
                           no_ask_size=_num(m.get("yes_bid_size_fp")),
                           volume=_num(m.get("volume_fp")), player=None, team=None)
                suffix = m["ticker"].rsplit("-", 1)[-1]
                if kind == "moneyline":
                    row["team"] = TEAM_FIX.get(suffix, suffix)
                elif kind == "spread":
                    code = re.match(r"^[A-Z]+", suffix)
                    row["team"] = TEAM_FIX.get(code.group(0), code.group(0)) if code else None
                elif kind != "total":
                    row["player"] = sub.split(":")[0].strip() or None
                rows.append(row)
            cursor = d.get("cursor")
            if not cursor:
                break
    return pd.DataFrame(rows)

"""Your actual Kalshi NBA bets vs. what the model suggested, and what has worked.

Pulls fills + settlements from the Kalshi account (read-only), computes profit per market,
matches each bet to the model's price for that exact market/side just before you bet
(data/picks logs), and compares with the model's full Best bets list (scored by
scripts/score_picks.py -> data/picks/scored_*.csv).

    python scripts/analyze_my_bets.py [--scored data/picks/scored_<dates>.csv]
"""
from __future__ import annotations

import argparse
import glob
import re

import numpy as np
import pandas as pd

from nbasim import config
from nbasim.data.kalshi_trade import KalshiTrader

KIND = {"KXNBAGAME": "moneyline", "KXNBASPREAD": "spread", "KXNBATOTAL": "total", "KXNBAPTS": "pts",
        "KXNBAREB": "reb", "KXNBAAST": "ast", "KXNBA3PT": "fg3m", "KXNBAPRA": "pra",
        "KXNBAASTPROT": "ast (alt series)", "KXNBA3PTPROT": "fg3m (alt series)", "KXMVECROSSCATEGORY": "combo/parlay"}


def pages(t: KalshiTrader, path: str, key: str) -> list[dict]:
    out, cur = [], None
    while True:
        r = t.request("GET", path, params={"limit": 200, **({"cursor": cur} if cur else {})})
        out += r.get(key, [])
        cur = r.get("cursor")
        if not cur:
            return out


def my_positions() -> pd.DataFrame:
    t = KalshiTrader()
    f = pd.DataFrame(pages(t, "/portfolio/fills", "fills"))
    s = pd.DataFrame(pages(t, "/portfolio/settlements", "settlements"))
    for c in ("count_fp", "yes_price_dollars", "no_price_dollars", "fee_cost"):
        f[c] = f[c].astype(float)
    f["px"] = np.where(f.outcome_side == "yes", f.yes_price_dollars, f.no_price_dollars)
    sign = np.where(f.action == "buy", 1, -1)
    f["cash_out"] = sign * f.count_fp * f.px + f.fee_cost  # money spent (sells give money back)
    f["bought"] = np.where(f.action == "buy", f.count_fp, 0)
    f["t"] = pd.to_datetime(f.created_time)
    pos = f.groupby("ticker").agg(side=("outcome_side", "first"), t=("t", "min"), contracts=("bought", "sum"),
                                  spent=("cash_out", "sum"), sold=("action", lambda a: (a == "sell").any()),
                                  buy_px=("px", lambda p: p[f.loc[p.index, "action"] == "buy"].mean())).reset_index()
    s["revenue_dollars"] = s.revenue_dollars.astype(float)
    pos = pos.merge(s[["ticker", "revenue_dollars", "market_result"]], on="ticker", how="left")
    pos["settled"] = pos.market_result.notna()
    pos["profit"] = pos.revenue_dollars.fillna(0) - pos.spent
    pos["won"] = np.where(pos.settled & ~pos.sold, (pos.market_result == pos.side).astype(float), np.nan)
    pos["series"] = pos.ticker.str.extract(r"^(KX[A-Z0-9]+)")[0]
    pos["kind"] = pos.series.map(KIND).fillna(pos.series)
    pos["date"] = pos.t.dt.tz_convert("America/New_York").dt.date.astype(str)
    return pos[pos.series.str.startswith(("KXNBA", "KXMVE"))]


def attach_model(pos: pd.DataFrame) -> pd.DataFrame:
    """The model's view of that exact market+side in the last log snapshot before the bet."""
    logs = []
    for p in sorted(glob.glob(str(config.DATA_DIR / "picks" / "20*.csv"))):
        d = pd.read_csv(p, low_memory=False, usecols=["ticker", "side", "p_model", "p_used", "ev", "cost", "logged_at", "source", "game", "market"])
        logs.append(d[(d.source == "kalshi") & d.ticker.isin(pos.ticker)])
    log = pd.concat(logs, ignore_index=True)
    log["log_t"] = pd.to_datetime(log.logged_at, utc=True)
    rows = []
    for r in pos.itertuples():
        m = log[(log.ticker == r.ticker) & (log.side == r.side) & (log.log_t <= r.t)]
        rows.append(m.loc[m.log_t.idxmax()].to_dict() if len(m) else {})
    m = pd.DataFrame(rows, index=pos.index)[["p_model", "p_used", "ev", "cost"]].add_prefix("model_") if rows else pd.DataFrame(index=pos.index)
    return pos.join(m)


def line(x: pd.DataFrame, name: str, w: int = 26) -> str:
    st = x[x.settled]
    dec = st.won.dropna()
    roi = st.profit.sum() / st.spent.sum() if st.spent.sum() else np.nan
    return (f"{name:<{w}} bets {len(x):>3}  record {int(dec.sum()):>2}-{int(len(dec) - dec.sum()):<2}"
            f"  staked ${st.spent.sum():7.2f}  profit ${st.profit.sum():+7.2f}  ROI {roi:+6.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default=None)
    a = ap.parse_args()
    pos = attach_model(my_positions())
    pos.to_csv(config.DATA_DIR / "picks" / "my_bets.csv", index=False)

    print("=== Your Kalshi NBA bets ===")
    print(line(pos, "All"))
    for k, x in pos.groupby("kind"):
        print(line(x, f"  {k}"))
    print()
    for k, x in pos.groupby("side"):
        print(line(x, f"  side {k.upper()}"))
    bins = pd.cut(pos.buy_px, [0, .45, .55, .62, 1], labels=["<45c (underdog)", "45-55c (coin flip)", "55-62c (fav)", "62c+ (big fav)"])
    for k, x in pos.groupby(bins, observed=True):
        print(line(x, f"  price {k}"))

    has = pos[pos.model_p_model.notna()].copy()
    print(f"\n=== Vs. the model ({len(has)} of {len(pos)} bets were in markets the model priced) ===")
    has["agree"] = has.model_ev > 0
    for k, x in has.groupby("agree"):
        print(line(x, "  model said +EV" if k else "  model said -EV"))
    has["conf"] = pd.cut(has.model_p_used, [0, .5, .55, .6, 1], labels=["<50%", "50-55%", "55-60%", "60%+"])
    for k, x in has.groupby("conf", observed=True):
        print(line(x, f"  model win chance {k}") + f"  (model expected {x.model_p_used.mean():.0%})")
    print(f"  avg model win chance on your bets {has.model_p_used.mean():.1%}, avg model EV {has.model_ev.mean():+.1%}")

    sc = a.scored or max(glob.glob(str(config.DATA_DIR / "picks" / "scored_*.csv")), key=len)
    s = pd.read_csv(sc)
    s = s[s.source == "kalshi"]
    print(f"\n=== The model's Kalshi Best bets over the same days ({sc.split('/')[-1]}) ===")
    print(f"{'':<26} {'share of picks':>14} {'your share':>11}")
    mine = pos.kind.where(~pos.kind.str.contains("alt"), pos.kind.str.split().str[0])
    for k in sorted(set(s.market) | set(mine)):
        print(f"  {k:<24} {np.mean(s.market == k):>14.0%} {np.mean(mine == k):>11.0%}")
    print(f"  {'avg price paid':<24} {s.cost.mean():>14.2f} {pos.buy_px.mean():>11.2f}")
    print(f"  {'avg model win chance':<24} {s.p_used.mean():>14.0%} {has.model_p_used.mean():>11.0%}")
    print("\nModel's Kalshi picks by market (won vs expected, ROI per $1):")
    for k, x in s.groupby("market"):
        print(f"  {k:<10} n={len(x):>4}  won {x[x.result != .5].result.mean():5.1%}  expected {x.p_used.mean():5.1%}  ROI {x.profit.mean():+6.1%}")
    print("By model win chance:")
    for lo, hi in ((0, .4), (.4, .5), (.5, .55), (.55, .6), (.6, 1.01)):
        x = s[(s.p_used >= lo) & (s.p_used < hi)]
        if len(x):
            print(f"  {lo:.0%}-{min(hi, 1):.0%}  n={len(x):>4}  won {x.result.mean():5.1%}  expected {x.p_used.mean():5.1%}  ROI {x.profit.mean():+6.1%}")
    print("\nYour bets:")
    cols = ["date", "kind", "ticker", "side", "buy_px", "spent", "profit", "won", "model_p_used", "model_ev"]
    print(pos.sort_values("t")[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

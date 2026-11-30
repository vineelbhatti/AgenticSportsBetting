"""Place Kalshi orders from your own account (only when you click Bet in the viewer).

Setup (.env, gitignored; key files go in secrets/, also gitignored):
  KALSHI_ENV=demo                      demo (fake money, default) or live
  KALSHI_DEMO_KEY_ID=...               key from https://demo.kalshi.co (separate from live)
  KALSHI_DEMO_KEY_FILE=secrets/kalshi-demo.key
  KALSHI_KEY_ID=...                    live key from kalshi.com -> Account -> API keys
  KALSHI_KEY_FILE=secrets/kalshi.key
  KALSHI_MAX_BET=25                    max $ per order (cost incl. fee)
  KALSHI_MAX_DAY=100                   max $ filled per day (from data/orders/ log)

Orders are limit + immediate-or-cancel: they fill now at your price or better, or not at all,
so nothing rests on the book and a moved market can't fill you at a worse price.
Kalshi V2 orders are on the YES book: buying YES = bid at p; buying NO at q = ask (sell YES) at 1 - q.

Docs: https://docs.kalshi.com (auth: RSA-PSS/Ed25519 over timestamp + method + path).
"""
from __future__ import annotations

import base64
import datetime as dt
import math
import os
import time
import uuid
from pathlib import Path

import pandas as pd
import requests

from nbasim import config

BASES = {"demo": "https://external-api.demo.kalshi.co", "live": "https://api.elections.kalshi.com"}
PREFIX = "/trade-api/v2"
ORDERS_DIR = config.DATA_DIR / "orders"


def env() -> str:
    e = os.environ.get("KALSHI_ENV", "demo").strip().lower()
    return e if e in BASES else "demo"


def limits() -> dict:
    return dict(max_bet=float(os.environ.get("KALSHI_MAX_BET", 25)),
                max_day=float(os.environ.get("KALSHI_MAX_DAY", 100)))


def order_fee(count: int, price: float) -> float:
    """Kalshi taker fee for an order: 7% x C x P x (1 - P), rounded up to the cent."""
    return math.ceil(0.07 * count * price * (1 - price) * 100 - 1e-9) / 100


def sign_text(private_key, text: str) -> str:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    msg = text.encode()
    if isinstance(private_key, Ed25519PrivateKey):
        sig = private_key.sign(msg)
    else:
        sig = private_key.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
                               hashes.SHA256())
    return base64.b64encode(sig).decode()


def to_book(side: str, price: float) -> tuple[str, float]:
    """Our side ('yes'/'no') at a price -> V2 order on the YES book (book side, YES price)."""
    if side == "yes":
        return "bid", price
    if side == "no":
        return "ask", round(1 - price, 4)
    raise ValueError(side)


class KalshiTrader:
    def __init__(self, environment: str | None = None, timeout: float = 15):
        self.env = environment or env()
        pre = "KALSHI_DEMO_" if self.env == "demo" else "KALSHI_"
        self.key_id = os.environ.get(pre + "KEY_ID", "").strip()
        key_file = os.environ.get(pre + "KEY_FILE", "").strip()
        if not self.key_id or not key_file:
            raise RuntimeError(f"Kalshi {self.env} account not set up: add {pre}KEY_ID and {pre}KEY_FILE to .env")
        path = Path(key_file) if Path(key_file).is_absolute() else config.ROOT / key_file
        if not path.exists():
            raise RuntimeError(f"Kalshi key file not found: {key_file}")
        from cryptography.hazmat.primitives import serialization
        self.key = serialization.load_pem_private_key(path.read_bytes(), password=None)
        self.base, self.timeout = BASES[self.env], timeout

    def _headers(self, method: str, path: str) -> dict:
        ts = str(int(time.time() * 1000))
        return {"KALSHI-ACCESS-KEY": self.key_id, "KALSHI-ACCESS-TIMESTAMP": ts,
                "KALSHI-ACCESS-SIGNATURE": sign_text(self.key, ts + method + PREFIX + path.split("?")[0]),
                "content-type": "application/json"}

    def request(self, method: str, path: str, **kw):
        r = requests.request(method, self.base + PREFIX + path, headers=self._headers(method, path),
                             timeout=self.timeout, **kw)
        if not r.ok:
            raise RuntimeError(f"Kalshi {r.status_code}: {r.text[:300]}")
        return r.json()

    # --- account ---
    def balance(self) -> float:
        return self.request("GET", "/portfolio/balance")["balance"] / 100

    def shard_balances(self) -> dict[int, float]:
        """Dollars per exchange shard. Kalshi runs several matching engines; API orders can only
        use money on the market's own shard (NBA = 3), unlike the app, which moves it for you."""
        d = self.request("GET", "/portfolio/balance")
        return {int(b["exchange_index"]): float(b["balance"]) for b in d.get("balance_breakdown", [])}

    def positions(self) -> list[dict]:
        d = self.request("GET", "/portfolio/positions", params={"count_filter": "position", "limit": 200})
        return d.get("market_positions", [])

    def fills(self, limit: int = 50) -> list[dict]:
        return self.request("GET", "/portfolio/fills", params={"limit": limit}).get("fills", [])

    def market(self, ticker: str) -> dict:
        return self.request("GET", f"/markets/{ticker}")["market"]

    def quote(self, ticker: str, side: str) -> dict:
        """Current ask for buying `side` of `ticker` in this environment."""
        m = self.market(ticker)
        ask = float(m.get(f"{side}_ask_dollars") or 0)
        # Size offered at the ask: YES sellers = yes_ask_size; NO sellers = YES buyers (yes_bid_size).
        size = float(m.get("yes_ask_size_fp" if side == "yes" else "yes_bid_size_fp") or 0)
        ok = 0 < ask < 1 and size > 0
        return dict(ticker=ticker, side=side, ask=ask if ok else None, size=size if ok else 0, status=m.get("status"),
                    exchange_index=m.get("exchange_index"),
                    title=m.get("title"), sub=m.get("yes_sub_title"))

    # --- orders ---
    def place(self, ticker: str, side: str, count: int, price: float, note: str = "") -> dict:
        """Buy `count` contracts of `side` at `price` (dollars, 0.01-0.99) or better; IOC.
        Enforces the per-order and per-day limits before sending."""
        count = int(count)
        if count < 1 or not 0.01 <= price <= 0.99:
            raise ValueError("count must be >= 1 and price between 0.01 and 0.99")
        max_cost = round(count * price + order_fee(count, price), 2)
        lim = limits()
        if max_cost > lim["max_bet"]:
            raise ValueError(f"order cost ${max_cost:.2f} is over the per-bet limit ${lim['max_bet']:.0f} (KALSHI_MAX_BET)")
        spent = spent_today(self.env)
        if spent + max_cost > lim["max_day"]:
            raise ValueError(f"would exceed the daily limit: ${spent:.2f} spent + ${max_cost:.2f} > ${lim['max_day']:.0f} (KALSHI_MAX_DAY)")
        book_side, yes_price = to_book(side, price)
        cid = f"nbasim-{uuid.uuid4().hex[:20]}"
        body = dict(ticker=ticker, side=book_side, count=f"{count}.00", price=f"{yes_price:.4f}",
                    time_in_force="immediate_or_cancel", self_trade_prevention_type="taker_at_cross",
                    client_order_id=cid)
        try:
            r = self.request("POST", "/portfolio/events/orders", json=body)
            err = None
        except Exception as e:  # log failures too
            r, err = {}, str(e)
        filled = float(r.get("fill_count") or 0)
        avg = r.get("average_fill_price")
        fee_paid = r.get("average_fee_paid")
        # average_fill_price is on the YES book; convert back to the price of our side.
        avg_side = None if avg is None else (float(avg) if side == "yes" else round(1 - float(avg), 4))
        cost = 0.0 if not filled else round(filled * (avg_side or price) + filled * float(fee_paid or 0), 2)
        rec = dict(time=dt.datetime.now().isoformat(timespec="seconds"), env=self.env, ticker=ticker, side=side,
                   count=count, limit_price=price, max_cost=max_cost, order_id=r.get("order_id"), client_order_id=cid,
                   filled=filled, avg_price=avg_side, cost=cost, error=err, note=note)
        log_order(rec)
        if err:
            raise RuntimeError(err)
        return rec


def _log_path(day: str | None = None) -> Path:
    return ORDERS_DIR / f"{day or dt.date.today().isoformat()}.csv"


def log_order(rec: dict) -> None:
    ORDERS_DIR.mkdir(parents=True, exist_ok=True)
    p = _log_path()
    pd.DataFrame([rec]).to_csv(p, mode="a", header=not p.exists(), index=False)


def orders_today(environment: str | None = None) -> pd.DataFrame:
    p = _log_path()
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    return df[df.env == (environment or env())]


def spent_today(environment: str | None = None) -> float:
    df = orders_today(environment)
    return 0.0 if df.empty else float(df.cost.fillna(0).sum())

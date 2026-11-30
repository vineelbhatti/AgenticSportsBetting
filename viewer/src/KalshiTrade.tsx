// Kalshi account bar + confirm dialog. Orders are placed only from the dialog, as limit +
// immediate-or-cancel at the price you confirm (see src/nbasim/data/kalshi_trade.py).
import { useCallback, useEffect, useState } from "react";
import { createPortal } from "react-dom";
import type { Bet } from "./BestBets";

export interface Account {
  env: "demo" | "live"; ready: boolean; error?: string; balance?: number; shards?: Record<string, number>;
  limits: { max_bet: number; max_day: number }; spent_today: number;
  positions?: { ticker: string; position_fp: string; market_exposure_dollars: string }[];
  orders: { time: string; ticker: string; side: string; count: number; filled: number; avg_price: number | null; cost: number; error: string | null }[];
}

const feeFor = (count: number, p: number) => Math.ceil(0.07 * count * p * (1 - p) * 100 - 1e-9) / 100;

export function useAccount() {
  const [acct, setAcct] = useState<Account | null>(null);
  const load = useCallback(() => { fetch("/api/kalshi/account").then((r) => r.json()).then(setAcct).catch(() => {}); }, []);
  useEffect(() => { load(); const id = window.setInterval(load, 30000); return () => clearInterval(id); }, [load]); // balance every 30 s
  return { acct, reload: load };
}

export function AccountBar({ acct }: { acct: Account | null }) {
  if (!acct) return null;
  return (
    <div className={`card acct-bar rise ${acct.env}`}>
      <span className={`env-badge ${acct.env}`}>{acct.env === "live" ? "LIVE · real money" : "DEMO · fake money"}</span>
      {acct.ready ? (
        <>
          <span>Balance <b>${acct.balance?.toFixed(2)}</b></span>
          {acct.shards && <span title="Kalshi keeps money per exchange; API bets on NBA use exchange 3">NBA (exchange 3) <b className={(acct.shards["3"] ?? 0) < 1 ? "bad-text" : ""}>${(acct.shards["3"] ?? 0).toFixed(2)}</b>{(acct.shards["3"] ?? 0) < 1 && <> · <a href="https://kalshi.com/account/exchange-indexes" target="_blank" rel="noreferrer">move funds</a></>}</span>}
          <span>Today <b>${acct.spent_today.toFixed(2)}</b> / ${acct.limits.max_day.toFixed(0)}</span>
          <span className="muted small">Max ${acct.limits.max_bet.toFixed(0)} per bet · {acct.positions?.length ?? 0} open positions</span>
        </>
      ) : (
        <span className="muted small">Kalshi not connected: {acct.error}</span>
      )}
    </div>
  );
}

export function BetDialog({ bet, acct, bankroll, onClose, onPlaced }: { bet: Bet; acct: Account; bankroll: number; onClose: () => void; onPlaced: () => void }) {
  const [quote, setQuote] = useState<{ ask: number | null; size: number; exchange_index?: number } | null>(null);
  const [qErr, setQErr] = useState<string | null>(null);
  const [limit, setLimit] = useState(bet.ask);
  const kellyCount = Math.max(1, Math.floor((bet.kelly_q * bankroll) / bet.cost));
  const maxCount = Math.max(1, Math.floor(acct.limits.max_bet / (bet.ask * 1.02 + 0.01)));
  const [count, setCount] = useState(Math.min(kellyCount, maxCount));
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    fetch(`/api/kalshi/quote?ticker=${encodeURIComponent(bet.ticker)}&side=${bet.side}`)
      .then((r) => (r.ok ? r.json() : r.json().then((j) => Promise.reject(j.detail))))
      .then((q) => { setQuote(q); if (q.ask != null) setLimit(q.ask); }).catch((e) => setQErr(String(e)));
  }, [bet]);

  const fee = feeFor(count, limit);
  const maxCost = count * limit + fee;
  const overBet = maxCost > acct.limits.max_bet;
  const overDay = acct.spent_today + maxCost > acct.limits.max_day;
  const shard = quote?.exchange_index ?? 3;
  const shardBal = acct.shards ? acct.shards[String(shard)] ?? 0 : acct.balance;
  const overBalance = shardBal != null && maxCost > shardBal;
  const evAtLimit = bet.p_used / (limit + fee / Math.max(count, 1)) - 1;

  const place = () => {
    setBusy(true); setErr(null);
    fetch("/api/kalshi/order", {
      method: "POST", headers: { "content-type": "application/json", "x-nbasim-confirm": "place-order" },
      body: JSON.stringify({ ticker: bet.ticker, side: bet.side, count, price: +limit.toFixed(2), note: bet.bet }),
    }).then((r) => (r.ok ? r.json() : r.json().then((j) => Promise.reject(j.detail))))
      .then((o) => { setResult(o.filled > 0 ? `Filled ${o.filled} of ${o.count} at ${Math.round((o.avg_price ?? limit) * 100)}¢ · cost $${o.cost.toFixed(2)}` : "Not filled: no contracts available at your price (nothing was charged)."); onPlaced(); })
      .catch((e) => {
        const msg = String(e);
        setErr(msg.includes("insufficient_balance")
          ? `Kalshi says your available balance is too low (page shows $${acct.balance?.toFixed(2) ?? "?"}). New deposits can take a few minutes to clear. Nothing was charged.`
          : msg);
        onPlaced(); // refresh the balance either way
      }).finally(() => setBusy(false));
  };

  return createPortal(
    <div className="modal-back" onClick={onClose}>
      <div className="modal card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <span className={`env-badge ${acct.env}`}>{acct.env === "live" ? "LIVE · real money" : "DEMO"}</span>
          <button className="x" onClick={onClose}>×</button>
        </div>
        <h3>{bet.bet}</h3>
        <div className="muted small">{bet.away} @ {bet.home} · Buy <b>{bet.side.toUpperCase()}</b> · <code>{bet.ticker}</code></div>
        <div className="modal-grid">
          <span className="muted">Price on page</span><b>{Math.round(bet.ask * 100)}¢</b>
          <span className="muted">Live ask now</span><b>{quote == null ? (qErr ? "—" : "…") : quote.ask == null ? "no sellers" : `${Math.round(quote.ask * 100)}¢ · ${Math.floor(quote.size)} avail.`}</b>
          <label className="muted">Contracts</label>
          <input type="number" min={1} value={count} onChange={(e) => setCount(Math.max(1, Math.floor(+e.target.value)))} />
          <label className="muted">Max price (¢)</label>
          <input type="number" min={1} max={99} value={Math.round(limit * 100)} onChange={(e) => setLimit(Math.min(99, Math.max(1, Math.round(+e.target.value))) / 100)} />
          <span className="muted">Fee</span><b>${fee.toFixed(2)}</b>
          <span className="muted">Max cost</span><b className={overBet || overDay ? "bad" : ""}>${maxCost.toFixed(2)}</b>
          <span className="muted">Pays if it wins</span><b>${count.toFixed(2)}</b>
          <span className="muted">EV at max price</span><b className={evAtLimit > 0 ? "good" : "bad"}>{(evAtLimit * 100).toFixed(1)}%</b>
        </div>
        <div className="muted small">¼ Kelly suggests {kellyCount} contracts on a ${bankroll} bankroll. Fills now at your max price or better, or not at all.</div>
        {qErr && <div className="error small">Quote: {qErr}</div>}
        {quote && quote.ask == null && <div className="error small">Nobody is selling this side right now{acct.env === "demo" ? " (demo markets are often empty; try a moneyline)" : ""}. An order would not fill.</div>}
        {overBalance && <div className="error small">Costs more than the money on this market's exchange (#{shard}: ${(shardBal ?? 0).toFixed(2)}). Kalshi keeps money per exchange and API bets can't move it; move funds to exchange {shard} at <a href="https://kalshi.com/account/exchange-indexes" target="_blank" rel="noreferrer">kalshi.com → Exchange indexes</a>.</div>}
        {overBet && <div className="error small">Over the ${acct.limits.max_bet} per-bet limit (KALSHI_MAX_BET).</div>}
        {overDay && <div className="error small">Over the ${acct.limits.max_day} daily limit (KALSHI_MAX_DAY).</div>}
        {evAtLimit <= 0 && <div className="error small">No edge at this price.</div>}
        {err && <div className="error small">{err}</div>}
        {result ? (
          <div className="ok-msg">{result}<button className="cta" onClick={onClose}>Done</button></div>
        ) : (
          <button className={`cta ${acct.env === "live" ? "live" : ""}`} disabled={busy || overBet || overDay || overBalance || !acct.ready || !quote || quote.ask == null} onClick={place}>
            {busy ? <span className="spinner" /> : `Confirm: buy ${count} ${bet.side.toUpperCase()} · up to $${maxCost.toFixed(2)}`}
          </button>
        )}
      </div>
    </div>,
    document.body,
  );
}

// "Best bets of the day": simulate the whole slate, then rank live Kalshi markets by expected
// value using a 50/50 blend of model and market probability (see src/nbasim/viewer/daily.py).
import { useCallback, useEffect, useMemo, useState } from "react";
import { CountUp, TeamLogo, fmtOdds, pct } from "./Markets";
import type { SlateGame, TeamInfo } from "./types";
import { AccountBar, BetDialog, useAccount } from "./KalshiTrade";
import { PlayerLog, type PlayerLogTarget } from "./PlayerLog";

export interface Bet {
  game: string; away: string; home: string; market: string; side: "yes" | "no"; bet: string;
  player: string | null; team: string | null; line: number | null; ask: number; cost: number;
  p_model: number; p_market: number | null; p_used: number; edge: number; ev: number; kelly_q: number;
  size: number | null; volume: number | null; ticker: string;
  source: "kalshi" | "book"; book: string; price: number; n_books?: number;
  player_id?: number | null; proj?: number | null;
}
interface Daily {
  date: string; status: "idle" | "running" | "done"; done: number; total: number; n: number | null;
  errors: string[]; bets: Bet[]; markets: number; priced?: number; prices_at?: string; market_counts?: Record<string, number>;
  odds_provider?: string | null; odds_remaining?: string | null; book_rows?: number; book_counts?: Record<string, number>;
  books?: string[]; book_prices_at?: string; started?: { game: string; status: string }[];
}

const MARKET_LABEL: Record<string, string> = { moneyline: "Moneyline", spread: "Spread", total: "Total", pts: "Points", reb: "Rebounds", ast: "Assists", fg3m: "Threes", pra: "PRA" };
const FILTERS = [["all", "All"], ["game", "Game lines"], ["props", "Player props"]] as const;
const americanOfPrice = (c: number) => (c >= 0.5 ? Math.round((-100 * c) / (1 - c)) : Math.round((100 * (1 - c)) / c));

// "Sweet spot": the kind of bet that has worked in your Kalshi history (scripts/analyze_my_bets.py,
// Nov 27 - Dec 15: favorites priced 55c+ went 22-4; bets the model gave >= 60% went 15-5; coin flips
// at 45-55c went 6-11). Only highlighted; nothing is hidden.
const SWEET_P = 0.6, SWEET_COST = 0.55;
export const isSweet = (b: { p_used: number; cost: number }) => b.p_used >= SWEET_P && b.cost >= SWEET_COST;

export function BestBets({ slate, teams, onOpenGame }: { slate: SlateGame[]; teams: TeamInfo[]; onOpenGame: (away: string, home: string) => void }) {
  const dates = useMemo(() => [...new Set(slate.map((g) => g.date))], [slate]);
  const [date, setDate] = useState<string | null>(null);
  const [n, setN] = useState(1000);
  const [data, setData] = useState<Daily | null>(null);
  const [filter, setFilter] = useState<(typeof FILTERS)[number][0]>("all");
  const [minEv, setMinEv] = useState(3);
  const [minSize, setMinSize] = useState(50);
  const [bankroll, setBankroll] = useState(1000);
  const [maxOdds, setMaxOdds] = useState(250);
  const [alt, setAlt] = useState(false);
  const [sort, setSort] = useState<"confidence" | "ev">("confidence");
  const [err, setErr] = useState<string | null>(null);
  const { acct, reload: reloadAcct } = useAccount();
  const [betting, setBetting] = useState<Bet | null>(null);
  const [logFor, setLogFor] = useState<PlayerLogTarget | null>(null);
  const openLog = (b: Bet, e: React.MouseEvent) => {
    e.stopPropagation();
    if (!b.player_id || b.line == null) return;
    setLogFor({ id: b.player_id, name: b.player ?? "", abbr: "", color: "", colorOf: color, stat: b.market, line: b.line, home: b.home, away: b.away,
                proj: b.proj == null ? undefined : { stat: b.market, mean: b.proj, line: b.line, pOver: b.side === "yes" ? b.p_model : 1 - b.p_model } });
  };
  const day = date ?? dates[0] ?? null;
  const color = (abbr: string) => teams.find((t) => t.abbr === abbr)?.color ?? "#334";

  const load = useCallback(() => {
    if (!day) return;
    fetch(`/api/daily?date=${day}&alt=${alt}&sort=${sort}&top=120`).then((r) => (r.ok ? r.json() : Promise.reject(r.statusText))).then(setData).catch((e) => setErr(String(e)));
  }, [day, alt, sort]);
  useEffect(() => { setData(null); load(); }, [load]);
  // Poll while the slate is simulating; refresh prices every minute after.
  useEffect(() => {
    if (!data) return;
    const id = window.setTimeout(load, data.status === "running" ? 2500 : 60000);
    return () => clearTimeout(id);
  }, [data, load]);

  const run = () => {
    if (!day) return;
    setErr(null);
    fetch("/api/daily/run", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ date: day, n }) })
      .then((r) => (r.ok ? r.json() : r.text().then((t) => Promise.reject(t)))).then(() => load()).catch((e) => setErr(String(e)));
  };

  const bets = useMemo(() => (data?.bets ?? []).filter((b) =>
    b.ev * 100 >= minEv && (b.source === "book" || (b.size ?? 0) >= minSize) &&
    Math.abs(b.source === "book" ? b.price : americanOfPrice(b.cost)) <= Math.max(maxOdds, 100) &&
    (filter === "all" || (filter === "game") === ["moneyline", "spread", "total"].includes(b.market))), [data, filter, minEv, minSize]);
  const games = day ? slate.filter((g) => g.date === day) : [];
  const isProp = (k: string) => !["moneyline", "spread", "total"].includes(k);
  const propsOpen = [...Object.keys(data?.market_counts ?? {}), ...Object.keys(data?.book_counts ?? {})].some(isProp);
  const priceText = (b: Bet) => (b.source === "book" ? b.book : `Kalshi ${Math.round(b.ask * 100)}¢ + fee`);

  return (
    <div className="bets-page">
      <div className="card bets-head rise">
        <div>
          <div className="card-title"><span className="live-dot" /> Best bets of the day</div>
          <h2 className="bets-title">Model vs. live market prices</h2>
          <p className="muted small">Every game on the slate is simulated with the official injury report, then every open Kalshi market and sportsbook line (incl. player props) is priced. Ranked by how likely each bet is to win (or by value), among bets with a positive expected value after fees and vig.</p>
        </div>
        <div className="bets-controls">
          <div className="seg">
            {dates.map((d) => (
              <button key={d} className={d === day ? "on" : ""} onClick={() => setDate(d)}>
                {new Date(`${d}T12:00:00`).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" })}
              </button>
            ))}
          </div>
          <label className="field">Sims/game <input type="number" value={n} step={500} min={100} max={20000} onChange={(e) => setN(+e.target.value)} /></label>
          <button className="cta" onClick={run} disabled={!day || data?.status === "running"}>
            {data?.status === "running" ? <span className="spinner" /> : data?.status === "done" ? "Re-run slate" : `Simulate ${games.length} games`}
          </button>
        </div>
      </div>

      {data?.status === "running" && (
        <div className="card progress-card rise">
          <div className="progress-row"><span>Simulating the slate…</span><b>{data.done} / {data.total} games</b></div>
          <div className="progress"><span style={{ width: `${(data.done / Math.max(data.total, 1)) * 100}%` }} /></div>
          <div className="progress-games">
            {games.map((g, i) => (
              <span key={g.id} className={`pg ${i < data.done ? "ok" : i === data.done ? "now" : ""}`}><TeamLogo abbr={g.away} size={18} /><TeamLogo abbr={g.home} size={18} /></span>
            ))}
          </div>
        </div>
      )}
      <AccountBar acct={acct} />
      {betting && acct && <BetDialog bet={betting} acct={acct} bankroll={bankroll} onClose={() => setBetting(null)} onPlaced={reloadAcct} />}
      {logFor && <PlayerLog t={logFor} onClose={() => setLogFor(null)} />}
      {err && <div className="error card">{err}</div>}
      {data?.errors?.length ? <div className="error card small">{data.errors.join(" · ")}</div> : null}
      {data?.started?.length ? (
        <div className="muted small started-note">Started games are hidden (their prices already reflect the score): {data.started.map((g) => `${g.game} (${g.status})`).join(" · ")}</div>
      ) : null}

      {data?.status === "idle" && (
        <div className="card empty-state rise">
          <h3>{games.length} games on this slate</h3>
          <p className="muted">Simulate every game ({n.toLocaleString()} sims each, ~10–20 s per game), then compare against live Kalshi prices.</p>
          <div className="slate-logos">{games.map((g) => <span key={g.id}><TeamLogo abbr={g.away} size={26} /><TeamLogo abbr={g.home} size={26} /></span>)}</div>
        </div>
      )}

      {data && data.done > 0 && (
        <>
          <div className="bets-stats rise">
            <div className="stat"><span className="muted small">Games simulated</span><b><CountUp value={data.done} /></b></div>
            <div className="stat"><span className="muted small">Kalshi markets</span><b><CountUp value={data.markets} /></b></div>
            {data.odds_provider ? (
              <div className="stat"><span className="muted small">Sportsbook prices ({data.odds_provider})</span>
                <b><CountUp value={data.book_rows ?? 0} /></b>
                <span className="muted small">{(data.books ?? []).slice(0, 4).join(", ")}{(data.books?.length ?? 0) > 4 ? ` +${data.books!.length - 4}` : ""}{data.odds_remaining ? ` · ${data.odds_remaining} requests left` : ""}</span></div>
            ) : (
              <div className="stat warn-stat"><span className="muted small">Sportsbook props</span><b className="small-b">Add PROPLINE_API_KEY to .env and restart the server</b></div>
            )}
            <div className="stat"><span className="muted small">+EV bets (filtered)</span><b><CountUp value={bets.length} /></b></div>
            <div className="stat"><span className="muted small">Prices as of</span><b className="small-b">{data.prices_at ?? "—"}</b></div>
            {!propsOpen && <div className="stat warn-stat"><span className="muted small">Player props</span><b className="small-b">Not posted yet: books list them ~12–24 h before tip</b></div>}
          </div>

          <div className="card bets-filters rise">
            <div className="seg" title="Rank by"><button className={sort === "confidence" ? "on" : ""} onClick={() => setSort("confidence")}>Most confident</button><button className={sort === "ev" ? "on" : ""} onClick={() => setSort("ev")}>Best value</button></div>
            <div className="seg">{FILTERS.map(([k, l]) => <button key={k} className={filter === k ? "on" : ""} onClick={() => setFilter(k)}>{l}</button>)}</div>
            <label className="field">Min EV <input type="range" min={0} max={25} value={minEv} onChange={(e) => setMinEv(+e.target.value)} /> <b>{minEv}%</b></label>
            <label className="field">Min liquidity <input type="number" value={minSize} step={50} min={0} onChange={(e) => setMinSize(+e.target.value)} /> contracts</label>
            <label className="field">Odds within ±<input type="number" value={maxOdds} step={50} min={100} onChange={(e) => setMaxOdds(+e.target.value)} /></label>
            <label className="field check"><input type="checkbox" checked={alt} onChange={(e) => setAlt(e.target.checked)} /> Alt lines</label>
            <label className="field">Bankroll $ <input type="number" value={bankroll} step={100} min={0} onChange={(e) => setBankroll(+e.target.value)} /></label>
          </div>

          {bets.length > 0 && (
            <div className="sweet-note small">
              <span className="sweet-badge">★ Sweet spot</span> {bets.filter(isSweet).length} of {bets.length} bets: model win chance ≥ 60% and price ≥ 55¢ (−122 or shorter), the bets that have done best in your Kalshi history.
            </div>
          )}

          {bets.length > 0 && (
            <div className="featured">
              {bets.slice(0, 3).map((b, i) => (
                <button key={b.ticker + b.side} className={`feature-card rise ${isSweet(b) ? "sweet" : ""}`} style={{ animationDelay: `${i * 90}ms`, "--away-c": color(b.away), "--home-c": color(b.home) } as React.CSSProperties}
                        onClick={() => onOpenGame(b.away, b.home)}>
                  <div className="fc-top"><span className="rank">#{i + 1}</span><span className="fc-game"><TeamLogo abbr={b.away} size={20} /> {b.away} @ {b.home} <TeamLogo abbr={b.home} size={20} /></span><span className="tag">{MARKET_LABEL[b.market]}</span></div>
                  {isSweet(b) && <span className="sweet-badge">★ Sweet spot</span>}
                  <div className="fc-bet">{b.bet}{b.player_id ? <span className="log-link" role="button" onClick={(e) => openLog(b, e)}>Last games ›</span> : null}</div>
                  <div className="fc-price"><span>{fmtOdds(b.source === "book" ? b.price : americanOfPrice(b.cost))}</span><span className="muted small">{priceText(b)}{b.n_books ? ` · best of ${b.n_books}` : ""}</span></div>
                  <ProbBars b={b} />
                  <div className="fc-foot">
                    <span className="ev"><CountUp value={b.p_used * 100} decimals={0} />% to win <span className="muted small">· +{(b.ev * 100).toFixed(1)}% EV</span></span>
                    <span className="muted small">¼ Kelly: <b>{pct(b.kelly_q)}</b> · ${(b.kelly_q * bankroll).toFixed(0)}</span>
                    {b.source === "kalshi" && <span className="bet-btn" role="button" onClick={(e) => { e.stopPropagation(); setBetting(b); }}>Bet</span>}
                  </div>
                </button>
              ))}
            </div>
          )}

          <div className="card rise" style={{ animationDelay: "200ms" }}>
            <div className="bets-cols muted small"><span>Bet</span><span>Market</span><span>Price</span><span>Model</span><span>Market</span><span>Win chance</span><span>EV</span><span>¼ Kelly</span><span /></div>
            {bets.length === 0 && <div className="muted empty-row">No bets pass the filters.</div>}
            {bets.map((b, i) => (
              <div className={`bets-row ${isSweet(b) ? "sweet" : ""}`} key={b.ticker + b.side} style={{ animationDelay: `${Math.min(i, 20) * 25}ms` }} onClick={() => onOpenGame(b.away, b.home)}>
                <span className="br-bet">
                  <span className="br-stripe" style={{ background: `linear-gradient(180deg, ${color(b.away)}, ${color(b.home)})` }} />
                  <span><b>{isSweet(b) && <span className="sweet-star" title="Sweet spot: win chance ≥ 60% and price ≥ 55¢">★ </span>}{b.bet}</b><span className="muted small">{b.away} @ {b.home}{b.player_id ? <> · <button className="log-link" onClick={(e) => openLog(b, e)}>Last games ›</button></> : null}</span></span>
                </span>
                <span className="tag">{MARKET_LABEL[b.market]}</span>
                <span><b>{fmtOdds(b.source === "book" ? b.price : americanOfPrice(b.cost))}</b> <span className="muted small">{b.source === "book" ? b.book : `${Math.round(b.ask * 100)}¢`}</span></span>
                <span>{pct(b.p_model)}</span>
                <span className="muted">{b.p_market == null ? "—" : pct(b.p_market)}</span>
                <span>{pct(b.p_used)}</span>
                <span className="ev">+{(b.ev * 100).toFixed(1)}%</span>
                <span>{pct(b.kelly_q)} <span className="muted small">${(b.kelly_q * bankroll).toFixed(0)}</span></span>
                <span>{b.source === "kalshi" && <button className="bet-btn" onClick={(e) => { e.stopPropagation(); setBetting(b); }}>Bet</button>}</span>
              </div>
            ))}
            <div className="muted small foot">
              <b>How to read this.</b> "Used" = average of the model and the market's probability (Kalshi mid-price, or sportsbook prices with the vig removed, averaged over books); edges and stakes use it, because in backtests the books were about as accurate as the model.
              Kalshi cost includes its fee; sportsbook bets use the best price across books. Player props count only players who play in ≥95% of sims. Every priced market is logged to <code>data/picks/</code> so these picks can be scored later.
              Ranks main lines only by default: alternate lines sit in the tails, where the model's distributions are least reliable.
              <br /><b>Caution:</b> today's edges are mostly underdogs and overs, a sign the model is systematically less confident than the market rather than many independent edges. These are unvalidated against Kalshi; track results before staking real money.
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function ProbBars({ b }: { b: Bet }) {
  return (
    <div className="probbars">
      {([["Model", b.p_model], [b.source === "book" ? "Books (no vig)" : "Kalshi", b.p_market], ["Break-even", b.cost]] as [string, number | null][]).map(([l, p]) => (
        <div className="pb-row" key={l}>
          <span className="muted small">{l}</span>
          <span className="pb-track"><span className={`pb-fill ${l === "Break-even" ? "be" : l === "Model" ? "model" : ""}`} style={{ width: `${(p ?? 0) * 100}%` }} /></span>
          <span className="small">{p == null ? "—" : pct(p)}</span>
        </div>
      ))}
    </div>
  );
}

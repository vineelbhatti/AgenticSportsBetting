// Sportsbook-style panels: game lines, player props board, injury report, team picker.
// All prices are the model's fair (no-vig) prices from the Monte Carlo run.
import { useEffect, useMemo, useRef, useState } from "react";
import { PlayerLog, type PlayerLogTarget } from "./PlayerLog";
import type { BookSide, Ccdf, GameLinesResp, Injury, MonteCarloResult, Side, StatDist, TeamInfo } from "./types";

export const fmtOdds = (o: number | null | undefined) => (o == null ? "—" : o > 0 ? `+${o}` : `${o}`);
export const pct = (p: number) => `${(p * 100).toFixed(1)}%`;
export const americanOf = (p: number) => (p <= 0 || p >= 1 ? null : p >= 0.5 ? Math.round((-100 * p) / (1 - p)) : Math.round((100 * (1 - p)) / p));

/** Number that counts up to its value. */
export function CountUp({ value, decimals = 0, prefix = "", suffix = "" }: { value: number; decimals?: number; prefix?: string; suffix?: string }) {
  const [shown, setShown] = useState(value);
  const from = useRef(value);
  useEffect(() => {
    const start = performance.now(), a = from.current, b = value;
    let raf = 0;
    const step = (now: number) => {
      const k = Math.min(1, (now - start) / 700);
      const e = 1 - Math.pow(1 - k, 3);
      setShown(a + (b - a) * e);
      if (k < 1) raf = requestAnimationFrame(step);
      else from.current = b;
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [value]);
  return <>{prefix}{shown.toFixed(decimals)}{suffix}</>;
}

export function TeamLogo({ abbr, size = 28 }: { abbr: string; size?: number }) {
  return <img className="team-logo" src={`/api/logo/${abbr}`} alt="" width={size} height={size} loading="lazy" />;
}

export function TeamPicker({ teams, value, onChange, label }: { teams: TeamInfo[]; value: string; onChange: (a: string) => void; label: string }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);
  const t = teams.find((x) => x.abbr === value);
  return (
    <div className="picker" ref={ref}>
      <button className="picker-btn" onClick={() => setOpen((o) => !o)} aria-haspopup="listbox" aria-expanded={open} aria-label={label}>
        <span className="picker-label">{label}</span>
        {t && <TeamLogo abbr={t.abbr} size={26} />}
        <span className="picker-name">{t?.name ?? value}</span>
        <span className="chev">▾</span>
      </button>
      {open && (
        <ul className="picker-menu" role="listbox">
          {teams.map((x) => (
            <li key={x.abbr} role="option" aria-selected={x.abbr === value} className={x.abbr === value ? "sel" : ""}
                onClick={() => { onChange(x.abbr); setOpen(false); }}>
              <TeamLogo abbr={x.abbr} size={22} /><span>{x.name}</span><span className="muted">{x.abbr}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function OddsButton({ top, odds, p, highlight }: { top: string; odds: number | null; p: number; highlight?: boolean }) {
  return (
    <div className={`odds-btn ${highlight ? "fav" : ""}`}>
      <span className="odds-top">{top}</span>
      <span className="odds-price">{fmtOdds(odds)}</span>
      <span className="odds-p">{pct(p)}</span>
      <span className="odds-fill" style={{ width: `${p * 100}%` }} />
    </div>
  );
}

const decOf = (a: number) => (a > 0 ? 1 + a / 100 : 1 + 100 / -a);
/** P(X > line) from a {lo, p: P(X >= lo + i)} table. */
export const ccdfOver = (c: Ccdf, line: number) => { const i = Math.floor(line) + 1 - c.lo; return i <= 0 ? 1 : i >= c.p.length ? 0 : c.p[i]; };

const BOOK_CODE: Record<string, string> = {
  DraftKings: "DK", FanDuel: "FD", BetMGM: "MGM", Caesars: "CZR", BetRivers: "BR", Fanatics: "FAN",
  "Hard Rock Bet": "HR", "theScore Bet": "TS", "ESPN BET": "ESPN", bet365: "365", Kalshi: "Kalshi",
};

/** Real market price for one side, with the model's expected value at that price. */
export function MarketChip({ side, p }: { side: BookSide | null | undefined; p: number }) {
  if (!side) return null;
  const ev = p * decOf(side.price) - 1;
  return (
    <div className={`mchip ${ev > 0.02 ? "pos" : ev < -0.02 ? "neg" : ""}`} title={`${side.book} · model ${(p * 100).toFixed(1)}% · best of ${side.n_books} book(s)`}>
      <span>{fmtOdds(side.price)}</span><span className="mchip-book" title={side.book}>{BOOK_CODE[side.book] ?? side.book}</span>
      <span className="mchip-ev">{ev >= 0 ? "+" : ""}{(ev * 100).toFixed(1)}%</span>
    </div>
  );
}

export function GameLines({ mc, market }: { mc: MonteCarloResult; market?: GameLinesResp | null }) {
  const { home, away } = mc.game;
  const m = mc.markets;
  const pAway = m.moneyline.away.p, pHome = m.moneyline.home.p;
  const sp = m.spread.home_line;
  const pc = m.spread.p_home_cover;
  const g = market?.game ?? {};
  // Model probabilities at the market's own lines.
  const spMk = g.spread ? ccdfOver(mc.margin_ccdf, g.spread.home_win_by) : null;
  const totMk = g.total ? ccdfOver(mc.total_ccdf, g.total.line) : null;
  return (
    <div className="lines-card card rise">
      <div className="lines-head">
        <span>Game lines</span><span className="muted">Moneyline</span><span className="muted">Spread</span><span className="muted">Total</span>
      </div>
      {([["away", away, pAway], ["home", home, pHome]] as [Side, TeamInfo, number][]).map(([side, t, p]) => (
        <div className="lines-row" key={side} style={{ background: `linear-gradient(90deg, color-mix(in srgb, ${t.color} 30%, transparent), transparent 45%)` }}>
          <div className="lines-team"><TeamLogo abbr={t.abbr} size={30} /><div><b>{t.name}</b><div className="muted small">{side === "home" ? "Home" : "Away"} · avg {mc.mean_score[side]}</div></div></div>
          <div className="cell">
            <OddsButton top="ML" odds={m.moneyline[side].odds} p={p} highlight={p > 0.5} />
            <MarketChip side={g.moneyline?.[side]} p={p} />
          </div>
          <div className="cell">
            <OddsButton top={side === "home" ? `${sp > 0 ? "+" : ""}${sp}` : `${-sp > 0 ? "+" : ""}${-sp}`}
                        odds={americanOf(side === "home" ? pc : 1 - pc)} p={side === "home" ? pc : 1 - pc} />
            {g.spread && spMk != null && (
              <div className="mline"><span className="muted">{side === "home" ? fmtLine(-g.spread.home_win_by) : fmtLine(g.spread.home_win_by)}</span>
                <MarketChip side={g.spread[side]} p={side === "home" ? spMk : 1 - spMk} /></div>
            )}
          </div>
          <div className="cell">
            <OddsButton top={`${side === "away" ? "O" : "U"} ${m.total.line}`}
                        odds={americanOf(side === "away" ? m.total.p_over : 1 - m.total.p_over)}
                        p={side === "away" ? m.total.p_over : 1 - m.total.p_over} />
            {g.total && totMk != null && (
              <div className="mline"><span className="muted">{side === "away" ? "O" : "U"} {g.total.line}</span>
                <MarketChip side={side === "away" ? g.total.over : g.total.under} p={side === "away" ? totMk : 1 - totMk} /></div>
            )}
          </div>
        </div>
      ))}
      <div className="muted small foot">Buttons: the model's fair prices from {mc.n.toLocaleString()} simulated games · projected total {m.total.mean} · avg margin {home.abbr} {m.spread.mean_margin > 0 ? "+" : ""}{m.spread.mean_margin}.
        {market?.source ? <> Below them: the best real price ({market.source === "kalshi" ? "Kalshi" : `sportsbooks via ${market.source}`}) and the model's expected value at that price.</> : " No real market prices for this game yet."}</div>
    </div>
  );
}

const fmtLine = (x: number) => `${x > 0 ? "+" : ""}${x}`;

export function WinBar({ mc }: { mc: MonteCarloResult }) {
  const pHome = mc.markets.moneyline.home.p;
  const { home, away } = mc.game;
  return (
    <div className="winbar rise">
      <div className="winbar-labels">
        <span><b><CountUp value={(1 - pHome) * 100} decimals={1} suffix="%" /></b> {away.abbr}</span>
        <span className="muted small">Win probability</span>
        <span>{home.abbr} <b><CountUp value={pHome * 100} decimals={1} suffix="%" /></b></span>
      </div>
      <div className="winbar-track">
        <div className="winbar-away" style={{ width: `${(1 - pHome) * 100}%`, background: away.color }} />
        <div className="winbar-home" style={{ width: `${pHome * 100}%`, background: home.color }} />
      </div>
    </div>
  );
}

const PROP_STATS: [string, string][] = [["pts", "Points"], ["reb", "Rebounds"], ["ast", "Assists"], ["fg3m", "3-Pointers"], ["pra", "Pts+Reb+Ast"]];

/** P(X > line) from the "P(X >= k)" table. */
export function pOver(d: StatDist, line: number): number {
  const c = d.ccdf ?? [];
  const k = Math.floor(line) + 1;
  return k < 0 ? 1 : k >= c.length ? 0 : c[k];
}

export function PropsBoard({ mc, market }: { mc: MonteCarloResult; market?: GameLinesResp | null }) {
  const [stat, setStat] = useState("pts");
  const [team, setTeam] = useState<"all" | Side>("all");
  const [q, setQ] = useState("");
  const [lines, setLines] = useState<Record<string, number>>({});
  const [logFor, setLogFor] = useState<PlayerLogTarget | null>(null);
  const players = useMemo(() => mc.players.filter((p) => p.stats.min.mean * p.play_pct >= 10 &&
    (team === "all" || p.team === team) && p.name.toLowerCase().includes(q.toLowerCase())), [mc, team, q]);
  return (
    <div className="card props rise" style={{ animationDelay: "120ms" }}>
      <div className="props-head">
        <div className="seg" role="tablist">
          {PROP_STATS.map(([k, label]) => (
            <button key={k} role="tab" aria-selected={stat === k} className={stat === k ? "on" : ""} onClick={() => setStat(k)}>{label}</button>
          ))}
        </div>
        <div className="props-filters">
          <div className="seg small">
            {(["all", "away", "home"] as const).map((t) => (
              <button key={t} className={team === t ? "on" : ""} onClick={() => setTeam(t)}>{t === "all" ? "All" : mc.game[t].abbr}</button>
            ))}
          </div>
          <input className="search" placeholder="Search player" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
      </div>
      <div className="props-cols muted small"><span>Player</span><span>Projection</span><span>Range (10–90%)</span><span>Line</span><span>Over</span><span>Under</span></div>
      {players.map((p, i) => {
        const d = p.stats[stat];
        const key = `${p.id}:${stat}`;
        const mk = market?.props?.[String(p.id)]?.[stat];
        const line = lines[key] ?? mk?.line ?? d.line ?? Math.floor(d.p50) + 0.5;
        const atMarket = mk && line === mk.line;
        const po = pOver(d, line);
        const lo = d.edges[0], hi = d.edges[d.edges.length - 1];
        const x = (v: number) => `${((v - lo) / Math.max(hi - lo, 1)) * 100}%`;
        return (
          <div className="prop-row" key={key} style={{ animationDelay: `${Math.min(i, 14) * 30}ms` }}>
            <div className="prop-player clickable" title="Show recent games" onClick={() => setLogFor({ id: p.id, name: p.name, abbr: mc.game[p.team].abbr, color: mc.game[p.team].color, stat, line, dists: p.stats, home: mc.game.home.abbr, away: mc.game.away.abbr, pOver })}>
              <span className="avatar" style={{ background: mc.game[p.team].color }}><TeamLogo abbr={mc.game[p.team].abbr} size={20} /></span>
              <div>
                <b>{p.name}</b>
                <div className="muted small">
                  {mc.game[p.team].abbr} · {p.stats.min.mean.toFixed(0)} min
                  {p.status && <span className={`badge ${statusClass(p.status)}`}>{p.status}</span>}
                  {p.play_pct < 0.99 && <span className="muted"> · plays in {pct(p.play_pct)} of sims</span>}
                </div>
              </div>
            </div>
            <div className="prop-proj"><CountUp value={d.mean} decimals={1} /></div>
            <div className="range" title={`10%: ${d.p10} · median: ${d.p50} · 90%: ${d.p90}`}>
              <div className="range-band" style={{ left: x(d.p10), width: `calc(${x(d.p90)} - ${x(d.p10)})`, background: mc.game[p.team].color }} />
              <div className="range-med" style={{ left: x(d.p50) }} />
              <div className="range-line" style={{ left: x(line) }} />
            </div>
            <input className="line-input" type="number" step={1} value={line} aria-label={`${p.name} line`}
                   onChange={(e) => setLines((l) => ({ ...l, [key]: Math.floor(+e.target.value) + 0.5 }))} />
            <div className="cell"><div className={`odds-btn small ${po > 0.55 ? "fav" : ""}`}><span className="odds-top">O {line}</span><span className="odds-price">{fmtOdds(americanOf(po))}</span><span className="odds-p">{pct(po)}</span><span className="odds-fill" style={{ width: `${po * 100}%` }} /></div>{atMarket && <MarketChip side={mk.over} p={po} />}</div>
            <div className="cell"><div className={`odds-btn small ${1 - po > 0.55 ? "fav" : ""}`}><span className="odds-top">U {line}</span><span className="odds-price">{fmtOdds(americanOf(1 - po))}</span><span className="odds-p">{pct(1 - po)}</span><span className="odds-fill" style={{ width: `${(1 - po) * 100}%` }} /></div>{atMarket && <MarketChip side={mk.under} p={1 - po} />}</div>
          </div>
        );
      })}
      {logFor && <PlayerLog t={logFor} onClose={() => setLogFor(null)} />}
      <div className="muted small foot">Click a player for their recent games. Lines default to the sportsbook consensus line when books have posted it (shown with the best real price and the model's EV), otherwise to the model's median. Type any line to see the model's probability and fair price. Probabilities are conditional on the player playing.</div>
    </div>
  );
}

export const statusClass = (s: string) => ({ Out: "out", Doubtful: "doubtful", Questionable: "questionable", Probable: "probable", Available: "probable" } as Record<string, string>)[s] ?? "";

export function InjuryPanel({ injuries, home, away, reports }: { injuries: Injury[]; home: TeamInfo; away: TeamInfo; reports?: Partial<Record<Side, string>> }) {
  return (
    <div className="card injuries rise" style={{ animationDelay: "60ms" }}>
      <div className="card-title"><span className="pulse-dot" /> Injury report</div>
      {(["away", "home"] as Side[]).map((side) => {
        const t = side === "home" ? home : away;
        const rows = injuries.filter((i) => i.team === side);
        return (
          <div key={side} className="inj-team">
            <div className="inj-team-head"><TeamLogo abbr={t.abbr} size={20} /><b>{t.abbr}</b>
              <span className="muted small">{reports?.[side] ? reports[side]!.replace("Injury-Report_", "").replace(".pdf", "").replace(/_/g, " ") : "no report found"}</span></div>
            {rows.length === 0 && <div className="muted small">No players listed</div>}
            {rows.map((r) => (
              <div className="inj-row" key={`${r.team}${r.name}`}>
                <span className={`badge ${statusClass(r.status)}`}>{r.status}</span>
                <span className="inj-name">{r.name}</span>
                <span className="muted small inj-reason">{r.reason.replace("Injury/Illness-", "").replace(/([a-z])([A-Z])/g, "$1 $2")}</span>
                <span className="inj-prob" title="Learned probability he plays">{Math.round(r.play_prob * 100)}%</span>
              </div>
            ))}
          </div>
        );
      })}
      <div className="muted small foot">Out = removed. Others play in each sim with the learned probability for their status.</div>
    </div>
  );
}

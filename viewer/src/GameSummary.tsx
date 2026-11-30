// Simple game view: projected final score, the model's pick on each game line (vs. the books'
// line), its most confident player props, and every player's average simulated stat line.
import { useMemo, useState } from "react";
import { CountUp, TeamLogo, ccdfOver, fmtOdds, pOver, statusClass } from "./Markets";
import { PlayerLog, type PlayerLogTarget } from "./PlayerLog";
import type { GameLinesResp, LiveState, MonteCarloResult, Side } from "./types";

const STAT_NAME: Record<string, string> = { pts: "points", reb: "rebounds", ast: "assists", fg3m: "threes", pra: "pts+reb+ast" };
const pctI = (p: number) => `${Math.round(p * 100)}%`;

interface Pick { label: string; title: string; p: number; detail: string; books?: number | null; price?: string }

function confClass(p: number) { return p >= 0.65 ? "hi" : p >= 0.57 ? "mid" : "lo"; }

// live: re-simulation of a game in progress (no book comparisons; player stats are rest-of-game).
export function GameSummary({ mc, market, live }: { mc: MonteCarloResult; market?: GameLinesResp | null; live?: LiveState }) {
  const [logFor, setLogFor] = useState<PlayerLogTarget | null>(null);
  const { home, away } = mc.game;
  const hs = mc.mean_score.home, as = mc.mean_score.away;
  const g = market?.game ?? {};

  const picks = useMemo<Pick[]>(() => {
    const out: Pick[] = [];
    const ph = mc.markets.moneyline.home.p;
    const fav = ph >= 0.5 ? home : away;
    const pFav = Math.max(ph, 1 - ph);
    const mlBooks = g.moneyline?.p_home_fair == null ? null : ph >= 0.5 ? g.moneyline.p_home_fair : 1 - g.moneyline.p_home_fair;
    out.push({ label: "Winner", title: `${fav.abbr} to win`, p: pFav, detail: `${fav.name} win ${pctI(pFav)} of sims`, books: mlBooks,
               price: fmtOdds(g.moneyline?.[ph >= 0.5 ? "home" : "away"]?.price) });
    if (g.spread) {
      const L = g.spread.home_win_by;  // home must win by more than L
      const pHome = ccdfOver(mc.margin_ccdf, L);
      const homeSide = pHome >= 0.5;
      const t = homeSide ? home : away;
      const line = homeSide ? -L : L;
      const bk = g.spread.p_home_fair == null ? null : homeSide ? g.spread.p_home_fair : 1 - g.spread.p_home_fair;
      out.push({ label: "Spread", title: `${t.abbr} ${line > 0 ? "+" : ""}${line}`, p: Math.max(pHome, 1 - pHome),
                 detail: `Model margin: ${hs >= as ? home.abbr : away.abbr} by ${Math.abs(hs - as).toFixed(1)}`, books: bk,
                 price: fmtOdds(g.spread[homeSide ? "home" : "away"]?.price) });
    }
    if (g.total) {
      const po = ccdfOver(mc.total_ccdf, g.total.line);
      const over = po >= 0.5;
      const bk = g.total.p_over_fair == null ? null : over ? g.total.p_over_fair : 1 - g.total.p_over_fair;
      out.push({ label: "Total", title: `${over ? "Over" : "Under"} ${g.total.line}`, p: Math.max(po, 1 - po),
                 detail: `Model total: ${(hs + as).toFixed(1)}`, books: bk, price: fmtOdds(g.total[over ? "over" : "under"]?.price) });
    }
    return out;
  }, [mc, g, home, away, hs, as]);

  // Most confident props at the books' lines (players who play in >= 95% of sims).
  const props = useMemo(() => {
    const rows: (Pick & { pid: number; stat: string; line: number; team: Side })[] = [];
    for (const p of mc.players) {
      if (p.play_pct < 0.95) continue;
      const mk = market?.props?.[String(p.id)];
      if (!mk) continue;
      for (const [stat, m] of Object.entries(mk)) {
        const d = p.stats[stat];
        if (!d) continue;
        const po = pOver(d, m.line);
        const over = po >= 0.5;
        const bk = m.p_over_fair == null ? null : over ? m.p_over_fair : 1 - m.p_over_fair;
        rows.push({ pid: p.id, stat, line: m.line, team: p.team, label: STAT_NAME[stat] ?? stat,
                    title: `${p.name} ${over ? "over" : "under"} ${m.line} ${STAT_NAME[stat] ?? stat}`, p: Math.max(po, 1 - po),
                    detail: `Model avg ${d.mean.toFixed(1)}`, books: bk, price: fmtOdds((over ? m.over : m.under)?.price) });
      }
    }
    return rows.sort((a, b) => b.p - a.p).slice(0, 6);
  }, [mc, market]);

  const openLog = (pid: number, stat = "pts", line?: number) => {
    const p = mc.players.find((x) => x.id === pid);
    if (!p) return;
    const t = mc.game[p.team];
    setLogFor({ id: p.id, name: p.name, abbr: t.abbr, color: t.color, stat, line: line ?? p.stats[stat]?.line ?? Math.floor(p.stats[stat].p50) + 0.5,
                dists: p.stats, pOver, home: home.abbr, away: away.abbr });
  };

  return (
    <div className="gsum">
      <div className="card gsum-score rise">
        <div className="card-title">{live ? `Projected final from now (${live.status_text}) · ${mc.n.toLocaleString()} sims` : `Projected final · average of ${mc.n.toLocaleString()} simulated games`}</div>
        <div className="gsum-row">
          {([["away", away, as], ["home", home, hs]] as [Side, typeof home, number][]).map(([side, t, s], i) => (
            <div key={side} className={`gsum-team ${(i === 1) === (hs >= as) ? "win" : ""}`} style={{ "--c": t.color } as React.CSSProperties}>
              <TeamLogo abbr={t.abbr} size={44} />
              <div><div className="muted small">{side === "home" ? "Home" : "Away"}</div><b>{t.name}</b></div>
              {live && <span className="gsum-now muted small">now <b>{side === "home" ? live.score[0] : live.score[1]}</b></span>}
              <span className="gsum-pts"><CountUp value={s} decimals={1} /></span>
            </div>
          ))}
        </div>
      </div>

      <div className="card rise" style={{ animationDelay: "60ms" }}>
        <div className="card-title">{live ? "Model pick · from the current score" : "Model picks · game lines"}</div>
        {picks.length === 1 && !live && <div className="muted small">Sportsbook spread/total not posted yet, so only the winner is shown.</div>}
        <div className="pick-grid">{picks.map((k) => <PickCard key={k.label} k={k} />)}</div>
      </div>

      {props.length > 0 && !live && (
        <div className="card rise" style={{ animationDelay: "90ms" }}>
          <div className="card-title">Most confident player props · at the books' lines</div>
          <div className="pick-grid">{props.map((k) => <PickCard key={k.title} k={k} onClick={() => openLog(k.pid, k.stat, k.line)} />)}</div>
        </div>
      )}

      <div className="card rise" style={{ animationDelay: "120ms" }}>
        <div className="card-title">{live ? "Rest of game · average production from now on" : "Average stat lines · click a player for recent games"}</div>
        <div className="statline-grid">
          {(["away", "home"] as Side[]).map((side) => {
            const t = mc.game[side];
            const ps = mc.players.filter((p) => p.team === side && p.stats.min.mean * p.play_pct >= 6).sort((a, b) => b.stats.min.mean - a.stats.min.mean);
            // Team totals over everyone (incl. deep bench hidden from the table), so PTS matches the projected score.
            const tot = (k: string) => mc.players.filter((p) => p.team === side).reduce((s, p) => s + p.stats[k].mean * p.play_pct, 0);
            return (
              <div key={side} className="statline-team">
                <div className="statline-head" style={{ borderColor: t.color }}><TeamLogo abbr={t.abbr} size={22} /><b>{t.abbr}</b><span className="muted small">{t.name}</span></div>
                <table className="statline">
                  <thead><tr><th>Player</th>{!live && <th>MIN</th>}<th>PTS</th><th>REB</th><th>AST</th><th>3PM</th></tr></thead>
                  <tbody>
                    {ps.map((p) => (
                      <tr key={p.id} onClick={() => openLog(p.id)}>
                        <td><span className="sl-name">{p.name}</span>{p.status && <span className={`badge ${statusClass(p.status)}`}>{p.status}</span>}{p.play_pct < 0.95 && <span className="muted small"> plays {pctI(p.play_pct)}</span>}</td>
                        {!live && <td>{p.stats.min.mean.toFixed(0)}</td>}
                        <td><b>{p.stats.pts.mean.toFixed(1)}</b></td>
                        <td>{p.stats.reb.mean.toFixed(1)}</td>
                        <td>{p.stats.ast.mean.toFixed(1)}</td>
                        <td>{p.stats.fg3m.mean.toFixed(1)}</td>
                      </tr>
                    ))}
                    <tr className="sl-total"><td>{live ? "Team (from now)" : "Team"}</td>{!live && <td />}<td><b>{tot("pts").toFixed(1)}</b></td><td>{tot("reb").toFixed(1)}</td><td>{tot("ast").toFixed(1)}</td><td>{tot("fg3m").toFixed(1)}</td></tr>
                  </tbody>
                </table>
              </div>
            );
          })}
        </div>
        <div className="muted small foot">{live
          ? "Live player stats aren't available to this app, so these are points etc. still to come, not final totals. Lineups and minutes so far are estimated from expected minutes."
          : "Averages when the player plays. Team row weights each player by how often he plays."}</div>
      </div>
      {logFor && <PlayerLog t={logFor} onClose={() => setLogFor(null)} />}
    </div>
  );
}

function PickCard({ k, onClick }: { k: Pick; onClick?: () => void }) {
  const agree = k.books == null ? null : k.books >= 0.5;
  return (
    <div className={`pick-card ${onClick ? "clickable" : ""}`} onClick={onClick}>
      <div className="muted small pick-label">{k.label}</div>
      <div className="pick-title">{k.title}</div>
      <div className="pick-conf">
        <span className={`conf ${confClass(k.p)}`}>{pctI(k.p)}</span>
        <span className="pick-bar"><span className={confClass(k.p)} style={{ width: `${k.p * 100}%` }} /></span>
      </div>
      <div className="muted small">{k.detail}{k.price && k.price !== "—" ? ` · best price ${k.price}` : ""}</div>
      {k.books != null && (
        <div className={`small pick-books ${agree ? "agree" : "differ"}`}>
          {agree ? `Books agree (${pctI(k.books)})` : `Books disagree: they give this ${pctI(k.books)}`}
        </div>
      )}
    </div>
  );
}

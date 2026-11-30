// Player game log popup: last 5/10/20 games for a stat as bars against the prop line
// (green = over, red = under), hit rate, L5/L10/season averages, and the model's projection.
import { createPortal } from "react-dom";
import { useEffect, useMemo, useState } from "react";
import { CountUp, TeamLogo, pct } from "./Markets";
import type { StatDist } from "./types";

interface LogGame {
  date: string; opp: string; home: boolean; dnp: boolean; comment: string; min: number;
  pts: number; reb: number; ast: number; fg3m: number; pra: number; fg3a: number; fgm: number; fga: number; pm: number;
}
interface LogResp {
  name: string; team: string; before: string; games: LogGame[]; season_games: number;
  averages: Record<string, { l5: number | null; l10: number | null; season: number | null }>;
}
type Stat = "pts" | "reb" | "ast" | "fg3m" | "pra";
const STATS: [Stat, string][] = [["pts", "Points"], ["reb", "Rebounds"], ["ast", "Assists"], ["fg3m", "3PM"], ["pra", "Pts+Reb+Ast"]];

export interface PlayerLogTarget {
  id: number; name: string; abbr: string; color: string; stat: string; line: number;
  home: string; away: string;
  colorOf?: (abbr: string) => string; // when abbr/color are blank, use the game log's team
  // Markets page: full model distributions. Best bets page: just the bet's projection.
  dists?: Record<string, StatDist>; pOver?: (d: StatDist, line: number) => number;
  proj?: { stat: string; mean: number; line: number; pOver: number };
}

export function PlayerLog({ t, onClose }: { t: PlayerLogTarget; onClose: () => void }) {
  const [data, setData] = useState<LogResp | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [stat, setStat] = useState<Stat>((STATS.find(([k]) => k === t.stat)?.[0]) ?? "pts");
  const [n, setN] = useState(5);
  const [lines, setLines] = useState<Record<string, number>>({ [t.stat]: t.line });
  const [hover, setHover] = useState<number | null>(null);

  useEffect(() => {
    fetch(`/api/player/${t.id}/gamelog?home=${t.home}&away=${t.away}&n=20`)
      .then((r) => (r.ok ? r.json() : r.json().then((j) => Promise.reject(j.detail)))).then(setData).catch((e) => setErr(String(e)));
  }, [t]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);

  const abbr = t.abbr || data?.team || "";
  const color = t.color || (abbr && t.colorOf ? t.colorOf(abbr) : "#334");
  const d = t.dists?.[stat];
  const line = lines[stat] ?? d?.line ?? (d ? Math.floor(d.p50) + 0.5 : 0.5);
  const games = useMemo(() => (data?.games ?? []).slice(0, n).reverse(), [data, n]); // oldest -> newest
  const played = games.filter((g) => !g.dnp);
  const hits = played.filter((g) => g[stat] > line).length;
  const max = Math.max(line * 1.4, ...played.map((g) => g[stat]), 1);
  const avg = data?.averages[stat];
  const pOver = d && t.pOver ? t.pOver(d, line) : t.proj && t.proj.stat === stat && t.proj.line === line ? t.proj.pOver : null;
  const modelMean = d?.mean ?? (t.proj?.stat === stat ? t.proj.mean : null);

  return createPortal(
    <div className="modal-back" onClick={onClose}>
      <div className="modal card plog" onClick={(e) => e.stopPropagation()} style={{ "--team-c": color } as React.CSSProperties}>
        <div className="plog-head">
          <span className="avatar big" style={{ background: color }}>{abbr && <TeamLogo abbr={abbr} size={34} />}</span>
          <div><h3>{t.name}</h3><div className="muted small">{abbr} · {data ? `${data.season_games} games this season` : "…"}</div></div>
          <button className="x" onClick={onClose} aria-label="Close">×</button>
        </div>

        <div className="seg plog-stats">{STATS.map(([k, l]) => <button key={k} className={k === stat ? "on" : ""} onClick={() => setStat(k)}>{l}</button>)}</div>

        <div className="plog-summary">
          <div className="hit">
            <span className={`hit-big ${played.length && hits / played.length >= 0.5 ? "good" : "bad"}`}>{hits}/{played.length}</span>
            <span className="muted small">over {line} in last {n}{played.length < games.length ? ` (${games.length - played.length} DNP)` : ""}</span>
          </div>
          <label className="field">Line <input className="line-input" type="number" step={1} value={line}
                 onChange={(e) => setLines((l) => ({ ...l, [stat]: Math.floor(+e.target.value) + 0.5 }))} /></label>
          <div className="seg small">{[5, 10, 20].map((k) => <button key={k} className={k === n ? "on" : ""} onClick={() => setN(k)}>L{k}</button>)}</div>
        </div>

        {err && <div className="error small">{err}</div>}
        {!data && !err && <div className="muted small">Loading game log…</div>}
        {data && (
          <div className="plog-chart" onMouseLeave={() => setHover(null)}>
            <div className="plog-line" style={{ bottom: `${(line / max) * 100}%` }}><span>{line}</span></div>
            {games.map((g, i) => {
              const v = g[stat];
              const over = v > line;
              return (
                <div key={g.date + i} className="plog-col" onMouseEnter={() => setHover(i)}>
                  <div className="plog-bar-wrap">
                    {g.dnp ? <span className="plog-dnp">DNP</span> : (
                      <div className={`plog-bar ${over ? "over" : "under"}`} style={{ height: `${Math.max((v / max) * 100, 1.5)}%`, animationDelay: `${i * 40}ms` }}>
                        {n <= 10 && <span className="plog-val">{v}</span>}
                      </div>
                    )}
                  </div>
                  <div className="plog-x"><b>{g.home ? "vs" : "@"} {g.opp}</b><span className="muted">{g.date.slice(5).replace("-", "/")}</span></div>
                  {hover === i && (
                    <div className="plog-tip">
                      <b>{g.home ? "vs" : "@"} {g.opp} · {g.date}</b>
                      {g.dnp ? <span>{g.comment || "Did not play"}</span> : (
                        <>
                          <span>{v} {STATS.find(([k]) => k === stat)?.[1].toLowerCase()} · {over ? "over" : "under"} {line}</span>
                          <span className="muted">{g.min.toFixed(0)} min · {g.pts} pts {g.reb} reb {g.ast} ast · {g.fgm}/{g.fga} FG · {g.fg3m}/{g.fg3a} 3P · {g.pm > 0 ? "+" : ""}{g.pm}</span>
                        </>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        <div className="plog-avgs">
          {([["L5 avg", avg?.l5], ["L10 avg", avg?.l10], ["Season", avg?.season]] as [string, number | null | undefined][]).map(([l, v]) => (
            <div key={l} className="stat"><span className="muted small">{l}</span><b>{v == null ? "—" : <CountUp value={v} decimals={1} />}</b></div>
          ))}
          {modelMean != null && <div className="stat model"><span className="muted small">Model tonight</span><b><CountUp value={modelMean} decimals={1} /></b><span className="muted small">{pOver != null && `over ${line}: ${pct(pOver)}`}</span></div>}
        </div>
        <div className="muted small">Bars: green = over the line, red = under. Hover a bar for the full box score. Only games before this matchup are shown.</div>
      </div>
    </div>,
    document.body,
  );
}

import type { Frame } from "./replay";
import { clockText, playerLabel } from "./replay";
import type { Decision, GameLog, MonteCarloResult, Side } from "./types";

export function Scoreboard({ log, frame, nPoss }: { log: GameLog; frame: Frame; nPoss: number }) {
  const { home, away } = log.game;
  const e = frame.event;
  return (
    <div className="scoreboard">
      <TeamScore team={away} score={e.score[1]} active={frame.offense === "away"} />
      <div className="clock">
        <div className="clock-main">{clockText(e.period, e.clock)}</div>
        <div className="muted">Possession {frame.poss + 1} / {nPoss}</div>
      </div>
      <TeamScore team={home} score={e.score[0]} active={frame.offense === "home"} home />
    </div>
  );
}

function TeamScore({ team, score, active, home }: { team: GameLog["game"]["home"]; score: number; active: boolean; home?: boolean }) {
  return (
    <div className={`team-score ${active ? "active" : ""}`}>
      <span className="swatch" style={{ background: team.color }} />
      <span className="abbr">{team.abbr}{home ? "" : " @"}</span>
      <span className="score">{score}</span>
    </div>
  );
}

export function EventFeed({ frames, current, onJump }: { frames: Frame[]; current: number; onJump: (i: number) => void }) {
  const start = Math.max(0, current - 14);
  const rows = frames.slice(start, current + 1).reverse();
  return (
    <ol className="feed" aria-label="Event feed">
      {rows.map((f) => (
        <li key={f.idx} className={f.idx === current ? "now" : ""} onClick={() => onJump(f.idx)}>
          <span className="feed-clock">{clockText(f.event.period, f.event.clock)}</span>
          <span>{f.text}</span>
        </li>
      ))}
    </ol>
  );
}

export function BoxScore({ log, frame }: { log: GameLog; frame: Frame }) {
  return (
    <div className="box">
      {(["away", "home"] as Side[]).map((side) => {
        // Only players who have played so far (or are on the floor) keep the table short.
        const players = log.roster
          .filter((r) => r.team === side && (frame.box[r.id].sec > 0 || frame.onFloor[side].includes(r.id)))
          .sort((a, b) => frame.box[b.id].sec - frame.box[a.id].sec);
        return (
          <table key={side}>
            <thead>
              <tr>
                <th style={{ borderLeft: `4px solid ${log.game[side].color}` }}>{log.game[side].abbr}</th>
                <th>MIN</th><th>PTS</th><th>REB</th><th>AST</th><th>3PM</th><th>PF</th>
              </tr>
            </thead>
            <tbody>
              {players.map((r) => {
                const b = frame.box[r.id];
                const on = frame.onFloor[side].includes(r.id);
                return (
                  <tr key={r.id} className={on ? "on-floor" : b.sec === 0 ? "dim" : ""}>
                    <td>{r.jersey ? `#${r.jersey} ` : ""}{playerLabel(r)}</td>
                    <td>{Math.floor(b.sec / 60)}</td><td>{b.pts}</td><td>{b.reb}</td><td>{b.ast}</td>
                    <td>{b.fg3m}</td><td className={b.pf >= 5 ? "warn" : ""}>{b.pf}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        );
      })}
    </div>
  );
}

const ACTION_TEXT: Record<string, string> = {
  rim: "rim", paint: "paint", mid: "mid", corner3: "corner 3", above3: "above-break 3", tov: "turnover", ft_trip: "draw foul",
};

export function Tooltip({ log, frames, frame, id, x, y }: { log: GameLog; frames: Frame[]; frame: Frame; id: number; x: number; y: number }) {
  const r = log.roster.find((p) => p.id === id)!;
  const b = frame.box[id];
  // Last decision this player was part of (as one of the 5 offensive options).
  let dec: Decision | undefined;
  let decText = "";
  for (let i = frame.idx; i >= 0; i--) {
    const e = frames[i].event as { decision?: Decision };
    if (e.decision && e.decision.players.includes(id)) {
      dec = e.decision;
      decText = frames[i].text;
      break;
    }
  }
  const row = dec ? dec.p[dec.players.indexOf(id)] : null;
  const share = row ? row.reduce((a, c) => a + c, 0) : 0;
  return (
    <div className="tooltip" style={{ left: x + 14, top: y + 14 }}>
      <div className="tt-name">{r.jersey ? `#${r.jersey} ` : ""}{r.name} <span className="muted">{r.position ?? ""} · {log.game[r.team].abbr}</span></div>
      <div>{Math.floor(b.sec / 60)}:{String(Math.floor(b.sec % 60)).padStart(2, "0")} min · {b.pf} fouls · {b.pts} pts</div>
      {row && dec && (
        <>
          <div className="tt-sub">Last decision ({Math.round(share * 100)}% that it was this player's):</div>
          <table className="tt-probs">
            <tbody>
              {dec.actions.map((a, k) => (
                <tr key={a} className={dec!.chosen[0] === id && dec!.chosen[1] === a ? "chosen" : ""}>
                  <td>{ACTION_TEXT[a] ?? a}</td>
                  <td><div className="bar" style={{ width: `${(row[k] / Math.max(share, 1e-9)) * 100}%` }} /></td>
                  <td>{Math.round((row[k] / Math.max(share, 1e-9)) * 100)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="muted tt-foot">{decText}</div>
        </>
      )}
    </div>
  );
}

export function MonteCarloPanel({ mc, onOpen }: { mc: MonteCarloResult; onOpen: (sim: number) => void }) {
  const { counts, edges } = mc.margin_hist;
  const max = Math.max(...counts);
  const w = 100 / counts.length;
  return (
    <div className="mc">
      <div className="mc-head">
        <div><b>{mc.game.home.abbr}</b> wins <b>{mc.home_win_pct}%</b> of {mc.n} sims</div>
        <div className="muted">Avg score {mc.game.away.abbr} {mc.mean_score.away} – {mc.game.home.abbr} {mc.mean_score.home}</div>
      </div>
      <div className="muted small">Home margin distribution</div>
      <svg viewBox="0 0 100 34" className="hist" role="img" aria-label="Margin histogram">
        {counts.map((c, i) => (
          <rect key={i} x={i * w + 0.15} width={w - 0.3} y={30 - (c / max) * 28} height={(c / max) * 28}
                className={edges[i] >= 0 ? "bar-home" : "bar-away"}>
            <title>{`${edges[i]} to ${edges[i + 1]}: ${c} sims`}</title>
          </rect>
        ))}
        <line x1={(-edges[0] / (edges[edges.length - 1] - edges[0])) * 100} x2={(-edges[0] / (edges[edges.length - 1] - edges[0])) * 100} y1={0} y2={30} className="zero" />
        <text x={0} y={33.5} className="axis">{edges[0]}</text>
        <text x={100} y={33.5} className="axis" textAnchor="end">+{edges[edges.length - 1]}</text>
      </svg>
      <table className="mc-players">
        <thead><tr><th>Player</th><th>MIN</th><th>PTS (10–90%)</th><th>REB</th><th>AST</th><th>3PM</th></tr></thead>
        <tbody>
          {mc.players.filter((p) => p.stats.min.mean >= 8).map((p) => (
            <tr key={p.id}>
              <td><span className="swatch small" style={{ background: mc.game[p.team].color }} />{p.name}</td>
              <td>{p.stats.min.mean.toFixed(0)}</td>
              <td>{p.stats.pts.mean.toFixed(1)} <span className="muted">({p.stats.pts.p10}–{p.stats.pts.p90})</span></td>
              <td>{p.stats.reb.mean.toFixed(1)}</td><td>{p.stats.ast.mean.toFixed(1)}</td><td>{p.stats.fg3m.mean.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="muted small">Click a simulated game to replay it</div>
      <div className="sims">
        {mc.sims.map((s) => (
          <button key={s.sim} onClick={() => onOpen(s.sim)} className={s.home > s.away ? "w-home" : "w-away"}
                  title={`Sim ${s.sim}${s.periods > 4 ? " (OT)" : ""}`}>
            {s.away}-{s.home}{s.periods > 4 ? "*" : ""}
          </button>
        ))}
      </div>
    </div>
  );
}

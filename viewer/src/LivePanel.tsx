// Live game panel: shows the current score/clock for a game in progress and, only when the user
// clicks, re-simulates the rest of the game from that point (POST /api/live/simulate).
import { useCallback, useEffect, useState } from "react";
import { GameSummary } from "./GameSummary";
import type { LiveState, MonteCarloResult } from "./types";

export const isLiveStatus = (status?: string) => !!status && /qtr|half|\bot\b|end of|overtime/i.test(status);

export function LivePanel({ home, away, n }: { home: string; away: string; n: number }) {
  const [state, setState] = useState<LiveState | null>(null);
  const [res, setRes] = useState<MonteCarloResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const loadState = useCallback(() => {
    fetch(`/api/live/state?home=${home}&away=${away}`).then((r) => (r.ok ? r.json() : r.json().then((j) => Promise.reject(j.detail))))
      .then(setState).catch((e) => setErr(String(e)));
  }, [home, away]);
  useEffect(() => { loadState(); const id = window.setInterval(loadState, 60000); return () => clearInterval(id); }, [loadState]);

  const run = () => {
    setBusy(true); setErr(null);
    fetch("/api/live/simulate", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ home, away, n, seed: 1 }) })
      .then((r) => (r.ok ? r.json() : r.json().then((j) => Promise.reject(j.detail))))
      .then((r: MonteCarloResult) => { setRes(r); if (r.live) setState(r.live); }).catch((e) => setErr(String(e))).finally(() => setBusy(false));
  };

  const stale = res?.live && state && (res.live.score[0] !== state.score[0] || res.live.score[1] !== state.score[1] || res.live.clock !== state.clock);
  return (
    <div className="live-wrap">
      <div className="card live-bar rise">
        <span className="live-pill"><span className="live-dot" /> LIVE</span>
        {state ? (
          <span className="live-score"><b>{away}</b> {state.score[1]} <span className="muted">–</span> {state.score[0]} <b>{home}</b>
            <span className="muted small"> · {state.status_text}{state.clock > 0 ? ` ${Math.floor(state.clock / 60)}:${String(Math.round(state.clock % 60)).padStart(2, "0")}` : ""}</span></span>
        ) : <span className="muted small">Loading score…</span>}
        <span className="spacer" />
        {stale && <span className="muted small">Score changed since this run</span>}
        <button className="cta" onClick={run} disabled={busy || state?.status !== "live"}>
          {busy ? <span className="spinner" /> : res ? "Re-simulate from now" : "Simulate rest of game"}
        </button>
      </div>
      {err && <div className="error card small">{err}</div>}
      {res && <GameSummary mc={res} live={res.live ?? state ?? undefined} />}
      {!res && <div className="muted small live-note">Runs {n.toLocaleString()} sims of the rest of this game from the current score and clock. It only runs when you click. Pregame projections are below.</div>}
    </div>
  );
}

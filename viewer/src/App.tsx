import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Court } from "./Court";
import { BoxScore, EventFeed, MonteCarloPanel, Scoreboard, Tooltip } from "./Panels";
import { buildFrames, possessionOutcome } from "./replay";
import type { GameLog, MonteCarloResult, TeamInfo } from "./types";
import "./App.css";

const BASE_MS = 900; // one event per 0.9 s at 1x
const OUTCOMES = ["all", "made shot", "missed shot", "turnover", "free throws", "foul"];

export default function App() {
  const [teams, setTeams] = useState<TeamInfo[]>([]);
  const [home, setHome] = useState("BOS");
  const [away, setAway] = useState("NYK");
  const [seed, setSeed] = useState(1);
  const [nSims, setNSims] = useState(1000);
  const [log, setLog] = useState<GameLog | null>(null);
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [filter, setFilter] = useState("all");
  const [mc, setMc] = useState<MonteCarloResult | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [hover, setHover] = useState<{ id: number; x: number; y: number } | null>(null);
  const [chartPlayer, setChartPlayer] = useState<number | null>(null);
  const [realShots, setRealShots] = useState<{ x: number; y: number }[]>([]);
  const [tab, setTab] = useState<"game" | "mc">("game");

  useEffect(() => {
    fetch("/api/teams").then((r) => r.json()).then(setTeams).catch(() => setError("API not reachable: start scripts/serve_viewer.py"));
  }, []);

  const frames = useMemo(() => (log ? buildFrames(log) : []), [log]);
  const frame = frames[Math.min(idx, frames.length - 1)];

  // Possessions that pass the filter, and the frame ranges they cover.
  const possStarts = useMemo(() => {
    const starts: number[] = [];
    frames.forEach((f, i) => { if (i === 0 || frames[i - 1].poss !== f.poss) starts.push(i); });
    return starts;
  }, [frames]);
  const allowed = useMemo(() => {
    if (!log) return new Set<number>();
    return new Set(log.possessions.map((p, i) => (filter === "all" || possessionOutcome(p) === filter ? i : -1)).filter((i) => i >= 0));
  }, [log, filter]);

  const step = useCallback((dir: 1 | -1) => {
    setIdx((i) => {
      let j = i + dir;
      while (j >= 0 && j < frames.length && !allowed.has(frames[j].poss)) j += dir;
      if (j < 0 || j >= frames.length) { setPlaying(false); return i; }
      return j;
    });
  }, [frames, allowed]);

  const jumpPoss = (dir: 1 | -1) => {
    if (!frame) return;
    let p = frame.poss + dir;
    while (p >= 0 && p < possStarts.length && !allowed.has(p)) p += dir;
    if (p >= 0 && p < possStarts.length) setIdx(possStarts[p]);
  };

  // Playback timer
  const ms = BASE_MS / speed;
  const timer = useRef<number | null>(null);
  useEffect(() => {
    if (!playing) return;
    timer.current = window.setTimeout(() => step(1), ms);
    return () => { if (timer.current) clearTimeout(timer.current); };
  }, [playing, idx, ms, step]);

  // Keyboard: space play/pause, arrows step, shift+arrows possession
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT" || (e.target as HTMLElement).tagName === "SELECT") return;
      if (e.key === " ") { e.preventDefault(); setPlaying((p) => !p); }
      if (e.key === "ArrowRight") (e.shiftKey ? jumpPoss(1) : step(1));
      if (e.key === "ArrowLeft") (e.shiftKey ? jumpPoss(-1) : step(-1));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const loadLog = (l: GameLog) => {
    if (l.schema_version !== 1) { setError(`Unsupported log schema_version ${l.schema_version}`); return; }
    setLog(l); setIdx(0); setPlaying(false); setError(null); setChartPlayer(null); setTab("game");
    window.scrollTo({ top: 0 });
  };

  const call = async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setError(null);
    try { await fn(); } catch (e) { setError(String(e)); } finally { setBusy(null); }
  };

  const simulate = () => call("Simulating…", async () => {
    const r = await fetch("/api/simulate", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ home, away, seed }) });
    if (!r.ok) throw new Error(await r.text());
    loadLog(await r.json());
  });

  const runMc = () => call(`Running ${nSims} sims…`, async () => {
    const r = await fetch("/api/montecarlo", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ home, away, seed, n: nSims }) });
    if (!r.ok) throw new Error(await r.text());
    setMc(await r.json());
    setTab("mc");
  });

  const openSim = (sim: number) => call(`Loading sim ${sim}…`, async () => {
    const m = mc!;
    const r = await fetch(`/api/replay?home=${m.game.home.abbr}&away=${m.game.away.abbr}&seed=${m.seed}&sim=${sim}`);
    if (!r.ok) throw new Error(await r.text());
    loadLog(await r.json());
  });

  const onFile = (f: File) => f.text().then((t) => loadLog(JSON.parse(t))).catch((e) => setError(`Could not read log: ${e}`));

  const download = () => {
    if (!log) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(log, null, 1)], { type: "application/json" }));
    a.download = `${log.game.away.abbr}_at_${log.game.home.abbr}_seed${log.seed}_sim${log.sim_index}.json`;
    a.click();
  };

  // Shot chart overlay: this game's shots for one player vs. their real shots.
  useEffect(() => {
    if (chartPlayer == null) { setRealShots([]); return; }
    fetch(`/api/shotchart/${chartPlayer}`).then((r) => (r.ok ? r.json() : { shots: [] })).then((d) => setRealShots(d.shots));
  }, [chartPlayer]);
  const overlay = useMemo(() => {
    if (chartPlayer == null || !log) return null;
    const shots = frames.slice(0, idx + 1).map((f) => f.event).filter((e) => e.type === "shot" && e.shooter === chartPlayer) as Extract<GameLog["possessions"][0]["events"][0], { type: "shot" }>[];
    return {
      made: shots.filter((s) => s.made && s.x != null).map((s) => ({ x: s.x!, y: s.y! })),
      missed: shots.filter((s) => !s.made && s.x != null).map((s) => ({ x: s.x!, y: s.y! })),
      real: realShots,
    };
  }, [chartPlayer, frames, idx, realShots, log]);

  return (
    <div className="app">
      <header>
        <h1>nbasim · court viewer</h1>
        <div className="controls-row">
          <select value={away} onChange={(e) => setAway(e.target.value)} aria-label="Away team">
            {teams.map((t) => <option key={t.abbr}>{t.abbr}</option>)}
          </select>
          <span>@</span>
          <select value={home} onChange={(e) => setHome(e.target.value)} aria-label="Home team">
            {teams.map((t) => <option key={t.abbr}>{t.abbr}</option>)}
          </select>
          <label>seed <input type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} style={{ width: 70 }} /></label>
          <button onClick={simulate} disabled={!!busy}>Simulate game</button>
          <label>N <input type="number" value={nSims} min={10} max={20000} onChange={(e) => setNSims(+e.target.value)} style={{ width: 70 }} /></label>
          <button onClick={runMc} disabled={!!busy}>Monte Carlo</button>
          <label className="file">Load log <input type="file" accept=".json" onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} /></label>
          {log && <button onClick={download}>Save log</button>}
          {busy && <span className="muted">{busy}</span>}
        </div>
        {error && <div className="error">{error}</div>}
      </header>

      <main>
        <section className="left">
          {log && frame ? (
            <>
              <Scoreboard log={log} frame={frame} nPoss={log.possessions.length} />
              <div className="court-wrap" onMouseLeave={() => setHover(null)}>
                <Court log={log} frame={frame} frames={frames} durationMs={ms} overlay={overlay}
                       onHover={(id, e) => setHover(id == null || !e ? null : { id, x: e.clientX, y: e.clientY })} />
                {hover && <Tooltip log={log} frames={frames} frame={frame} id={hover.id} x={hover.x} y={hover.y} />}
              </div>
              <div className="transport">
                <button onClick={() => jumpPoss(-1)} title="Previous possession (shift+←)">⏮</button>
                <button onClick={() => step(-1)} title="Step back (←)">◀</button>
                <button onClick={() => setPlaying((p) => !p)} className="play" title="Play/pause (space)">{playing ? "❚❚" : "▶"}</button>
                <button onClick={() => step(1)} title="Step forward (→)">▶</button>
                <button onClick={() => jumpPoss(1)} title="Next possession (shift+→)">⏭</button>
                <label>speed <input type="range" min={-2} max={3} step={1} value={Math.log2(speed)} onChange={(e) => setSpeed(2 ** +e.target.value)} /> {speed}×</label>
                <label>show <select value={filter} onChange={(e) => setFilter(e.target.value)}>
                  {OUTCOMES.map((o) => <option key={o} value={o}>{o === "all" ? "all possessions" : `possessions ending in ${o}`}</option>)}
                </select></label>
                <label>shot chart <select value={chartPlayer ?? ""} onChange={(e) => setChartPlayer(e.target.value ? +e.target.value : null)}>
                  <option value="">off</option>
                  {log.roster.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
                </select></label>
              </div>
              <Timeline frames={frames} idx={idx} setIdx={setIdx} allowed={allowed} log={log} />
            </>
          ) : (
            <div className="empty">Pick a matchup and press <b>Simulate game</b>, run a <b>Monte Carlo</b> and click a result, or load a saved log.</div>
          )}
        </section>
        <section className="right">
          {(log || mc) && (
            <div className="tabs" role="tablist">
              <button role="tab" aria-selected={tab === "game"} className={tab === "game" ? "on" : ""} onClick={() => setTab("game")} disabled={!log}>Game</button>
              <button role="tab" aria-selected={tab === "mc"} className={tab === "mc" ? "on" : ""} onClick={() => setTab("mc")} disabled={!mc}>
                Monte Carlo{mc ? ` (${mc.n})` : ""}
              </button>
            </div>
          )}
          {tab === "game" && log && frame && (
            <>
              <h2>Play-by-play</h2>
              <EventFeed frames={frames} current={frame.idx} onJump={setIdx} />
              <h2>Box score</h2>
              <BoxScore log={log} frame={frame} />
            </>
          )}
          {tab === "mc" && mc && <MonteCarloPanel mc={mc} onOpen={openSim} />}
          {log && <div className="muted small meta">seed {log.seed} · sim {log.sim_index} · engine {log.engine_version} · log v{log.schema_version}{log.game.models_as_of ? ` · models as of ${log.game.models_as_of}` : ""}</div>}
        </section>
      </main>
    </div>
  );
}

function Timeline({ frames, idx, setIdx, allowed, log }: { frames: { poss: number }[]; idx: number; setIdx: (i: number) => void; allowed: Set<number>; log: GameLog }) {
  const n = frames.length;
  const marks = useMemo(() => {
    const m: { i: number; p: number }[] = [];
    frames.forEach((f, i) => { if (i === 0 || frames[i - 1].poss !== f.poss) m.push({ i, p: f.poss }); });
    return m;
  }, [frames]);
  return (
    <div className="timeline">
      <svg viewBox="0 0 1000 14" preserveAspectRatio="none" aria-hidden>
        {marks.map(({ i, p }) => (
          <rect key={i} x={(i / n) * 1000} width={Math.max(1, 1000 / marks.length - 0.5)} y={allowed.has(p) ? 2 : 8} height={allowed.has(p) ? 10 : 4}
                fill={log.possessions[p].offense ? log.game[log.possessions[p].offense!].color : "#888"} opacity={allowed.has(p) ? 0.85 : 0.25} />
        ))}
      </svg>
      <input type="range" min={0} max={n - 1} value={idx} onChange={(e) => setIdx(+e.target.value)} aria-label="Game timeline" />
    </div>
  );
}

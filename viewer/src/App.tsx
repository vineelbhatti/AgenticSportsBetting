import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BestBets } from "./BestBets";
import { Court } from "./Court";
import { Hero3D } from "./Hero3D";
import { GameLines, InjuryPanel, PropsBoard, TeamLogo, WinBar } from "./Markets";
import { GameSummary } from "./GameSummary";
import { LivePanel, isLiveStatus } from "./LivePanel";
import { BoxScore, EventFeed, MonteCarloPanel, Scoreboard, Tooltip } from "./Panels";
import { buildFrames, possessionOutcome } from "./replay";
import type { GameLinesResp, GameLog, MatchupInfo, MonteCarloResult, SlateGame, TeamInfo } from "./types";
import "./App.css";

const BASE_MS = 900; // one event per 0.9 s at 1x
const OUTCOMES = ["all", "made shot", "missed shot", "turnover", "free throws", "foul"];

export default function App() {
  const [teams, setTeams] = useState<TeamInfo[]>([]);
  // URL params: ?home=NYK&away=MIA&n=1000&run=1 (run = simulate as soon as the matchup loads)
  const params = useMemo(() => new URLSearchParams(window.location.search), []);
  const [home, setHome] = useState(params.get("home") ?? "NYK");
  const [away, setAway] = useState(params.get("away") ?? "MIA");
  const autoRun = useRef(params.has("run"));
  // Upcoming games; the hero swipes through them.
  const [slate, setSlate] = useState<SlateGame[]>([]);
  const [gi, setGi] = useState(-1);
  const [drag, setDrag] = useState(0);
  const [enterFrom, setEnterFrom] = useState(1);
  const mcCache = useRef(new Map<string, MonteCarloResult>());
  const gameKey = useRef(`${away}@${home}`);
  gameKey.current = `${away}@${home}`;
  const [matchup, setMatchup] = useState<MatchupInfo | null>(null);
  const [marketLines, setMarketLines] = useState<GameLinesResp | null>(null);
  const [seed, setSeed] = useState(1);
  const [nSims, setNSims] = useState(Number(params.get("n") ?? 1000));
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
  const [view, setView] = useState<"markets" | "replay" | "bets">(params.get("view") === "bets" ? "bets" : "markets");

  useEffect(() => {
    fetch("/api/teams").then((r) => r.json()).then(setTeams).catch(() => setError("API not reachable: start scripts/serve_viewer.py"));
  }, []);

  // Rosters + official injury report for the selected matchup.
  useEffect(() => {
    if (home === away) return;
    setMatchup(null); setMc(mcCache.current.get(`${away}@${home}`) ?? null);
    fetch(`/api/matchup?home=${home}&away=${away}`).then((r) => (r.ok ? r.json() : Promise.reject(r.statusText)))
      .then(setMatchup).catch((e) => setError(`Could not load matchup: ${e}`));
    setMarketLines(null);
    fetch(`/api/lines?home=${home}&away=${away}`).then((r) => (r.ok ? r.json() : null)).then(setMarketLines).catch(() => {});
    const url = new URL(window.location.href);
    url.searchParams.set("home", home); url.searchParams.set("away", away);
    url.searchParams.delete("run");
    window.history.replaceState(null, "", url);
  }, [home, away]);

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
      if (view === "bets") return;
      if (view === "markets") {
        if (e.key === "ArrowRight") go(1);
        if (e.key === "ArrowLeft") go(-1);
        return;
      }
      if (e.key === "ArrowRight") { if (e.shiftKey) jumpPoss(1); else step(1); }
      if (e.key === "ArrowLeft") { if (e.shiftKey) jumpPoss(-1); else step(-1); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const loadLog = (l: GameLog) => {
    if (l.schema_version !== 1) { setError(`Unsupported log schema_version ${l.schema_version}`); return; }
    setLog(l); setIdx(0); setPlaying(false); setError(null); setChartPlayer(null); setView("replay");
  };

  const call = async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setError(null);
    try { await fn(); } catch (e) { setError(String(e)); } finally { setBusy(null); }
  };

  const simulate = () => call("Simulating…", async () => {
    const r = await fetch("/api/simulate", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ home, away, seed, n: nSims }) });
    if (!r.ok) throw new Error(await r.text());
    loadLog(await r.json());
  });

  const runMc = () => call(`Running ${nSims} sims…`, async () => {
    const r = await fetch("/api/montecarlo", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ home, away, seed, n: nSims }) });
    if (!r.ok) throw new Error(await r.text());
    const res: MonteCarloResult = await r.json();
    const key = `${res.game.away.abbr}@${res.game.home.abbr}`;
    mcCache.current.set(key, res);
    if (key === gameKey.current) { setMc(res); setView("markets"); } // user may have swiped away meanwhile
  });

  useEffect(() => {
    if (matchup && autoRun.current) { autoRun.current = false; runMc(); }
  }, [matchup]); // eslint-disable-line react-hooks/exhaustive-deps

  const openSim = (sim: number) => call(`Loading sim ${sim}…`, async () => {
    const m = mc!;
    const r = await fetch(`/api/replay?home=${m.game.home.abbr}&away=${m.game.away.abbr}&seed=${m.seed}&sim=${sim}&n=${m.n}`);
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

  // ---- game carousel: drag/swipe, trackpad, arrow keys, chevrons, strip
  useEffect(() => {
    // Pull the schedule on load and every 2 minutes (new day, NBA Cup games added, live statuses).
    let first = true;
    const load = () => fetch("/api/slate").then((r) => (r.ok ? r.json() : null)).then((g: SlateGame[] | null) => {
      if (!g) return;
      setSlate(g);
      const [a, h] = gameKey.current.split("@");
      const i = g.findIndex((x) => x.home === h && x.away === a);
      if (i >= 0) setGi(i);
      else if (first && !params.has("home") && g.length) { setGi(0); setHome(g[0].home); setAway(g[0].away); }
      first = false;
    }).catch(() => {});
    load();
    const id = window.setInterval(load, 120000);
    return () => clearInterval(id);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const goTo = (i: number, dir?: number) => {
    if (!slate.length) return;
    const n = (i + slate.length) % slate.length;
    setEnterFrom(dir ?? (n > gi ? 1 : -1));
    setGi(n); setHome(slate[n].home); setAway(slate[n].away);
  };
  const go = (dir: number) => goTo((gi < 0 ? 0 : gi) + dir, dir);

  const heroRef = useRef<HTMLElement>(null);
  const dragStart = useRef<{ x: number; y: number; on: boolean } | null>(null);
  const onPointerDown = (e: React.PointerEvent) => {
    if ((e.target as HTMLElement).closest(".controls, button, input, a")) return;
    dragStart.current = { x: e.clientX, y: e.clientY, on: false };
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = dragStart.current;
    if (!d) return;
    const dx = e.clientX - d.x;
    if (!d.on && Math.abs(dx) > 8 && Math.abs(dx) > Math.abs(e.clientY - d.y)) {
      d.on = true;
      (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    }
    if (d.on) setDrag(Math.max(-1, Math.min(1, dx / (heroRef.current?.clientWidth ?? 1000))));
  };
  const onPointerUp = (e: React.PointerEvent) => {
    const d = dragStart.current;
    dragStart.current = null;
    if (!d?.on) return;
    const frac = (e.clientX - d.x) / (heroRef.current?.clientWidth ?? 1000);
    setDrag(0);
    if (frac < -0.1) go(1);       // swipe left -> next game
    else if (frac > 0.1) go(-1);  // swipe right -> previous game
  };
  const wheel = useRef({ acc: 0, until: 0 });
  useEffect(() => {
    const el = heroRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaX) <= Math.abs(e.deltaY)) return; // vertical scroll: let the page scroll
      e.preventDefault();
      const w = wheel.current, now = performance.now();
      if (now < w.until) return;
      w.acc += e.deltaX;
      if (Math.abs(w.acc) > 90) { go(Math.sign(w.acc)); w.acc = 0; w.until = now + 650; }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  });
  const stripRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // Scroll only the strip (scrollIntoView would also scroll the page).
    const strip = stripRef.current, chip = strip?.querySelector<HTMLElement>(".chip.on");
    if (strip && chip) strip.scrollTo({ left: chip.offsetLeft - strip.clientWidth / 2 + chip.clientWidth / 2, behavior: "smooth" });
  }, [gi]);
  const current = gi >= 0 ? slate[gi] : undefined;
  const whenText = (g?: SlateGame) => g ? `${new Date(`${g.date}T12:00:00`).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" })} · ${g.status}` : "Custom matchup";

  const teamOf = (abbr: string) => teams.find((t) => t.abbr === abbr);
  const homeT = matchup?.game.home ?? teamOf(home), awayT = matchup?.game.away ?? teamOf(away);
  const injuries = mc?.injuries ?? matchup?.injuries ?? [];
  const outCount = injuries.filter((i) => i.status === "Out" && i.on_roster).length;

  return (
    <div className="app">
      <nav className="topbar">
        <div className="brand"><span className="brand-mark">◆</span> COURTSIDE<span className="brand-sub">sim</span></div>
        <div className="view-tabs" role="tablist">
          <button role="tab" aria-selected={view === "bets"} className={view === "bets" ? "on" : ""} onClick={() => setView("bets")}>Best bets</button>
          <button role="tab" aria-selected={view === "markets"} className={view === "markets" ? "on" : ""} onClick={() => setView("markets")}>Markets</button>
          <button role="tab" aria-selected={view === "replay"} className={view === "replay" ? "on" : ""} onClick={() => setView("replay")} disabled={!log}>Live replay</button>
        </div>
        <div className="topbar-meta muted small">
          {matchup?.game.models_as_of && <>Model as of <b>{matchup.game.models_as_of}</b></>}
        </div>
      </nav>

      {view === "bets" && (
        <BestBets slate={slate} teams={teams} onOpenGame={(a, h) => {
          const i = slate.findIndex((g) => g.away === a && g.home === h);
          if (i >= 0) goTo(i); else { setAway(a); setHome(h); }
          setView("markets"); window.scrollTo({ top: 0, behavior: "smooth" });
        }} />
      )}

      {view !== "bets" && <section className={`hero ${drag !== 0 ? "dragging" : ""}`} ref={heroRef}
               style={{ "--away-c": awayT?.color ?? "#334", "--home-c": homeT?.color ?? "#334" } as React.CSSProperties}
               onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp}>
        <div className="hero-glow" />
        <Hero3D home={homeT} away={awayT} homeWin={mc ? mc.markets.moneyline.home.p : null} drag={drag} enterFrom={enterFrom} />
        <button className="hero-nav prev" onClick={() => go(-1)} aria-label="Previous game" disabled={slate.length < 2}>‹</button>
        <button className="hero-nav next" onClick={() => go(1)} aria-label="Next game" disabled={slate.length < 2}>›</button>
        <div className="hero-overlay">
          <div className={`hero-teams enter-${enterFrom > 0 ? "right" : "left"}`} key={`${away}@${home}`}
               style={{ transform: `translateX(${drag * 45}%)`, opacity: 1 - Math.min(Math.abs(drag) * 1.6, 0.85) }}>
            <div className="hero-team left"><span className="side-tag">AWAY</span><h2>{awayT?.name}</h2></div>
            <div className="hero-mid">
              <div className="hero-vs">VS</div>
              <div className="hero-when">{whenText(current)}</div>
            </div>
            <div className="hero-team right"><span className="side-tag">HOME</span><h2>{homeT?.name}</h2></div>
          </div>
          {mc && <WinBar mc={mc} />}
          <div className="hero-spacer" />
          {slate.length > 1 && <div className="swipe-hint">Swipe, scroll sideways or use ← → for the next game · {gi + 1} / {slate.length}</div>}
          <div className="controls card glass">
            <label className="field">Sims <input type="number" value={nSims} min={10} max={20000} step={500} onChange={(e) => setNSims(+e.target.value)} /></label>
            <label className="field">Seed <input type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} /></label>
            <button className="cta" onClick={runMc} disabled={!!busy || home === away}>{busy?.startsWith("Running") ? <span className="spinner" /> : "Run simulations"}</button>
            <button className="ghost" onClick={simulate} disabled={!!busy || home === away}>Watch one game</button>
          </div>
        </div>
      </section>}

      {view !== "bets" && slate.length > 0 && (
        <div className="strip" ref={stripRef} role="tablist" aria-label="Upcoming games">
          {slate.map((g, i) => (
            <button key={g.id} role="tab" aria-selected={i === gi} className={`chip ${i === gi ? "on" : ""}`} onClick={() => goTo(i)}
                    style={{ "--away-c": teamOf(g.away)?.color, "--home-c": teamOf(g.home)?.color } as React.CSSProperties}>
              {(i === 0 || slate[i - 1].date !== g.date) && <span className="chip-day">{new Date(`${g.date}T12:00:00`).toLocaleDateString(undefined, { weekday: "short", day: "numeric" })}</span>}
              <TeamLogo abbr={g.away} size={22} /><span className="chip-at">@</span><TeamLogo abbr={g.home} size={22} />
              <span className="chip-text"><b>{g.away} @ {g.home}</b><span className="muted">{g.status}</span></span>
              {mcCache.current.has(`${g.away}@${g.home}`) && <span className="chip-dot" title="Simulated" />}
            </button>
          ))}
        </div>
      )}

      {error && <div className="error card">{error}</div>}
      {busy && <div className="busy-bar"><span /></div>}

      {view === "bets" ? null : view === "markets" ? (
        <main className="markets-layout">
          <section className="col-main">
            {isLiveStatus(current?.status) && <LivePanel key={`${away}@${home}`} home={home} away={away} n={nSims} />}
            {mc ? (
              <>
                <GameSummary mc={mc} market={marketLines} />
                <details className="advanced">
                  <summary>Advanced: full pricing, every prop line, simulated games</summary>
                  <GameLines mc={mc} market={marketLines} />
                  <PropsBoard mc={mc} market={marketLines} />
                  <div className="card rise" style={{ animationDelay: "180ms" }}>
                    <div className="card-title">Simulated games</div>
                    <MonteCarloPanel mc={mc} onOpen={openSim} />
                  </div>
                </details>
              </>
            ) : (
              <div className="card empty-state rise">
                {busy ? <><div className="skeleton" /><div className="skeleton" /><div className="skeleton short" /></> : (
                  <>
                    <h3>Price this matchup</h3>
                    <p className="muted">Run the simulations to get fair moneyline, spread and total prices, plus every player's prop distribution. The official injury report is already applied{outCount ? ` (${outCount} out)` : ""}.</p>
                    <button className="cta" onClick={runMc} disabled={!!busy || home === away}>Run {nSims.toLocaleString()} simulations</button>
                  </>
                )}
              </div>
            )}
          </section>
          <aside className="col-side">
            {homeT && awayT && <InjuryPanel injuries={injuries} home={homeT} away={awayT} reports={matchup?.game.injury_reports} />}
            {matchup && (
              <div className="card rise" style={{ animationDelay: "120ms" }}>
                <div className="card-title">Projected minutes</div>
                {(["away", "home"] as const).map((side) => (
                  <div key={side} className="mins">
                    {matchup.roster.filter((r) => r.team === side && (r.exp_min ?? 0) >= 8).sort((a, b) => (b.exp_min ?? 0) - (a.exp_min ?? 0)).map((r) => (
                      <div className="mins-row" key={r.id}>
                        <span className="mins-name">{r.name}{r.starter && <span className="starter">S</span>}</span>
                        <span className="mins-bar"><span style={{ width: `${((r.exp_min ?? 0) / 42) * 100}%`, background: matchup.game[side].color }} /></span>
                        <span className="mins-val">{r.exp_min?.toFixed(0)}</span>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            )}
          </aside>
        </main>
      ) : (
        <main className="replay-layout">
          <section className="left">
            {log && frame ? (
              <div className="card rise">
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
                    {OUTCOMES.map((o) => <option key={o} value={o}>{o === "all" ? "all possessions" : `ending in ${o}`}</option>)}
                  </select></label>
                  <label>shot chart <select value={chartPlayer ?? ""} onChange={(e) => setChartPlayer(e.target.value ? +e.target.value : null)}>
                    <option value="">off</option>
                    {log.roster.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
                  </select></label>
                </div>
                <Timeline frames={frames} idx={idx} setIdx={setIdx} allowed={allowed} log={log} />
              </div>
            ) : (
              <div className="card empty-state">Press <b>Watch one game</b>, or open a game from <b>Simulated games</b>.</div>
            )}
          </section>
          <section className="right">
            {log && frame && (
              <>
                <div className="card rise"><div className="card-title">Play-by-play</div><EventFeed frames={frames} current={frame.idx} onJump={setIdx} /></div>
                <div className="card rise" style={{ animationDelay: "80ms" }}><div className="card-title">Box score</div><BoxScore log={log} frame={frame} /></div>
                <div className="replay-tools">
                  <label className="file">Load log <input type="file" accept=".json" onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} /></label>
                  <button className="ghost" onClick={download}>Save log</button>
                </div>
                <div className="muted small meta">
                  {log.run ? `run seed ${log.run.seed} · sim ${log.run.sim} of ${log.run.n}` : `seed ${log.seed} · sim ${log.sim_index}`} · engine {log.engine_version}
                  {log.game.models_as_of ? ` · models as of ${log.game.models_as_of}` : ""}{log.game.note ? ` · ${log.game.note}` : ""}
                </div>
              </>
            )}
          </section>
        </main>
      )}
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

// Turns a log into per-event "frames". Pure bookkeeping over the log: no simulation logic,
// no randomness, so the same log always produces the same frames.
import type { GameEvent, GameLog, Possession, RosterEntry, Side } from "./types";

export interface Box {
  pts: number;
  reb: number;
  ast: number;
  fg3m: number;
  fgm: number;
  fga: number;
  stl: number;
  blk: number;
  tov: number;
  pf: number;
  sec: number;
}

export interface Frame {
  idx: number; // global event index
  poss: number; // possession index (0-based)
  event: GameEvent;
  offense: Side | null;
  onFloor: Record<Side, number[]>;
  ballHandler: number | null;
  box: Record<number, Box>;
  text: string;
}

const emptyBox = (): Box => ({ pts: 0, reb: 0, ast: 0, fg3m: 0, fgm: 0, fga: 0, stl: 0, blk: 0, tov: 0, pf: 0, sec: 0 });

const ZONE_TEXT: Record<string, string> = {
  rim: "at the rim",
  paint: "in the paint",
  mid: "from mid-range",
  corner3: "a corner three",
  above3: "a three",
};

export function playerLabel(r?: RosterEntry): string {
  if (!r) return "?";
  const last = r.name.split(" ").slice(1).join(" ") || r.name;
  return last;
}

function gameSeconds(period: number, clock: number): number {
  const start = period <= 4 ? (period - 1) * 720 : 2880 + (period - 5) * 300;
  const len = period <= 4 ? 720 : 300;
  return start + len - clock;
}

export function buildFrames(log: GameLog): Frame[] {
  const byId = new Map(log.roster.map((r) => [r.id, r]));
  const name = (id: number | null | undefined) => (id == null ? "team" : playerLabel(byId.get(id)));
  const box: Record<number, Box> = {};
  for (const r of log.roster) box[r.id] = emptyBox();

  const frames: Frame[] = [];
  let onFloor: Record<Side, number[]> = { home: [], away: [] };
  let lastT = 0;
  let ball: number | null = null;

  log.possessions.forEach((p: Possession, pi: number) => {
    onFloor = { home: [...p.on_floor.home], away: [...p.on_floor.away] };
    const offense = p.offense;
    // Ball starts with the offense's highest-listed guard (stylized).
    ball = offense ? pickHandler(onFloor[offense], byId) : null;
    for (const e of p.events) {
      // Minutes: clock time since the previous event goes to whoever was on the floor.
      if (e.type !== "end_of_period" || true) {
        const t = gameSeconds(e.period, e.clock);
        const dt = Math.max(0, t - lastT);
        for (const side of ["home", "away"] as Side[]) for (const id of onFloor[side]) box[id].sec += dt;
        lastT = t;
      }
      let text = "";
      switch (e.type) {
        case "pass":
          ball = e.to;
          text = `${name(e.from)} passes to ${name(e.to)}`;
          break;
        case "shot": {
          ball = e.shooter;
          const b = box[e.shooter];
          b.fga += 1;
          if (e.made) {
            b.fgm += 1;
            b.pts += e.shot_type === "3PT" ? 3 : 2;
            if (e.shot_type === "3PT") b.fg3m += 1;
          }
          if (e.assist != null) box[e.assist].ast += 1;
          if (e.blocked_by != null) box[e.blocked_by].blk += 1;
          const what = ZONE_TEXT[e.zone] ?? e.zone;
          text = e.made
            ? `${name(e.shooter)} makes ${what}${e.assist != null ? ` (assist ${name(e.assist)})` : ""}`
            : `${name(e.shooter)} misses ${what}${e.blocked_by != null ? `, blocked by ${name(e.blocked_by)}` : ""}`;
          text += `  [${Math.round(e.p_make * 100)}% to make]`;
          break;
        }
        case "free_throw":
          ball = e.shooter;
          if (e.made) box[e.shooter].pts += 1;
          text = `${name(e.shooter)} ${e.made ? "makes" : "misses"} free throw ${e.num} of ${e.of}`;
          break;
        case "rebound":
          ball = e.player;
          if (e.player != null) box[e.player].reb += 1;
          text = `${e.offensive ? "Offensive" : "Defensive"} rebound, ${e.player != null ? name(e.player) : "team"}`;
          break;
        case "turnover":
          ball = e.stolen_by;
          if (e.player != null) box[e.player].tov += 1;
          if (e.stolen_by != null) box[e.stolen_by].stl += 1;
          text = e.stolen_by != null
            ? `${name(e.player)} turnover, stolen by ${name(e.stolen_by)}`
            : `${e.player != null ? name(e.player) : "Team"} turnover (${e.kind})`;
          break;
        case "foul":
          box[e.fouler].pf += 1;
          text = `Foul on ${name(e.fouler)} (${e.kind}${e.fouled != null ? `, on ${name(e.fouled)}` : ""})` +
            (e.free_throws ? `, ${e.free_throws} FT` : e.bonus ? ", bonus" : "") + `  [${e.fouls} PF]`;
          break;
        case "substitution":
          onFloor = { ...onFloor, [e.team]: onFloor[e.team].map((id) => (id === e.out ? e.in : id)) };
          if (ball === e.out) ball = e.in;
          text = `Sub ${log.game[e.team].abbr}: ${name(e.in)} for ${name(e.out)}` +
            (e.p_out != null ? `  [${Math.round(e.p_out * 100)}% sub-out chance]` : "");
          break;
        case "timeout":
          text = `Timeout ${log.game[e.team].abbr}`;
          break;
        case "end_of_period":
          text = e.period <= 4 ? `End of Q${e.period}` : `End of OT${e.period - 4}`;
          break;
      }
      frames.push({
        idx: frames.length,
        poss: pi,
        event: e,
        offense,
        onFloor: { home: [...onFloor.home], away: [...onFloor.away] },
        ballHandler: ball,
        box: structuredClone(box),
        text,
      });
    }
  });
  return frames;
}

function pickHandler(ids: number[], byId: Map<number, RosterEntry>): number | null {
  const g = ids.find((id) => (byId.get(id)?.position ?? "").startsWith("G"));
  return g ?? ids[0] ?? null;
}

export function clockText(period: number, clock: number): string {
  const m = Math.floor(clock / 60);
  const s = Math.floor(clock % 60);
  const q = period <= 4 ? `Q${period}` : `OT${period - 4}`;
  return `${q} ${m}:${s.toString().padStart(2, "0")}`;
}

// How each possession ended (for filters).
export function possessionOutcome(p: Possession): string {
  const evs = p.events.filter((e) => e.type !== "substitution" && e.type !== "timeout");
  const last = evs[evs.length - 1];
  if (!last) return "other";
  if (last.type === "shot") return last.made ? "made shot" : "missed shot";
  if (last.type === "turnover") return "turnover";
  if (last.type === "free_throw") return "free throws";
  if (last.type === "rebound") return last.offensive ? "other" : "missed shot";
  if (last.type === "foul") return "foul";
  return "other";
}

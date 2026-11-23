// Stylized player positions (stage 1). Play-by-play has no tracking data, so the offense sits
// in a 5-out / 4-out-1-in formation, defenders shade between their man and the rim, and
// event participants move where the event happens (shooters to their real shot spot from the
// log, rebounders to the rim, free-throw shooters to the line).
//
// Deterministic: "random" jitter is a hash of (event index, player id), so replays are identical.
// Pluggable: anything implementing PositionModel can replace this (e.g. a SportVU-trained model).
import type { Frame } from "./replay";
import type { RosterEntry, Side } from "./types";

export type Pt = { x: number; y: number };
export interface PositionModel {
  positions(frame: Frame, roster: Map<number, RosterEntry>): Map<number, Pt>;
}

export const RIM: Pt = { x: 25, y: 5.25 };

// Offensive spots (court feet; baseline at y=0, rim at (25, 5.25)).
const SPOTS = {
  top: { x: 25, y: 28 },
  leftWing: { x: 7.5, y: 21 },
  rightWing: { x: 42.5, y: 21 },
  leftCorner: { x: 2.5, y: 3.5 },
  rightCorner: { x: 47.5, y: 3.5 },
  post: { x: 20.5, y: 8 },
  dunker: { x: 30, y: 4 },
};

function hash(a: number, b: number): number {
  let h = (a * 374761393 + b * 668265263) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296; // [0, 1)
}

function jitter(p: Pt, idx: number, id: number, amt = 1.2): Pt {
  return { x: p.x + (hash(idx, id) - 0.5) * 2 * amt, y: p.y + (hash(id, idx + 7) - 0.5) * 2 * amt };
}

function posRank(pos: string | null): number {
  // guards first, centers last
  if (!pos) return 2;
  if (pos.startsWith("G")) return pos.includes("F") ? 1 : 0;
  if (pos.startsWith("F")) return pos.includes("C") ? 3 : 2;
  if (pos.startsWith("C")) return 4;
  return 2;
}

function formation(ids: number[], roster: Map<number, RosterEntry>): Map<number, Pt> {
  const sorted = [...ids].sort((a, b) => posRank(roster.get(a)?.position ?? null) - posRank(roster.get(b)?.position ?? null));
  const hasBig = sorted.some((id) => (roster.get(id)?.position ?? "").startsWith("C"));
  const order = hasBig
    ? [SPOTS.top, SPOTS.leftWing, SPOTS.rightWing, SPOTS.leftCorner, SPOTS.post] // 4-out-1-in
    : [SPOTS.top, SPOTS.leftWing, SPOTS.rightWing, SPOTS.leftCorner, SPOTS.rightCorner]; // 5-out
  return new Map(sorted.map((id, i) => [id, order[i]]));
}

const toward = (a: Pt, b: Pt, f: number): Pt => ({ x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f });

export const stylized: PositionModel = {
  positions(frame, roster) {
    const out = new Map<number, Pt>();
    const off: Side = frame.offense ?? "home";
    const def: Side = off === "home" ? "away" : "home";
    const o = frame.onFloor[off];
    const d = frame.onFloor[def];
    const spots = formation(o, roster);
    const e = frame.event;

    for (const id of o) out.set(id, jitter(spots.get(id)!, frame.idx, id));

    // Event-driven moves for the offense.
    if (e.type === "shot" && e.x != null && e.y != null) out.set(e.shooter, { x: e.x, y: e.y });
    if (e.type === "pass") {
      out.set(e.to, jitter(spots.get(e.to) ?? SPOTS.top, frame.idx, e.to, 0.6));
    }
    if (e.type === "free_throw") {
      out.set(e.shooter, { x: 25, y: 19.5 });
      const lane = [{ x: 16.3, y: 8.5 }, { x: 33.7, y: 8.5 }, { x: 16.3, y: 12 }, { x: 33.7, y: 12 }];
      o.filter((id) => id !== e.shooter).forEach((id, i) => out.set(id, i < 2 ? lane[i * 2] : { x: 25 + (i - 2.5) * 6, y: 27 }));
      d.forEach((id, i) => out.set(id, i < 4 ? lane[[1, 0, 3, 2][i]] : { x: 25, y: 30 }));
      return out;
    }

    // Defenders: matched to offensive players in the same order, shading toward the rim.
    const dSorted = [...d].sort((a, b) => posRank(roster.get(a)?.position ?? null) - posRank(roster.get(b)?.position ?? null));
    const oSorted = [...o].sort((a, b) => posRank(roster.get(a)?.position ?? null) - posRank(roster.get(b)?.position ?? null));
    dSorted.forEach((id, i) => {
      const man = out.get(oSorted[i]) ?? SPOTS.top;
      out.set(id, jitter(toward(man, RIM, 0.35), frame.idx + 101, id, 0.6));
    });

    // Rebounds and blocks happen at the rim.
    if (e.type === "rebound" && e.player != null) out.set(e.player, jitter({ x: 25, y: 9 }, frame.idx, e.player, 2));
    if (e.type === "shot" && e.blocked_by != null && e.x != null && e.y != null)
      out.set(e.blocked_by, toward({ x: e.x, y: e.y }, RIM, 0.12));
    if (e.type === "turnover" && e.stolen_by != null && e.player != null) {
      const p = out.get(e.player)!;
      out.set(e.stolen_by, { x: p.x + 1.5, y: p.y + 1 });
    }
    return out;
  },
};

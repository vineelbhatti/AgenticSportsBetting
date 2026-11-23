// Half court to scale (50 ft wide x 47 ft deep), drawn in feet with an SVG viewBox. Both
// teams attack the same basket. Players are dots in team colors with jersey numbers; the
// ball is a small orange dot next to whoever has it. A full-court view can reuse this by
// rendering two mirrored halves.
import { useMemo, useState } from "react";
import type { Frame } from "./replay";
import { playerLabel } from "./replay";
import { RIM, stylized, type PositionModel } from "./positioning";
import type { GameLog, RosterEntry } from "./types";

interface Props {
  log: GameLog;
  frame: Frame;
  frames: Frame[];
  durationMs: number;
  model?: PositionModel;
  overlay?: { made: { x: number; y: number }[]; missed: { x: number; y: number }[]; real: { x: number; y: number }[] } | null;
  onHover: (id: number | null, e?: React.MouseEvent) => void;
}

const PAD = 2;

export function Court({ log, frame, frames, durationMs, model = stylized, overlay, onHover }: Props) {
  const roster = useMemo(() => new Map(log.roster.map((r) => [r.id, r])), [log]);
  const pos = model.positions(frame, roster);
  const [hovered, setHovered] = useState<number | null>(null);

  // Recent shots stay marked for a few events.
  const recentShots = frames
    .slice(Math.max(0, frame.idx - 4), frame.idx + 1)
    .filter((f) => f.event.type === "shot")
    .map((f) => f.event as Extract<typeof f.event, { type: "shot" }>);
  const e = frame.event;
  const shotNow = e.type === "shot" ? e : null;
  const ballAt = shotNow
    ? RIM
    : frame.ballHandler != null && pos.get(frame.ballHandler)
      ? { x: pos.get(frame.ballHandler)!.x + 0.9, y: pos.get(frame.ballHandler)!.y - 0.9 }
      : null;
  const offTeam = frame.offense ? log.game[frame.offense] : null;
  const t = `transform ${Math.max(60, durationMs * 0.85)}ms ease-in-out`;

  return (
    <svg className="court" viewBox={`${-PAD} ${-PAD} ${50 + 2 * PAD} ${47 + 2 * PAD + 3}`} role="img" aria-label="Half court">
      <CourtLines />
      {offTeam && (
        <text x={25} y={47 + 2.6} className="offense-label" textAnchor="middle">
          ▲ {offTeam.abbr} on offense
        </text>
      )}
      {overlay?.real.map((p, i) => <circle key={`r${i}`} cx={p.x} cy={p.y} r={0.35} className="shot-real" />)}
      {overlay?.made.map((p, i) => <circle key={`m${i}`} cx={p.x} cy={p.y} r={0.7} className="shot-made" />)}
      {overlay?.missed.map((p, i) => (
        <g key={`x${i}`} className="shot-miss" transform={`translate(${p.x} ${p.y})`}>
          <line x1={-0.6} y1={-0.6} x2={0.6} y2={0.6} />
          <line x1={-0.6} y1={0.6} x2={0.6} y2={-0.6} />
        </g>
      ))}
      {recentShots.map((s) =>
        s.x == null ? null : s.made ? (
          <circle key={`s${s.i}`} cx={s.x} cy={s.y!} r={0.8} className="shot-made fade" />
        ) : (
          <g key={`s${s.i}`} className="shot-miss fade" transform={`translate(${s.x} ${s.y})`}>
            <line x1={-0.7} y1={-0.7} x2={0.7} y2={0.7} />
            <line x1={-0.7} y1={0.7} x2={0.7} y2={-0.7} />
          </g>
        ),
      )}
      {shotNow && (
        <g transform={`translate(${RIM.x} ${RIM.y})`}>
          <circle r={1.6} className={shotNow.made ? "rim-made" : "rim-miss"} />
          <text y={-2.2} textAnchor="middle" className={shotNow.made ? "rim-text made" : "rim-text miss"}>
            {shotNow.made ? (shotNow.shot_type === "3PT" ? "+3" : "+2") : "miss"}
          </text>
        </g>
      )}
      {[...pos.entries()].map(([id, p]) => {
        const r = roster.get(id) as RosterEntry;
        const side = r?.team ?? "home";
        const color = log.game[side].color;
        return (
          <g
            key={id}
            style={{ transform: `translate(${p.x}px, ${p.y}px)`, transition: t }}
            onMouseEnter={(ev) => { setHovered(id); onHover(id, ev); }}
            onMouseMove={(ev) => onHover(id, ev)}
            onMouseLeave={() => { setHovered(null); onHover(null); }}
            className="player"
          >
            <circle r={hovered === id ? 1.7 : 1.45} fill={color} className={side === frame.offense ? "dot off" : "dot def"} />
            <text textAnchor="middle" dy="0.45" className="jersey">
              {r?.jersey ?? (r?.position ?? "").slice(0, 1)}
            </text>
            <text textAnchor="middle" y={2.9} className="name">{playerLabel(r)}</text>
          </g>
        );
      })}
      {ballAt && (
        <circle r={0.55} className="ball" style={{ transform: `translate(${ballAt.x}px, ${ballAt.y}px)`, transition: t }} />
      )}
    </svg>
  );
}

function CourtLines() {
  // Arc: 23.75 ft from the rim, meeting the corner lines (22 ft from the rim) at y ~ 14.
  const yc = RIM.y + Math.sqrt(23.75 ** 2 - 22 ** 2);
  return (
    <g className="lines">
      <rect x={0} y={0} width={50} height={47} className="floor" />
      <rect x={17} y={0} width={16} height={19} className="paint" />
      <circle cx={25} cy={19} r={6} />
      <line x1={3} y1={0} x2={3} y2={yc} />
      <line x1={47} y1={0} x2={47} y2={yc} />
      <path d={`M 3 ${yc} A 23.75 23.75 0 0 0 47 ${yc}`} />
      <path d={`M 21 ${RIM.y} A 4 4 0 0 0 29 ${RIM.y}`} />
      <line x1={22} y1={4} x2={28} y2={4} className="backboard" />
      <circle cx={RIM.x} cy={RIM.y} r={0.75} className="rim" />
      <path d="M 19 47 A 6 6 0 0 1 31 47" />
      <line x1={0} y1={47} x2={50} y2={47} />
    </g>
  );
}

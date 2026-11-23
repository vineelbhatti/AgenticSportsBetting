// Event log format, schema_version 1 (see docs/event_log.md).

export type Side = "home" | "away";

export interface TeamInfo {
  id: number;
  abbr: string;
  name: string;
  color: string;
  alt_color?: string;
}

export interface RosterEntry {
  id: number;
  name: string;
  team: Side;
  jersey: string | null;
  position: string | null;
  starter?: boolean;
}

export interface Decision {
  players: number[];
  actions: string[];
  p: number[][];
  chosen: [number, string];
}

interface Base {
  i: number;
  period: number;
  clock: number;
  score: [number, number];
}

export type GameEvent = Base &
  (
    | { type: "pass"; from: number; to: number; team: Side }
    | {
        type: "shot";
        shooter: number;
        team: Side;
        zone: string;
        shot_type: "2PT" | "3PT";
        x: number | null;
        y: number | null;
        made: boolean;
        p_make: number;
        assist: number | null;
        blocked_by: number | null;
        decision?: Decision;
      }
    | { type: "free_throw"; shooter: number; team: Side; num: number; of: number; made: boolean; p_make: number }
    | { type: "rebound"; player: number | null; team: Side; offensive: boolean; p_offensive: number }
    | { type: "turnover"; player: number | null; team: Side; kind: string; stolen_by: number | null; decision?: Decision }
    | {
        type: "foul";
        fouler: number;
        team: Side;
        kind: string;
        fouled: number | null;
        free_throws: number | null;
        bonus: boolean | null;
        fouls: number;
        decision?: Decision;
      }
    | { type: "substitution"; team: Side; out: number; in: number; p_out?: number; stoppage?: string }
    | { type: "timeout"; team: Side }
    | { type: "end_of_period" }
  );

export interface Possession {
  n: number;
  offense: Side | null;
  period: number;
  clock_start: number;
  clock_end?: number;
  score_end?: [number, number];
  on_floor: Record<Side, number[]>;
  events: GameEvent[];
}

export interface GameLog {
  schema_version: number;
  engine_version: string;
  seed: number;
  sim_index: number;
  coordinates: string;
  game: { home: TeamInfo; away: TeamInfo; models_as_of?: string; note?: string };
  roster: RosterEntry[];
  possessions: Possession[];
  final_score: { home: number; away: number };
  periods: number;
}

export interface MonteCarloResult {
  game: { home: TeamInfo; away: TeamInfo };
  seed: number;
  n: number;
  home_win_pct: number;
  mean_score: { home: number; away: number };
  margin_hist: { counts: number[]; edges: number[] };
  sims: { sim: number; home: number; away: number; periods: number }[];
  players: {
    id: number;
    name: string;
    team: Side;
    stats: Record<string, { mean: number; p10: number; p50: number; p90: number; hist: number[]; edges: number[] }>;
  }[];
}

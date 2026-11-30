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
  status?: string | null;
  exp_min?: number;
}

export interface Injury {
  id: number | null;
  name: string;
  team: Side;
  status: string;
  reason: string;
  play_prob: number;
  game: string;
  date: string;
  on_roster: boolean;
}

export interface GameInfo {
  home: TeamInfo;
  away: TeamInfo;
  models_as_of?: string;
  note?: string;
  injury_reports?: Partial<Record<Side, string>>;
}

export interface MatchupInfo {
  game: GameInfo;
  roster: RosterEntry[];
  injuries: Injury[];
}

export interface StatDist {
  mean: number;
  p10: number;
  p50: number;
  p90: number;
  hist: number[];
  edges: number[];
  line?: number;
  p_over?: number;
  ccdf?: number[];
}

export interface Markets {
  moneyline: Record<Side, { p: number; odds: number | null }>;
  spread: { home_line: number; p_home_cover: number; mean_margin: number };
  total: { line: number; p_over: number; mean: number };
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
  game: GameInfo;
  roster: RosterEntry[];
  run?: { seed: number; sim: number; n: number };
  possessions: Possession[];
  final_score: { home: number; away: number };
  periods: number;
}

export interface Ccdf { lo: number; p: number[] }

export interface BookSide { price: number; book: string; n_books: number }

export interface GameLinesResp {
  date: string;
  source: string | null;
  odds_provider?: string | null;
  errors: string[];
  game: {
    moneyline?: { home: BookSide | null; away: BookSide | null; p_home_fair: number | null };
    spread?: { home_win_by: number; home: BookSide | null; away: BookSide | null; p_home_fair: number | null };
    total?: { line: number; over: BookSide | null; under: BookSide | null; p_over_fair: number | null };
  };
  props: Record<string, Record<string, { line: number; over: BookSide | null; under: BookSide | null; p_over_fair: number | null }>>;
}

export interface MonteCarloResult {
  game: GameInfo;
  live?: LiveState;
  markets: Markets;
  margin_ccdf: Ccdf;
  total_ccdf: Ccdf;
  injuries: Injury[];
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
    play_pct: number;
    status: string | null;
    stats: Record<string, StatDist>;
  }[];
}

export interface SlateGame {
  id: string;
  date: string;
  status: string;
  home: string;
  away: string;
}

export interface LiveState {
  game_id: string; status: "scheduled" | "live" | "final" | "unknown"; status_text: string;
  period: number; clock: number; score: [number, number]; // [home, away]
}

# Event log format — schema_version 1

One JSON file per simulated game, written by `nbasim.sim.recorder.GameRecorder` and read by
the court viewer. Example: [`sample_log.json`](sample_log.json).

The viewer only replays logs; it never runs simulation logic or uses randomness. A log is
fully determined by (model bundle, matchup inputs, `seed`, `sim_index`): the same inputs
always produce a byte-identical log, and recording never changes a game's outcome (shot
locations come from a separate random stream). `tests/test_replay.py` checks all of this.

Breaking changes bump `schema_version`; the viewer refuses versions it doesn't know.

## Top level

| field | type | meaning |
|---|---|---|
| `schema_version` | int | `1` |
| `engine_version` | str | `nbasim.__version__` that produced the log |
| `seed`, `sim_index` | int | reproduce with `pipeline.replay_game(bundle, inputs, seed, sim_index, ...)` |
| `coordinates` | str | court feet; origin at baseline / left sideline; rim at (25, 5.25); half court (50 × 47) |
| `game.home`, `game.away` | object | `id`, `abbr`, `name`, `color` (display color, adjusted so the two teams contrast) |
| `game.models_as_of` | str | date the models were fit with data before |
| `roster[]` | object | `id`, `name`, `team` (`"home"`/`"away"`), `jersey`, `position`, `starter` |
| `possessions[]` | object | see below |
| `final_score` | object | `{"home": int, "away": int}` |
| `periods` | int | 4, or more with overtime |

## Possession

| field | meaning |
|---|---|
| `n` | 1-based possession number |
| `offense` | `"home"` / `"away"` (or `null` for events between possessions, e.g. period-break subs) |
| `period`, `clock_start`, `clock_end` | period and seconds left in it |
| `on_floor` | `{"home": [5 ids], "away": [5 ids]}` at the start (substitution events update it) |
| `score_end` | `[home, away]` |
| `events[]` | ordered events |

## Events

Every event has `i` (0-based index across the whole game), `type`, `period`, `clock`
(seconds left in the period) and `score` (`[home, away]` **after** the event).

| type | fields |
|---|---|
| `pass` | `from`, `to`, `team`. Only assist passes are known (play-by-play records assists, not other passes). |
| `shot` | `shooter`, `team`, `zone` (`rim`/`paint`/`mid`/`corner3`/`above3`), `shot_type` (`2PT`/`3PT`), `x`, `y`, `made`, `p_make`, `assist`, `blocked_by`, `decision` |
| `free_throw` | `shooter`, `team`, `num`, `of`, `made`, `p_make` |
| `rebound` | `player` (`null` = team rebound), `team` (who got it), `offensive`, `p_offensive` |
| `turnover` | `player` (`null` = team turnover), `team`, `kind`, `stolen_by`, `decision` |
| `foul` | `fouler`, `team` (fouling team), `kind` (`personal`, `shooting`, `shooting (and-one)`, `offensive`, `intentional`), `fouled`, `free_throws`, `bonus`, `fouls` (fouler's total), `decision` (shooting fouls) |
| `substitution` | `team`, `out`, `in`, `p_out` (coach's probability of subbing that player out at this stoppage), `stoppage` |
| `timeout` | `team` |
| `end_of_period` | — |

### `decision` (debugging)

Attached to the event that resulted from an offensive decision (shot, turnover, shooting foul
drawn). It is the engine's full choice table at that moment:

```json
{"players": [5 ids], "actions": ["rim","paint","mid","corner3","above3","tov","ft_trip"],
 "p": [[...7 probabilities...] x 5 players], "chosen": [player_id, "corner3"]}
```

`p` sums to 1 over all 35 cells. A player's row sum is the chance that player ended the try;
the row divided by its sum is what he'd do if he did.

## Positions

Logs don't contain player positions (play-by-play has no tracking data). Shooters' `x`/`y`
are real: sampled from that player's actual shot locations in the zone. The viewer derives
everyone else's position (`viewer/src/positioning.ts`, stylized and deterministic). A future
engine version may add an optional `positions` field per event; viewers must ignore unknown
fields.

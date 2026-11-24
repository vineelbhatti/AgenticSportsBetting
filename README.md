# nbasim — agent-based NBA game simulator

Possession-by-possession NBA simulator where every player (and the coach) is an agent whose
tendencies are learned from public play-by-play. Run a game thousands of times to get joint
distributions of team and player stats for props, same-game parlays, spreads and totals.

## Quick start

```bash
uv pip install --python .venv/bin/python -e '.[dev]'

python scripts/fetch_data.py                 # download raw data (resumable, ~1 hr/season)
python scripts/build_dataset.py              # parse into possessions / actions / rebounds / fouls

# Fit all models as of a date (only uses earlier games) and backtest the games after it
python scripts/backtest_props.py --as-of 2022-02-15 --test 150 --sims 400

# Simulate a matchup with a saved model bundle
python scripts/predict_game.py --bundle data/models/bundle_2022-02-15.pkl --home BOS --away MIA
python scripts/predict_game.py ... --out "Jimmy Butler III" --b2b-away     # injury / rest what-ifs
```

`predict_game.py` saves one row per simulated game per player to `data/sims/*.parquet`.
Query any prop or parlay from it:

```python
import pandas as pd
from nbasim.report import prob
box = pd.read_parquet("data/sims/BOS_MIA_2022-02-15.parquet")
prob(box, (1628369, "pts", ">", 26.5))                                  # Tatum over 26.5
prob(box, (1628369, "pts", ">", 26.5), (1627759, "reb", ">", 5.5))      # 2-leg SGP
```

## Court viewer

Replays simulated games on a half court (players as dots, real shot locations, live box
score, decision probabilities on hover), and runs Monte Carlo batches whose games can each
be opened as a replay.

```bash
cd viewer && npm install && npm run build && cd ..
python scripts/serve_viewer.py --bundle data/models/<bundle>.pkl     # http://localhost:8000
```

- Engine and viewer are separate: the engine writes versioned JSON event logs
  ([format](docs/event_log.md), [sample](docs/sample_log.json)); the viewer only replays them.
- Same seed -> identical log; recording never changes results; Monte Carlo runs never import
  viewer code (`tests/test_replay.py`).
- Keys: space play/pause, arrows step, shift+arrows jump possessions.
- Frontend dev mode: `cd viewer && npm run dev` (proxies `/api` to port 8000).

## How it works

| Layer | File | What it learns / does |
|---|---|---|
| Data | `data/fetch.py`, `data/parse.py`, `data/actions.py` | Play-by-play + rotations -> events with the 10 players on the floor, possessions, shot zones |
| Player agent | `model/player.py` | Usage, shot-zone/turnover/foul-drawing mix, passing, rebounding, blocks, steals (decisions); shot making by zone vs. the 5 defenders, FT% (outcomes) |
| Team | `model/team.py` | Pace, foul rates, who commits fouls |
| Coach agent | `model/coach.py`, `sim/coach.py` | Sub-out / sub-in / timeout decisions from stints, fouls, score, time, role |
| Late game | `model/endgame.py` | Intentional fouling, clock management, 3PA when trailing, stars taking over in the clutch |
| Engine | `sim/engine.py` | Plays possessions; all game context (fouls, fatigue via stints, score) comes from the sim |
| Calibration | `sim/calibrate.py` | Pace, coach minutes, and score effects tuned by simulation to match reality |
| Pipeline | `pipeline.py` | Fit everything as of a date (recency weighted), build pre-game inputs, simulate |

Variance comes from parameter draws per simulation (uncertainty in each player's true
tendencies), pre-game conditions (availability, rest), and in-game randomness.

Every estimate is shrunk toward league averages when data is thin.

## Validation

- `scripts/check_parser.py`: parsed box scores vs. official ones
- `scripts/validate_engine.py`: team totals vs. held-out games (engine mechanics)
- `scripts/validate_minutes.py`: coach minutes vs. actual
- `scripts/backtest_props.py`: player-stat calibration (PIT, reliability) and accuracy vs. a
  last-10-games baseline; team margin/total calibration

## Known gaps

- No odds ingestion yet: compare to book lines manually. Real validation is closing-line value.
- Rosters for future games come from recent games; check injury news and pass `--out`.
- Pre-game minutes expectations are recent averages; role changes take a few games to show up.

## Moving to a new machine

```bash
git clone https://github.com/<you>/AgenticSportsBetting.git && cd AgenticSportsBetting
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python -e '.[dev,viewer]'
gh release download data-2026-11-23 --pattern 'nbasim-data.tar' && tar -xf nbasim-data.tar && rm nbasim-data.tar
cd viewer && npm install && npm run build && cd ..
.venv/bin/python -m pytest -q
```

The data release holds `data/` (raw downloads, processed tables, fitted model bundles,
backtest results). Without it, rebuild with `scripts/fetch_data.py` + `scripts/build_dataset.py`.
`CLAUDE.md` carries the project context for Claude Code sessions.

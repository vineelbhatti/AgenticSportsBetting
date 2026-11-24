# Project context for Claude (handoff, written 2026-11-23)

Agent-based NBA game simulator for sports betting. Each player (and the coach) is an agent
whose tendencies are learned from public play-by-play; games are simulated possession by
possession and run thousands of times (Monte Carlo) to price player props, same-game parlays
(correlations), spreads and totals. See README.md for usage and the layer table.

## How to work with this user
- Keep responses **brief and simple** (explicit request).
- Data science student (Python/SQL/ML); has built an MLB Monte Carlo + Kelly model before.
- Likes to be told the next step and then say "go"; when they say to proceed without
  approval between steps, do so.

## Goals and success metric
- Main target: **player props and SGPs** (correlations are often mispriced). Spreads/totals secondary.
- Success = **beating closing lines (CLV)** on held-out games, with **well-calibrated**
  probabilities (will feed Kelly sizing; overconfidence is costly). Not win rate.
- Public data only (stats.nba.com via nba_api). Small samples must shrink to broader averages.
- Must support injury "what-if" re-pricing.
- v1 decision: output = simulated box scores + summaries; user compares to book lines
  manually. **No odds source yet** — this is the biggest open item (needs a historical
  prop-odds source, likely paid; ask the user).

## Rules that must not be broken
- **No look-ahead.** Everything is fit "as of" a date (`pipeline.fit_bundle(as_of)`); pre-game
  inputs (`pregame_inputs`, `spec_for_matchup`) must only use earlier games. Backtests use
  rosters from recent games + the official injury report from before tip (`scripts/test_week.py`).
- **Engine/viewer separation.** Engine never imports viewer code; recorder never touches the
  engine RNG; same seed -> identical log (`tests/test_replay.py`).
- Validate calibration (PIT coverage, reliability), not just MAE.

## Current state (all committed)
Data: 6 seasons downloaded and processed (2021-22 .. 2026-27 through Nov 22; ~7,400 games).
Built: parser (box-score exact), player agent, team/pace/fouls, learned coach agent (+ per-coach
effects), late-game strategy, clutch usage, rest/back-to-backs, team defense, home court,
score effects (calibrated), league drift adjustment, pair-specific assists, parameter
uncertainty per sim, injury report reader with learned play probabilities, slate runner,
pipeline with calibration, backtests, and a React/SVG court viewer with FastAPI server.

## Key results (so you don't redo them)
- Engine team totals match held-out games within ~1 per stat.
- One-week out-of-sample test (Nov 16-22 2026, pre-game info only): model beats each player's
  last-10 average by ~2-3% MAE on pts/reb/ast/3PM; middle-50% coverage 53-54% (good) except 3PM
  (61-63%, too wide). Over/under vs. a last-10 pseudo-line when >=60% confident: 64-73% —
  **not a real betting edge measure** (books are sharper).
- Regression: actual ~ 0.7*sim + 0.3*last10 -> recent form adds info the model misses (role
  changes). Not fixed by: shorter half-life, less shrinkage, or more seasons (3 seasons @365d
  half-life ~= 2 seasons @120d). Next idea: faster-reacting per-player adjustment.
- Per-coach tendencies: ~no gain (expected minutes already encode coach habits). Kept, shrunk.
- Correlations (SGP): most pairs match; teammate assists->points too weak (0.06 vs 0.18) and
  opponent stars' points (0.03 vs 0.14-0.17) -> likely missing a shared game-level factor.
- Team defense fix: predicted margin sd 3.3 -> 6.0, corr with actual 0.24 -> 0.33.
- Learned injury play probabilities: Probable 91%, Questionable 52%, Doubtful 2.4%.

## Known gaps / next steps (in suggested order)
1. Odds source + CLV tracking (needs user decision on a provider).
2. Shared game environment (correlations for SGPs); 3PM distributions too wide.
3. Faster role-change adaptation; players returning from injury aren't on recent rosters.
4. Memory: fitting >2-3 seasons swaps on the old Mac (lineup columns are Python lists;
   converting them to int arrays would roughly halve memory).
5. Travel/altitude, playoffs, rare events (technicals, heaves) not modeled.

## Practical notes
- Setup: see README "Moving to a new machine" (`uv pip install -e '.[dev,viewer]'`, Python 3.14).
  Frontend: `cd viewer && npm install && npm run build`.
- Data lives in `data/` (gitignored). Restore from the GitHub release asset (see README
  "Moving to a new machine") or re-run `scripts/fetch_data.py` (~1-3 h/season, stats.nba.com
  rate-limits and sometimes resets connections; the fetcher is resumable).
- Latest model bundle: `data/models/bundle_2026-11-16_week.pkl` (fit as of 2026-11-16, 2 seasons).
- Tests: `pytest -q` (needs processed 2021-22 data).
- The old machine often ran out of disk (macOS swap); the fetcher stops below 800 MB free.

# Public / affordable NBA tracking-derived and spatial data (short of raw x,y movement)

Research date: 2026-11-26. Many target sites (pbpstats.com, bball-index.com, api.pbpstats.com/docs) are JavaScript-rendered and returned only page titles to the fetch tool, so several price/coverage details could not be verified and are listed under Gaps. Statements labeled "unverified / from prior knowledge" in Inferences are not sourced and should be checked before relying on them.

## Q1. stats.nba.com / nba_api tracking endpoints: what exists, per-game vs season-only, how far back

### Takeaway
nba_api exposes about 14 player-tracking ("Pt") endpoints plus shot charts, hustle, Synergy play types and matchup endpoints. The most useful per-game ones are BoxScorePlayerTrackV3, BoxScoreHustleV2, BoxScoreMatchupsV3 and ShotChartDetail. The league dashboards (LeagueDashPtStats etc.) are season aggregates, but they take DateFrom/DateTo, so they can be pulled "as of" a date. Tracking began league-wide in 2013-14. **Important: NBA.com's Terms of Use explicitly ban using NBA Statistics "in connection with any gambling activity (including legal gambling activity)".**

### Cited Findings
- The nba_api endpoint list (139 endpoints) includes these tracking endpoints: BoxScorePlayerTrackV3, LeagueDashPtDefend, LeagueDashPtStats, LeagueDashPtTeamDefend, LeagueDashPlayerPtShot, LeagueDashTeamPtShot, LeagueDashOppPtShot, PlayerDashPtPass, PlayerDashPtReb, PlayerDashPtShotDefend, PlayerDashPtShots, TeamDashPtPass, TeamDashPtReb, TeamDashPtShots. It also has ShotChartDetail, BoxScoreMatchupsV3, BoxScoreHustleV2, HustleStatsBoxScore, LeagueHustleStatsPlayer/Team, SynergyPlayTypes, MatchupsRollup and LeagueSeasonMatchups. Only V3 of the player-tracking box score is listed (no BoxScorePlayerTrackV2). — [nba_api table of contents](https://github.com/swar/nba_api/blob/master/docs/table_of_contents.md)
- LeagueDashPtStats takes `DateFrom`/`DateTo` (date_from_nullable/date_to_nullable), PlayerOrTeam (Player/Team), and PtMeasureType in {SpeedDistance, Rebounding, Possessions, CatchShoot, PullUpShot, Defense, Drives, Passing, ElbowTouch, PostTouch, PaintTouch, Efficiency}. Example SpeedDistance output: DIST_FEET, DIST_MILES (off/def), AVG_SPEED (off/def). — [nba_api leaguedashptstats doc](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguedashptstats.md)
- BoxScoreMatchupsV3 is per game (input: `game_id`) and returns home/away player matchup tables that include partial possessions. — [hoopR nba_boxscorematchupsv3](https://search.r-project.org/CRAN/refmans/hoopR/html/nba_boxscorematchupsv3.html); a Python example uses a 2017-18 game ID (0021700807) — [nba-apiv3 on libraries.io](https://libraries.io/pypi/nba-apiv3)
- LeagueSeasonMatchups returns season totals per offense/defense player pair, with GP, MATCHUP_MIN and PARTIAL_POSS. — [hoopR nba_leagueseasonmatchups](https://rdrr.io/cran/hoopR/man/nba_leagueseasonmatchups.html)
- League-wide optical tracking began in 2013-14 (SportVU in all 29 arenas, data released publicly on stats.nba.com). Second Spectrum replaced SportVU starting in 2017-18. — [Wikipedia: Player tracking (NBA)](https://en.wikipedia.org/wiki/Player_tracking_(NBA)); [NBA.com SportVU release](https://www.nba.com/mavs/nba-introduces-next-level-analytics-with-sportvu); [Wikipedia: SportVU](https://en.wikipedia.org/wiki/SportVU)
- NBA.com Terms of Use, Section 9: statistics may be used only for "legitimate news reporting or private, non-commercial purposes". They may not be used in any fantasy game or commercial product, and (9(iv)) not "in connection with any gambling activity (including legal gambling activity)". Using them in a database of "comprehensive, regularly updated statistics" needs express prior consent. Attribution to NBA.com is required. The terms do not name scraping or bots explicitly. — [NBA.com Terms of Use](https://www.nba.com/termsofuse)

### Inferences
- Per-game vs season-only, by endpoint (from the endpoint signatures above and prior knowledge of nba_api; game_id inputs for the box scores were verified only for MatchupsV3):
  - **Per game (best for no-look-ahead):** ShotChartDetail (one row per shot with LOC_X/LOC_Y, zone, distance, action type, game_id and event number, so it joins to the PBP the user already has); BoxScorePlayerTrackV3 (speed, distance, touches, passes, contested/uncontested FG, rebound chances, per player per game); BoxScoreHustleV2 (deflections, contested shots, screen assists, loose balls, box-outs, charges); BoxScoreMatchupsV3 (defender-offensive player pairs: partial possessions, matchup minutes, points/FGA/assists allowed, switches).
  - **Season/aggregate, but date-filterable:** the LeagueDash*Pt* and PlayerDashPt* families (e.g., PlayerDashPtShots: closest-defender distance 0-2/2-4/4-6/6+ ft, shot clock, dribbles, touch time; PlayerDashPtPass: passes made/received and assists by teammate (who passed to whom); PlayerDashPtReb: contested rebounds and rebound chances). With DateFrom/DateTo you can rebuild "as of" snapshots, but each date needs one call (expensive, though fine with daily snapshots going forward).
  - **Season-only (likely no date filter):** SynergyPlayTypes (play-type frequency/PPP per player/team). Unverified: I believe it has no DateFrom/DateTo, so "as of" backtests would need snapshots taken in real time, or would have to use only prior-season values.
- Unverified, from prior knowledge: ShotChartDetail goes back to about 1996-97; hustle stats start around 2015-16 (partial) or 2016-17; Synergy play types on NBA.com start in 2015-16; BoxScoreMatchups / season matchups start in 2017-18 (consistent with the 2017-18 game-ID example above). All 6 seasons the user has (2021-22 onward) should be covered by every endpoint listed.
- ToS risk: the gambling clause applies to the user's existing nba_api PBP pipeline too, not just tracking data. Private non-commercial personal use is the one carve-out, but betting is explicitly named. Flag this to the user. It is a legal/ToS issue, not a technical blocker.

### Gaps
- I could not fetch official start-season documentation for hustle, Synergy play types or matchups. Verify by calling each endpoint with an old game_id or season.
- I did not confirm whether SynergyPlayTypes and PlayerDashPtPass accept date ranges (the parameter docs were not fetched).
- stats.nba.com rate limits are not officially documented (the user's notes already mention resets and throttling).

## Q2. Third-party sites: what each offers, price, API

### Takeaway
pbpstats (free MIT Python package plus a website/API) is the most useful third-party source: it turns the PBP the user already has into possessions, lineups and shot-zone/assisted splits. Dunks & Threes has a REST API (EPM and box-score predictions). CTG (~$7.50/mo) and BBall Index (~$52.50/yr, unverified) are cheap but are web dashboards with no confirmed bulk export. Synergy is enterprise-only via Sportradar (12-month contracts, quote-based). Basketball-Reference forbids aggressive scraping.

### Cited Findings
- **pbpstats (package):** MIT-licensed. Supports stats.nba.com and data.nba.com sources for NBA/WNBA/G League. Adds the lineup on the floor for every event, builds possession data (start/end time, score margin, how the previous possession ended), and splits shots/rebounds/assists by shot zone. — [pbpstats GitHub](https://github.com/dblackrun/pbpstats); [pbpstats docs](https://pbpstats.readthedocs.io/en/v1.1.1/). It can aggregate possession stats by entity type, including 'lineup' and 'lineupopponent'. — [pbpstats quickstart](https://pbpstats.readthedocs.io/en/latest/quickstart.html)
- **pbpstats API:** documented at api.pbpstats.com/docs (Swagger). Code examples call endpoints like get-all-season-stats with EntityType=Lineup/LineupOpponent. — [pbpstats-api-code-examples](https://uithub.com/dblackrun/pbpstats-api-code-examples); an R wrapper (FastBreakR) covers its endpoints — [FastBreakR pbpstats](https://jessekartes.github.io/FastBreakR/articles/pbpstats.html). One third-party list describes it as offering possession, lineup, on-off and WOWY data and calls it paid. — [awesome-nba-data list](https://awesome.ecosyste.ms/lists/jovanipink%2Fawesome-nba-data) (pricing not verified on the site itself)
- **Cleaning the Glass:** the CTG Insider tier (articles, discussion, stats) costs $7.50/month per CTG's own (undated) page. — [CTG thank-you page](https://cleaningtheglass.com/thank-you/)
- **BBall Index:** a Fanspo-hosted subscribe page lists the "Data & Tools Package" at $5.00/mo or $52.50/yr. The feature text on that page was placeholder, so treat it as unverified. — [Fanspo BBall Index subscribe](https://fanspo.com/bball-index/subscribe). It offers LEBRON (O/D) ratings and a player lookup tool. — [BBall Index LEBRON intro](https://www.bball-index.com/lebron-introduction/)
- **Dunks & Threes:** EPM (offense/defense), per-75 and advanced stats, skill percentiles, live-game shot density charts. Premium subscribers can enter custom minutes to update predictions. It has a REST API (/api/v1/documentation) covering EPM, E-Skills, season/team ratings, game win probabilities and **box-score predictions across dates and seasons**. No price is shown on the homepage. — [dunksandthrees.com](https://dunksandthrees.com/)
- **Synergy (Sportradar):** play-type categorization of every possession (iso, P&R, post-up, transition, spot-up...), pick-and-roll details, lineups, shot-by-shot coordinates. — [Sportradar Synergy overview](https://developer.sportradar.com/basketball/reference/synergy-basketball-overview); "only available for 12 month non-prorated contract period". Some endpoints include just one earlier season (e.g., 2021-22), and current-season access requires contacting sales. — [Sportradar Synergy FAQ](https://developer.sportradar.com/basketball/reference/synergy-basketball-faqs). A competitor says pricing requires direct consultation (biased source). — [Scouting4U vs Synergy](https://basketball.scouting4u.com/vs/synergy)
- **Basketball-Reference / Sports Reference:** asks users not to "aggressively spider" its sites (this violates its terms), rate-limits bot traffic, and its blocks reset after 24 h. — [SR Data Use](https://www.sports-reference.com/data_use.html); [SR bot traffic](https://www.sports-reference.com/bot-traffic.html). A third-party scraper claims a limit of ~20 requests/min (not official). — [Apify Basketball-Reference scraper](https://apify.com/lulzasaur/basketball-reference-scraper?fpr=data)

### Inferences
- Unverified, from prior knowledge: CTG offers garbage-time-filtered four factors, shot-location frequency/accuracy (rim/short mid/long mid/corner 3/non-corner 3) by player and team, and on/off. Its value to this project is mostly as a sanity check, since the user can compute the same from PBP plus shot charts. Basketball-Reference has per-season shooting-by-distance, % assisted and corner-3 splits, plus a per-game shot chart page; all of it is derivable from nba_api. BBall Index sells tracking-derived skill grades (e.g., rim protection, perimeter isolation defense, matchup difficulty, shot-making) that are season-level, so they are poor for as-of backtests.
- "NBA Shot Charts" (named in the brief): I found no distinct, verifiable product. Community shot-chart sites generally re-serve ShotChartDetail data.
- For no-look-ahead pricing, the D&T API's dated box-score predictions could serve as an independent benchmark/prior to blend with the sim (similar to the 0.7*sim + 0.3*last10 finding). Its terms and price need checking.

### Gaps
- Could not read pbpstats.com, api.pbpstats.com/docs or bball-index.com (JS-rendered). Current pbpstats API price/auth, BBall Index export options and the D&T subscription price are all unconfirmed.
- Synergy individual pricing is unknown (quote-only). It is likely far beyond "affordable".

## Q3. Which sources support "as of a past date" (per-game data) for no-look-ahead backtests

### Takeaway
Per-game, joinable-by-game_id data is available from ShotChartDetail, BoxScorePlayerTrackV3, BoxScoreHustleV2 and BoxScoreMatchupsV3 (all nba_api), and pbpstats possessions (computed from PBP). These can be aggregated as of any date. The dashboards with DateFrom/DateTo are a second-best option. Synergy play types, BBall Index, CTG and season-level LEBRON/EPM are season snapshots: safe only as prior-season inputs, unless dated history exists (the D&T API claims coverage "across dates").

### Cited Findings
- BoxScoreMatchupsV3 takes game_id (per game). — [hoopR](https://search.r-project.org/CRAN/refmans/hoopR/html/nba_boxscorematchupsv3.html)
- LeagueDashPtStats supports DateFrom/DateTo. — [nba_api doc](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguedashptstats.md)
- pbpstats builds per-possession records with lineups from stats.nba.com/data.nba.com PBP. — [pbpstats GitHub](https://github.com/dblackrun/pbpstats)
- The D&T API serves box-score predictions and ratings "across dates and seasons". — [dunksandthrees.com](https://dunksandthrees.com/)

### Inferences
- Recommended pull: for each game already in `data/`, fetch ShotChartDetail (by team/season, then filter), BoxScorePlayerTrackV3, BoxScoreHustleV2 and BoxScoreMatchupsV3. That is about 3 extra calls per game, roughly 7,400 x 3 = ~22k calls. At the user's observed stats.nba.com pace this is likely many hours per season, but it is resumable like the existing fetcher.
- Season-only sources (SynergyPlayTypes) should be lagged: use last season's values, or snapshot daily from now on.

### Gaps
- Not verified whether BoxScorePlayerTrackV3/HustleV2 return data for every game in 2021-22..2026-27 (spot-check needed).

## Q4. Which give the most signal for shot quality, 3PM rates, assist networks, defensive matchups

### Takeaway
Shot quality and 3PM: ShotChartDetail (location/zone per shot) plus the closest-defender and catch-and-shoot/pull-up splits (PlayerDashPtShots, LeagueDashPlayerPtShot). Assist networks: PlayerDashPtPass (passer to receiver, passes and assists) plus PBP assists. Defensive matchups: BoxScoreMatchupsV3/LeagueSeasonMatchups (partial possessions per defender-offense pair). These map directly to the project's known gaps: 3PM distributions too wide, teammate assist-to-points correlation too weak, and opponent stars' correlation.

### Cited Findings
- LeagueDashPtStats measure types include CatchShoot, PullUpShot, Passing, Drives, Possessions (touches), Rebounding, Defense. — [nba_api doc](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguedashptstats.md)
- Matchup data gives partial possessions and matchup minutes per defender-offense pair. — [hoopR leagueseasonmatchups](https://rdrr.io/cran/hoopR/man/nba_leagueseasonmatchups.html)
- Synergy adds play type per possession and shot coordinates (enterprise). — [Sportradar Synergy overview](https://developer.sportradar.com/basketball/reference/synergy-basketball-overview)

### Inferences
- **3PM too wide:** model 3PA as corner vs. above-break (ShotChartDetail) and catch-and-shoot vs. pull-up (PtShots). Shrink make rates per shot type rather than per player overall, and use contested/open (closest defender) splits as context. This should tighten per-player 3P% variance and give the sim per-shot make probabilities.
- **Assist networks / SGP:** PlayerDashPtPass gives passes, not just assists, between pairs (potential assists, i.e., passes leading to shots). This would make the "pair-specific assists" piece pass-driven, which could strengthen the assists-to-points coupling (0.06 vs 0.18 actual).
- **Defensive matchups:** per-game matchup minutes let the sim choose who guards whom and adjust usage/efficiency for opponent stars. This is relevant to the opponent-star points correlation (0.03 vs 0.14-0.17), though a shared game-pace/environment factor is probably the bigger fix.
- **Rebounding:** BoxScorePlayerTrackV3 rebound chances plus PtReb contested rebounds improve rebound-prop allocation.
- **Priority (cost/benefit):** 1) ShotChartDetail, 2) BoxScoreMatchupsV3, 3) PlayerDashPtPass (date-ranged snapshots), 4) BoxScorePlayerTrackV3, 5) pbpstats for possession and lineup features, 6) optional cheap paid sites (CTG/BBall Index) only for validation. Synergy is not worth it at this budget.

### Gaps
- No published evidence was found quantifying how much these features improve prop prediction or calibration. This needs the user's own backtest.

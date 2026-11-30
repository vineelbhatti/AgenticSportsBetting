# Public / free / leaked basketball player-tracking (x,y) datasets

Researched 2026-11-26. Bottom line: **I found no public x,y tracking data for any NBA season after 2015-16, and nothing for 2023-24 or later.** The only large 5-on-5 set is the partial 2015-16 SportVU leak (about 630 games, Oct 27 2015 to Jan 23 2016). Everything newer is either computer-vision research data (small, 3x3, video-based) or commercial (Second Spectrum, Hawk-Eye/Sportradar, SkillCorner).

## Q1: 2015-16 SportVU logs on GitHub (linouk23, sealneaward, neilmj, Hugging Face)

### Takeaway
All of these are copies of one source: the SportVU game logs that NBA.com used to post publicly and later took down. Checked directly: 636 files (.7z, 3.79 GB compressed), dated 2015-10-27 to 2016-01-23. That is about half of one season, at 25 Hz, in JSON. None of the copies has a clear license from the rights holder, so the legal status is grey. Useful only for movement and spacing priors, not for backtests.

### Cited Findings
- linouk23/NBA-Player-Movements ships "raw SportVU data logs" as JSON, in the folder `data/2016.NBA.Raw.SportVU.Game.Logs`. No license is shown in the README. — [GitHub linouk23](https://github.com/linouk23/NBA-Player-Movements)
- GitHub API check (run 2026-11-26): the folder holds **636 .7z files, 3.79 GB total**. Parseable dates run from **2015-10-27 to 2016-01-23**. Ten files have a malformed name prefix (all 12.05.2015). The repo has no license field, about 758 stars, and its last push was 2023-10-01. — [GitHub API](https://api.github.com/repos/linouk23/NBA-Player-Movements/contents/data/2016.NBA.Raw.SportVU.Game.Logs)
- sealneaward/nba-movement-data is a backup copy of neilmj's BasketballData repo. It ships the data as a 7z archive, plus scripts for JSON-to-CSV and half-court conversion and a `fixed_shots.csv` with corrected shot times and locations. The repo is MIT-licensed. Its README says the NBA stopped public access to this movement data. — [GitHub sealneaward](https://github.com/sealneaward/nba-movement-data)
- neilmj/BasketballData is the original upload. Besides `2016.NBA.Raw.SportVU.Game.Logs` it has folders named NCAAM.Player.Tracking, 2015 EuroBasket, 2015 NBA Summer League and 2016 Olympics prep exhibitions. It shows no license or description. I did not check what those other folders contain. — [GitHub neilmj](https://github.com/neilmj/BasketballData)
- Hugging Face dcayton/nba_tracking_data_15_16 has subsets of 5, 25 and 100 games, plus "600+" (all). Each moment has quarter, game clock, shot clock, ball x/y/z and x/y for each player, merged with play-by-play. Known issues:
  - some events or moments have no coordinates;
  - coordinates "bleed" into neighboring events.

  No license is stated. The card says 2015-16 was the last season with public tracking data. — [HF dcayton](https://huggingface.co/datasets/dcayton/nba_tracking_data_15_16)
- Sampling rate is 25 times per second. — [Wikipedia SportVU](https://en.wikipedia.org/wiki/SportVU); [U of Toronto course project](https://www.cs.toronto.edu/~urtasun/courses/CSC2541_Winter17/project_2.pdf)
- Academic papers describe it as "the only large-scale tracking dataset available for 5-on-5 basketball… 630 games" and call it outdated. — [arXiv 2503.18282](https://arxiv.org/html/2503.18282v1)
- The data "used to be freely available on NBA.com, but was recently removed". No exact date or reason is given. — [nicholashoffs blog](https://nicholashoffs.github.io/analytics/sportvup1)
- In Jan 2016 the NBA and STATS announced SportVU-derived data for media outlets. This is about the same time the public game logs stop. — [SVG 2016-01-22](https://www.sportsvideo.org/2016/01/22/nba-stats-to-make-sportsvu-player-tracking-available-to-media-outlets/)

### Inferences
- The date range ends Jan 23 2016, about when NBA.com stopped posting. So "the 2015-16 season" really means the first ~3 months, about 630 of 1,230 games.
- Legal status: the data was originally published by NBA.com under its ToS (non-commercial, no gambling use; see Q5). The GitHub MIT license covers only that repo's code and cannot relicense STATS/NBA data. Using it privately to fit priors is low-risk in practice. Redistributing it or using it commercially or for betting is not authorized.
- Useful for: spacing distributions, off-ball movement, shot-clock dynamics, defender-distance-on-shot priors, pace within a possession. The style of play is 10 years old (3PA rate was much lower), so priors need drift adjustment.

### Gaps
- No primary statement from the NBA or STATS on why or when the logs were removed, or on what terms the copies may be used.
- Not verified whether any of the 636 files are duplicates or corrupt.

## Q2: Kaggle, Hugging Face, Zenodo, Figshare, academic datasets; other leagues; synthetic

### Takeaway
Besides re-uploads of the 2015-16 SportVU data, the public basketball datasets are computer-vision benchmarks: 3x3 games, short clips, or available on request only. None gives season-scale positions for a pro league, and none covers EuroLeague, NCAA, WNBA or FIBA game tracking at scale.

### Cited Findings
- **TrackID3x3** (2025) is a public dataset for 3x3 basketball tracking, player ID and pose, built from indoor and outdoor fixed cameras and drones. It has about 155,797 frames, with court coordinates estimated for the indoor and outdoor subsets. Code and data are at github.com/open-starlab/TrackID3x3. — [arXiv 2503.18282](https://arxiv.org/abs/2503.18282v2)
- **BasketLiDAR** (2025) combines LiDAR and multi-view cameras for professional 5-on-5 and 3-on-3 games, with 3D positions. It has 4,445 frames and is available on request. — [arXiv 2508.15299](https://arxiv.org/pdf/2508.15299)
- **TeamTrack** (2024) covers soccer, basketball and handball video MOT, with about 279,900 frames total. It is on Kaggle (atomscott/teamtrack). — [arXiv 2404.13868](https://arxiv.org/html/2404.13868v1)
- The Hugging Face "basketball_tracking" entries (TrainingDataPro/UniqueData) are ball bounding-box image sets or paid samples. They do not contain player x/y. — [HF UniqueData](https://huggingface.co/datasets/UniqueData/basketball_tracking)
- neilmj's repo has an NCAAM.Player.Tracking folder and FIBA, Summer League and Eurobasket folders. I did not check their contents. — [GitHub neilmj](https://github.com/neilmj/BasketballData)
- A 2020 review says most basketball tracking research has used SportVU (STATS) and Second Spectrum data. — [arXiv 2007.10550](https://arxiv.org/pdf/2007.10550v1)

### Inferences
- I found no Kaggle competition built on basketball coordinate tracking. The NFL Big Data Bowl (10 Hz Next Gen Stats) has no NBA equivalent. — [Kaggle NFL BDB 2025](https://kaggle.com/competitions/nfl-big-data-bowl-2025/overview)
- A broadcast-video pipeline is the only real path to fresh (2024-25+) positions without paying, for example a TrackID3x3/TeamTrack-style tracker on game video. It is heavy engineering, the footage is copyrighted, and it would only cover the frames the camera shows.
- I found no synthetic basketball tracking dataset. Generative trajectory papers train on the 2015-16 SportVU data.

### Gaps
- Zenodo and Figshare were not searched directly (tool-call budget).
- I found no public EuroLeague, WNBA or NCAA x,y datasets. I did not run per-league searches beyond one combined query.

## Q3: Competitions and hackathons (NBA Hackathon, Sloan, SportVU challenges, Second Spectrum releases)

### Takeaway
The NBA Hackathon did give participants tracking data, but only inside the event and invite-only. I found no public release of Second Spectrum-era (2017-18 to 2022-23) or Hawk-Eye-era (2023-24+) tracking.

### Cited Findings
- The NBA's first hackathon was invite-only in Manhattan. It provided over 5 GB of data, including player tracking down to 1/25th of a second. The article is undated. — [TechCrunch](https://techcrunch.com/?p=1395537)
- Second Spectrum was the official optical tracking provider and began league-wide tracking in 2017-18, replacing SportVU. — [Wikipedia Player tracking (NBA)](https://en.wikipedia.org/wiki/Player_tracking_(NBA))
- The Hugging Face card says tracking data for the last eight seasons is private and unreleased. — [HF dcayton](https://huggingface.co/datasets/dcayton/nba_tracking_data_15_16)
- SkillCorner's site links an "Analytics Cup". I did not see what data it releases. — [SkillCorner basketball](https://skillcorner.com/basketball)

### Inferences
- Hackathon and conference data is shared under event NDAs and not posted afterward. I did not find public mirrors.

### Gaps
- Exact NBA Hackathon years and data terms, and whether any SkillCorner Analytics Cup includes basketball data, are unverified.

## Q4: Academic data-sharing programs

### Takeaway
I found no formal program that gives researchers NBA tracking data. Academic access appears to come through individual agreements with the vendor or a team, or through the 2015-16 leak.

### Cited Findings
- My search found no Sloan–Second Spectrum research data agreement. The 2020 review does not explain how researchers got data. — [arXiv 2007.10550](https://arxiv.org/pdf/2007.10550v1)
- **Current vendors:**
  - Hawk-Eye (Sony) has been the NBA tracking provider since 2023-24, capturing 3D player and ball data (pose / skeletal).
  - Sportradar is the exclusive data distributor and builds tracking datasets with Hawk-Eye.

  — [NBA PR](https://pr.nba.com/nba-sony-hawk-eye-innovations-partnership); [SVG 2023](https://www.sportsvideo.org/2023/03/09/nba-taps-sonys-hawk-eye-for-data-tracking-beginning-with-2023-24-season)
- Synergy's platform combines play tracking with Hawk-Eye pose data. It was reported as contracted by 17 teams. — [Guardian via PressReader](https://www.pressreader.com/usa/the-guardian-usa/20231021/282522958143935)
- The WNBA (Genius Sports / Second Spectrum) and the G League (Second Spectrum) have tracking, but it is commercial. — [NBA PR WNBA](https://pr.nba.com/wnba-genius-sports-tracking-data); [NBA PR G League](https://pr.nba.com/nba-g-league-second-spectrum)
- **SkillCorner (commercial):**
  - x/y for all 10 players at 25 fps plus ball XYZ, derived from broadcast video;
  - covers NBA, NCAA, EuroLeague and others, more than 130k games back to 2017-18;
  - I saw no free or research tier on its site.

  — [SkillCorner basketball](https://skillcorner.com/basketball)

### Inferences
- For current-season positions, realistic options are paid: Sportradar/Hawk-Eye (likely team- or enterprise-priced) or SkillCorner (broadcast tracking, likely the cheapest commercial route). Both need a sales inquiry.

### Gaps
- No pricing or academic terms were found for Sportradar, Hawk-Eye or SkillCorner.

## Q5: Partial positional data from the NBA app, League Pass, NBA.com, other web endpoints

### Takeaway
I found no public NBA web or app endpoint that serves live or archived player x,y. Public stats.nba.com tracking is aggregated (speed, distance, touches, defender distance), and shot charts give shot x/y only. The NBA.com ToS bans using NBA statistics for any gambling activity, including legal gambling, and bans commercial use.

### Cited Findings
- **NBA.com Terms of Use:**
  - §9(i): stats only for "legitimate news reporting or private, non-commercial purposes";
  - §9(iv): may not be used "in connection with any gambling activity (including legal gambling activity)";
  - §9(v): no fantasy or commercial products;
  - §9(vi): no live or near-live services;
  - §1: no reproducing or republishing content;
  - §8: no circumventing or reverse-engineering the Mobile Service.

  — [NBA.com Terms of Use](https://www.nba.com/termsofuse)
- Hawk-Eye 3D data feeds the NBA Replay Center. A 2023 NBA app avatar demo (overlaying a fan on a player) was announced without a release date. — [NPR 2023](https://www.npr.org/2023/02/19/1158161994/nba-app-avatar-feature); [SVG 2021](https://www.sportsvideo.org/2021/08/19/nba-looks-to-the-future-with-hawk-eye-tracking-tech-at-summer-league-wnba-commissioners-cup/)
- **Aggregated public tracking:**
  - STATS/NBA made SportVU-derived tracking stats available to fans and media (aggregates, not coordinates);
  - nba_api / stats.nba.com still expose player-tracking aggregates and shot x/y.

  — [NBA PR SportVU](https://pr.nba.com/stats-llc-nba-sportvu-player-tracking-data)

### Inferences
- If a consumer 3D or 2D "dot" game tracker exists in the NBA app, scraping it would breach §8 and §9(iv). Any data from it is legally unusable for a betting model. The project's existing stats.nba.com use falls under the same §9(iv) clause, which the user should know about.
- Practical free substitute: the shot x/y (LOC_X/LOC_Y from shotchartdetail) already available via nba_api, plus tracking aggregates (closest-defender buckets, touches, drives, catch-and-shoot vs. pull-up). These are current-season, dated by game, and so usable with no look-ahead.

### Gaps
- I did not inspect the NBA app or League Pass network traffic. Whether a hidden 2D tracker endpoint exists is unverified.
- Reddit (r/nbadiscussion, r/sportsanalytics) and Google Dataset Search were not searched directly (tool budget).

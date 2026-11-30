# Official and licensed providers of NBA player/ball tracking data (x,y over time)

Researched 2026-11-26. About 16 search/fetch calls. Most primary sources are from 2021-2025. I found few 2026-dated sources, so the 2026-27 status is mostly inferred from long-term contracts.

## 1. Who captures NBA tracking data now? (Hawk-Eye / Sony vs. Second Spectrum)

### Takeaway
Since 2023-24, Sony's Hawk-Eye has done the league-wide optical capture: 3D skeletal tracking with 29 body points per player plus the ball, captured at 60 fps. Second Spectrum (Genius Sports) no longer does the primary capture. It still provides team analytics, 2D "markings" files, and League Pass graphics. The NBA itself (its stats team, on AWS) processes the raw Hawk-Eye data.

### Cited Findings
- In March 2023 the NBA and Sony's Hawk-Eye signed a multiyear deal starting in 2023-24. It is the first time NBA tracking captures the game in real time in 3D. — [NBA PR](https://pr.nba.com/nba-sony-hawk-eye-innovations-partnership); [Sports Video Group](https://www.sportsvideo.org/2023/03/09/nba-taps-sonys-hawk-eye-for-data-tracking-beginning-with-2023-24-season); [ESPN](https://www.espn.com/nba/story/_/id/35818363/nba-use-hawk-eye-tracking-system-follow-players-ball)
- Hawk-Eye replaced the earlier Second Spectrum system, which used 6 rafter cameras and tracked player torsos in 2D. Hawk-Eye uses 14 standardized cameras and tracks 29 body points plus the ball in 3D, in near-real time (Guardian, Oct 2023, as summarized in search results; the full page returned 403). — [Guardian via PressReader](https://www.pressreader.com/usa/the-guardian-usa/20231021/282522958143935)
- Stated uses of the Hawk-Eye data: officiating (replay review; eventually automatic out-of-bounds and goaltending calls), analytics, and virtual game recreations. The league and Hawk-Eye had been collecting data since 2019 at Summer League and in 6 arenas. — [Front Office Sports, Mar 2023](https://frontofficesports.com/article/nba-establishes-expands-technology-partnerships/)
- The Guardian reported that Hawk-Eye provides raw data only. It also reported that, after pressure from teams, the markings/2D role went back to Second Spectrum. The NBA says Second Spectrum was always meant to keep providing 2D markings files. Before the 2023-24 season, team staffers raised concerns about the Hawk-Eye rollout. — [Guardian via PressReader](https://www.pressreader.com/usa/the-guardian-usa/20231021/282522958143935); [Yardbarker](https://www.yardbarker.com/nba/articles/nba_team_staffers_had_contentious_call_with_league_over_hawk_eye_concerns/s1_13132_39432086)
- AWS re:Invent 2025 talk ("NBA Inside the Game powered by AWS"). The raw data is optical (no sensors on players) and Hawk-Eye builds the system. It is captured at 60 fps with 29 skeletal points (x,y,z) per player. The NBA stats team processes it on AWS: terabytes in S3, about 10 streams per game, about 100 Flink apps per game. Pose data exists for about 3 seasons. Center-of-mass tracking goes back 14+ years. (Source is an auto-generated transcript summary, so details may contain errors.) — [DEV Community recap](https://dev.to/kazuya_dev/aws-reinvent-2025-nba-inside-the-game-powered-by-aws-building-the-nbas-new-stats-program-spf307-383l)
- Amazon's "NBA Inside the Game" stats platform launched with the 2025-26 season. — [TechBuzz](https://www.techbuzz.ai/articles/amazon-unveils-ai-that-tracks-29-body-parts-for-nba-stats)
- In the 2023 expansion, Second Spectrum was named Official NBA League Pass Augmentation Provider and Official NBA Team Basketball Analytics Provider. It is building "Dragon" with the NBA and continues to serve all 30 teams. — [NBA PR](https://pr.nba.com/nba-genius-sports-second-spectrum-expanded-partnership); [BusinessWire](https://www.businesswire.com/news/home/20230309005413/en/NBA-and-Genius-Sports-Second-Spectrum-Expand-Partnership-to-Deepen-NBA-League-Pass-Innovations-With-Enhanced-Basketball-Analytics-and-Develop-New-Next-Gen-Platform/)

### Inferences
- Raw tracking for 2024-25 onward comes from the NBA/Hawk-Eye pipeline. Second Spectrum works downstream of that data rather than owning it.
- The "about 3 seasons" of pose data matches 2023-24 through 2025-26 at the time of the late-2025 talk.

### Gaps
- I found no public contract length for Hawk-Eye. I also found no 2026 confirmation that the 2023 arrangement is unchanged.
- Hawk-Eye/Sony does not appear to sell NBA data to anyone outside the league. I found no source saying it does.

## 2. Second Spectrum / Genius Sports: who gets raw NBA tracking, and is there an individual tier?

### Takeaway
Second Spectrum's NBA tracking goes to the league, the 30 teams, and media/League Pass. Genius feeds it into its own analytics and betting products. I found no individual, developer, research or academic tier and no published price. Genius sells betting data to licensed operators, not to individual bettors.

### Cited Findings
- Genius bought Second Spectrum in May 2021 for about $200M. — [Yahoo/Sportico](https://news.yahoo.com/genius-sports-buys-ballmer-backed-203001769.html)
- Second Spectrum was the NBA's official optical tracking provider from 2017-18 (replacing SportVU). The league-wide contract gave raw data and its Eagle platform to all 30 teams. — [Wikipedia](https://en.wikipedia.org/wiki/Player_tracking_(NBA)); [NBA PR 2021](https://pr.nba.com/nba-announces-multiyear-partnership-sportradar-second-spectrum)
- "All official NBA tracking data will continue to be integrated into Genius Sports' basketball insights and analytics engine." — [NBA PR 2023](https://pr.nba.com/nba-genius-sports-second-spectrum-expanded-partnership)
- Genius's privacy notice says it provides data directly to betting operators, or indirectly through turnkey sportsbook solutions, for "creation, pricing, trading and risk management of betting markets." — [Genius Sports player privacy notice](https://www.geniussports.com/policies/sports-player-privacy-notice)
- BetVision is a B2B product for sportsbooks. It combines low-latency streams with real-time odds, player stats and the betslip. Genius pitched a basketball version in 2025. Known adopters (FanDuel, Caesars, Fanatics, Hard Rock) are reported for the NFL. — [SBC News 2025](https://sbcnews.co.uk/europe/uk/2025/09/26/genius-sports-basketball/); [SVG](https://www.sportsvideo.org/2023/11/16/fanduel-taps-genius-sports-betvision-platform-for-nfl-live-streams/); [Techopedia](https://sports.techopedia.com/news/hard-rock-bet-sportsbook-expands-partnership-with-genius-sports-adding-betvision/index.html)
- Genius/Second Spectrum also does tracking for the WNBA (every arena from 2024) and the G League. — [NBA PR (WNBA)](https://pr.nba.com/wnba-genius-sports-tracking-data); [NBA PR (G League)](https://pr.nba.com/nba-g-league-second-spectrum)
- Historical: from 2018, Sportradar and Genius were non-exclusive US distributors of official NBA betting data to licensed operators and platform providers. — [NBA PR 2018](https://pr.nba.com/nba-betting-data-partnerships-sportradar-genius); [NBA PR extension](https://pr.nba.com/nba-sportradar-genius-sports-group-partnerships)
- A low-reliability university wiki says such feeds require an enterprise agreement and are not public. It gives no price. — [Brown VR wiki](https://www.vrwiki.cs.brown.edu/applications-of-vr/vr-in-sports/troubleshooting-tips-for-nba-apiprivacy-laws-for-nba-api)

### Inferences
- An individual realistically cannot license raw NBA tracking from Genius/Second Spectrum. The customers are leagues, teams, broadcasters and sportsbooks.
- Since Sportradar became the exclusive worldwide NBA data distributor in 2023-24 (section 3), Genius probably no longer distributes official NBA betting data. Its NBA role is mainly team analytics and media. This is inference, not confirmed.

### Gaps
- No pricing or individual/research access found. No Reddit threads on pricing turned up.
- Not checked: Genius investor filings (10-K / 20-F) for NBA contract terms in 2025-26.

## 3. Sportradar (exclusive NBA data distributor), Stats Perform/Opta, SportsDataIO and others

### Takeaway
Sportradar is the exclusive worldwide distributor of NBA data, including player tracking, from 2023-24 through 2030-31. It licenses tracking to enterprises such as sportsbooks, broadcasters and performance firms, at undisclosed prices and under strict ToS. Its public developer API (with a self-serve trial) covers play-by-play and event data, but I found no documented tracking/x,y-over-time endpoint. Stats Perform/Opta has no current NBA tracking role. SportsDataIO and other resellers offer no positional tracking.

### Cited Findings
- Announced Nov 2021: Sportradar is "the exclusive provider of NBA data worldwide" starting 2023-24. The deal includes "expanded distribution rights regarding the use of player tracking data," and the NBA got an equity stake. Sportradar is also the global distributor of official NBA/WNBA betting data and of live video to international sportsbooks. — [NBA PR](https://pr.nba.com/nba-sportradar-global-partnership); [NBA.com](https://www.nba.com/news/nba-sportradar-announce-landmark-long-term-global-partnership)
- Exclusive through 2030-31. Reported as an 8-year deal with about a 3% NBA stake. Pre-deal reports put its value around $250M over 6 years, so these figures conflict. — [Yahoo/Sportico](https://news.yahoo.com/nba-grabs-3-data-giant-125318714.html); [RealGM](https://basketball.realgm.com/wiretap/243105/Sportradar-Close-To-Six-Year-$250M-Deal-With-NBA)
- Sportradar markets itself as the "exclusive worldwide distributor of NBA player tracking data," for media, broadcasting, fantasy and tech companies (page about the 2024-25 season). — [Sportradar blog](https://sportradar.com/content-hub/blog/elevate-your-nba-coverage-with-sportradars-cutting-edge-solutions/?lang=en-us)
- Known tracking licensees:
  - FanDuel: deal runs through 2030-31. The 2022 announcement said FanDuel would use player tracking data to build props. — [SportBusiness](https://sportbusiness.com/news/sportradar-fanduel-extend-nba-data-agreement); [Sportradar](https://sportradar.com/content-hub/news/industry-leaders-sportradar-and-fanduel-sign-long-term-agreement-for-official-nba-data-through-2030-31-season/)
  - NBC Sports regional networks: NBA Advanced Data and GameFrame for 2025-26 and 2026-27. — [Sportradar](https://sportradar.com/content-hub/news/sportradar-to-power-nba-fan-experiences-across-nbc-sports-regional-sports-networks-through-advanced-data-and-enhanced-visual-storytelling/)
  - Orreco (Dec 9 2025): "real-time, deep NBA player tracking and event data," described as the first high-performance company to use it this way. The format (x,y or skeletal) is not stated. — [Sportradar](https://sportradar.com/content-hub/news/orreco-integrates-official-nba-tracking-data-from-sportradar-to-strengthen-ai-powered-athlete-performance-platform/)
- Sportradar NBA API v8 says it "updates in real-time, with live event positional data." The term is not defined and no tracking endpoints are listed. API calls need authentication. Push feeds are a Realtime add-on and are not in the self-issued trial. — [Sportradar NBA v8 docs](https://developer.sportradar.com/docs/read/basketball/NBA_v8); [Sportradar NBA FAQ](https://developer.sportradar.com/basketball/v5/reference/nba-faq)
- Sportradar Official Media Data Addendum (updated Aug 25 2025): the league owns all rights in Official Data. Customers may not create new or derivative data points from Official Data or Advanced Statistics without Sportradar's written approval. — [Sportradar addendum](https://developer.sportradar.com/Official_Media_Data_Addendum)
- Synergy (owned by Sportradar) sells manually tagged play-type data from its own tracking and tagging system. This is not x,y tracking. — [Sportradar Synergy docs](https://developer.sportradar.com/basketball/reference/synergy-basketball-overview)
- Stats Perform (STATS SportVU) was the NBA's tracking partner from 2013 to 2017. Its current Opta Tracking pages do not claim NBA coverage, and its SportVU pages are old marketing. — [Wikipedia SportVU](https://en.wikipedia.org/wiki/SportVU); [Stats Perform Opta Tracking](https://www.statsperform.com/opta-tracking/)
- SportsDataIO offers 6 feed types (Competition, Event, Player, Betting, Fantasy, News/Images) and no positional tracking. Pricing is sales-led; a third-party estimate puts it at $500-1,000+/mo. Reselling the feed is not allowed. — [SportsDataIO feeds](https://sportsdata.io/developers/available-data-feeds); [Vendr](https://www.vendr.com/marketplace/sportsdataio); [SportsDataIO licensing](https://sportsdata.io/help/data-rights-and-licensing-questions)
- Goalserve's NBA plans cost $250 for 1 month, $900 for 6 and $1,500 for 12, with no positional tracking. — [Goalserve prices](https://www.goalserve.com/sport-data-feeds/nba-api/prices)

### Inferences
- "Live event positional data" in Sportradar's API most likely means event coordinates, such as shot locations, rather than continuous 25-60 fps tracking. Raw tracking seems to be sold only through custom enterprise deals.
- Because of the derivative-data clause, even a licensed media/API customer could not freely build new model features from Official Data without approval. An individual building a betting model would need a bespoke license, which is very unlikely to be offered or affordable.

### Gaps
- No price was found for any NBA tracking license (Sportradar, Genius or Hawk-Eye).
- Not confirmed: whether Sportradar sells raw x,y streams or only derived tracking stats to sportsbooks.

## 4. Has the NBA released tracking data publicly since SportVU (2013-16)?

### Takeaway
No raw tracking has been released publicly since the leaked or posted 2015-16 SportVU logs (about 631 games). The NBA publishes only tracking-derived aggregates on NBA.com: speed/distance, touches and similar, plus newer AWS-era metrics such as xFG% and Gravity. As of late 2025 there is "nothing formal yet" for public access to the raw 29-point data.

### Cited Findings
- 2015-16 SportVU raw logs: player and ball x,y at 25 Hz for about 631 games. They are in the GitHub repo linouk23/NBA-Player-Movements and mirrors (rajshah4/BasketballData), with a Hugging Face loader. The Hugging Face card calls 2015-16 "the last season with publicly available tracking data." — [Hugging Face dataset](https://huggingface.co/datasets/dcayton/nba_tracking_data_15_16); [NBAsportvu R pkg](https://rdrr.io/github/imadmali/NBAsportvu)
- A 2020 paper notes that the tracking data for the last eight seasons is private and unreleased. — [arXiv 2007.10550](https://arxiv.org/pdf/2007.10550v1)
- In 2016 STATS and the NBA made SportVU-derived stats available to media and fans (aggregates). — [NBA PR](https://pr.nba.com/stats-llc-nba-sportvu-player-tracking-data); [SVG 2016](https://www.sportsvideo.org/2016/01/22/nba-stats-to-make-sportsvu-player-tracking-available-to-media-outlets/)
- In 2021 the NBA said fans and media can keep accessing "advanced player-tracking data at NBA.com." These are aggregated stats. — [NBA PR 2021](https://pr.nba.com/nba-announces-multiyear-partnership-sportradar-second-spectrum)
- AWS re:Invent 2025: new NBA.com stats include xFG%, a clutch filter, Gravity, and planned Leverage Score and Handle Score. Raw pose data is shared with teams and broadcast partners (ABC, NBC, Prime Video, Peacock). There is "nothing formal yet" for public raw access, though hackathons are being considered. — [DEV Community recap](https://dev.to/kazuya_dev/aws-reinvent-2025-nba-inside-the-game-powered-by-aws-building-the-nbas-new-stats-program-spf307-383l)

### Inferences
- For 2024-25 through 2026-27, the only legally accessible tracking information for an individual is the derived stats on NBA.com, which nba_api can reach (the tracking/hustle/xFG-type endpoints).
- Using stats.nba.com programmatically is itself governed by NBA.com terms. Not verified here.

### Gaps
- I did not check the NBA.com ToS for commercial or betting use of the derived stats.
- No sign of any NBA academic data-sharing program. The NBA hackathon idea was speculative in the talk.

## 5. Recent (2024-2026) licensing news

### Takeaway
The structure has been stable since 2023-24. Hawk-Eye captures, the NBA/AWS process, Sportradar distributes exclusively (to 2030-31), and Genius/Second Spectrum serves teams and media. Recent news is about new enterprise licensees (Orreco in Dec 2025, NBC RSNs for 2025-27) and the AWS stats platform (2025-26). Nothing has opened access to individuals.

### Cited Findings
- Sept 2024 (approximate): Sportradar markets itself as exclusive worldwide distributor of NBA tracking. — [Sportradar blog](https://sportradar.com/content-hub/blog/elevate-your-nba-coverage-with-sportradars-cutting-edge-solutions/?lang=en-us)
- Aug 2025: Sportradar updated its media data addendum with the derivative-data restrictions. — [Sportradar addendum](https://developer.sportradar.com/Official_Media_Data_Addendum)
- 2025-26: NBA Inside the Game (AWS) launched. — [TechBuzz](https://www.techbuzz.ai/articles/amazon-unveils-ai-that-tracks-29-body-parts-for-nba-stats)
- Dec 2025: Orreco tracking-data license through Sportradar. — [Sportradar](https://sportradar.com/content-hub/news/orreco-integrates-official-nba-tracking-data-from-sportradar-to-strengthen-ai-powered-athlete-performance-platform/)
- 2025-26 and 2026-27: NBC Sports RSNs use Sportradar NBA Advanced Data and GameFrame. — [Sportradar](https://sportradar.com/content-hub/news/sportradar-to-power-nba-fan-experiences-across-nbc-sports-regional-sports-networks-through-advanced-data-and-enhanced-visual-storytelling/)

### Inferences
- For this project, licensed raw tracking is effectively out of reach. Practical options are: NBA.com derived tracking stats (current seasons), the 2015-16 SportVU logs (historical, for research), or estimating positions from broadcast video (a separate topic, and a ToS risk).

### Gaps
- I found no 2026-dated news on NBA data licensing changes. I did not search Sportico, SBJ or The Athletic paywalled coverage directly.

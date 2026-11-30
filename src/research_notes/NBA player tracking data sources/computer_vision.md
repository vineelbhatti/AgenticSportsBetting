# Building NBA Tracking Data (x,y) from Broadcast Video with Computer Vision

## Open-source tools and pipelines (court homography, detection/tracking, jersey re-ID, ball)

### Takeaway
Every part of the pipeline has open-source code: court keypoints and homography, detection, tracking, team clustering and jersey OCR. Still, nothing turns a full broadcast game into clean per-player x,y tracks. The most complete public basketball pipeline is the Roboflow tutorial from September 2025, and it only handles short clips at 1-2 FPS on a T4 GPU.

### Cited Findings
- **Roboflow "basketball AI" tutorial (Sept 30, 2025, Piotr Skalski).**
  - **Detection:** RF-DETR-S (Apache 2.0) is fine-tuned on a custom 10-class dataset: player, jersey number, ball, rim, referee and others.
  - **Tracking:** SAM2 tracks players, prompted with RF-DETR boxes from the first frame.
  - **Teams:** SigLIP embeddings plus UMAP and K-means split players into two teams.
  - **Jersey numbers:** Fine-tuned SmolVLM2 and a ResNet-32 classifier. A number is linked to a player mask when Intersection-over-Smaller-Area is at least 0.9. It is confirmed after 3 identical predictions, sampled every 5 frames.
  - **Code:** Released as a Colab notebook (roboflow-ai/notebooks, "basketball-ai-how-to-detect-track-and-identify-basketball-players.ipynb").
  - [Roboflow blog](https://roboflow.com/blog/identify-basketball-players)
- **Jersey OCR accuracy (same tutorial):** SmolVLM2 scored 56% out of the box and 86% after fine-tuning. A ResNet-32 classifier scored 93% on the test set. Training data was about 3.6k jersey crops from the 2025 NBA Playoffs, and the classes are very imbalanced ("8" has 315 samples, "6" has 8). Detection mAP is not reported; the post only cites RF-DETR-S beating YOLO11-L on COCO. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players)
- **Stated limitations of the Roboflow tutorial:**
  - It was tested only on short clips where all players are visible in the first frame. Longer clips need a component that re-prompts SAM2.
  - SAM2 produces fragmented masks after shots or passes.
  - Recognition is weakest for distant players, such as corner shooters.
  - Motion blur, occlusion and similar uniforms are named as core challenges.
  - Camera cuts are not addressed.
  - Court keypoints and homography are not part of this tutorial.
  - [Roboflow blog](https://roboflow.com/blog/identify-basketball-players)
- **Roboflow `sports` repo:** Lists a basketball court keypoint dataset (`basketball-court-detection-2`) and a basketball jersey-number OCR dataset next to its soccer assets. Roboflow describes the repo as a testing ground for its models. — [roboflow/sports README](https://raw.githubusercontent.com/roboflow/sports/main/README.md)
- **Court keypoints:** A Roboflow post fine-tunes RF-DETR keypoint models on that dataset, which has 33 court landmarks. — [Roboflow RF-DETR keypoint blog](https://roboflow.com/blog/train-rf-detr-keypoint)
- **Homography method:** Roboflow's soccer calibration tutorial trains a keypoint model, computes a homography, and maps points with a ViewTransformer. The same method carries over to basketball. — [Roboflow camera calibration blog](https://blog.roboflow.com/camera-calibration-sports-computer-vision/)
- **KaliCalib (2022, MMSports calibration challenge):** Predicts keypoint heatmaps, then fits a court-to-image homography with RANSAC. It is an academic basketball court-registration baseline. — [arXiv 2209.07795](https://arxiv.org/pdf/2209.07795)
- **HoopVision (GitHub, mosmar99):** Uses YOLOv12 detection, Supervision ByteTrack and SIFT or SuperPoint+LightGlue homography, and outputs a top-down minimap. It notes that players blocking court lines make keypoint detection hard. Hobby or student project scale. — [GitHub HoopVision](https://github.com/mosmar99/HoopVision)
- **Stanford CS231n "Hoops Radar" student paper:** Maps players and ball to a 2D court via homography. It reports two problems: broadcast cameras don't show the full court and film it from an angled side view, and the homography is hard to compute in many frames. — [CS231n paper](https://cs231n.stanford.edu/papers/text_file_840593527-LaTeXAuthor_Guidelines_for_CVPR_Proceedings%20(3).pdf)
- **Other repos:**
  - ykeselman/players-tracking-and-id filters out off-court detections and projects a 2D court with a reverse homography. — [GitHub](https://github.com/ykeselman/players-tracking-and-id)
  - A UGM thesis reports YOLOv8m basketball player detection at mAP@50 = 0.91 and compares ByteTrack with BoT-SORT. This comes from a search summary; I did not read the thesis. — [UGM repository](https://etd.repository.ugm.ac.id/home/detail_pencarian_downloadfiles/1666472)
- **Community example:** A Roboflow forum thread (AFL, not basketball) shows practitioners struggling with persistent identity when combining RF-DETR, ByteTrack and OCR. — [Roboflow forum](https://discuss.roboflow.com/t/building-afl-player-tracking-jersey-recognition-pipeline-with-rf-detr-bytetrack-need-guidance-on-team-classification-ocr-amp-persistent-identity/12261)

### Inferences
- **Maturity:** The components are mature (detection, court keypoints, homography, short-horizon tracking). Gluing them into a full-game system is not. That glue covers re-prompting after cuts, identity that persists across a game, ball 3D height, and off-screen players. It is research or engineering work, not a download-and-run tool.
- **Identity:** Jersey OCR at about 90% per crop, combined with voting over frames, could plausibly give reliable identity for most of a possession. Distant or occluded players and duplicate-looking numbers would remain error sources.
- **Ball:** I found no open-source basketball ball tracker with reported accuracy, and broadcast ball tracking gives image-plane positions only. A monocular broadcast cannot recover the ball's 3D height (needed for shot arcs) without extra modeling.

### Gaps
- I found no detection mAP or tracking HOTA figure for the Roboflow basketball pipeline.
- I found no benchmark of an open-source basketball ball tracker.
- I did not verify whether the roboflow/sports repo ships basketball homography code, beyond the datasets.

## Academic work and commercial broadcast-tracking vendors (how close to optical; do they sell to individuals)

### Takeaway
Academic trackers do well on short basketball broadcast clips. Vendors such as SkillCorner and Stats Perform AutoStats sell full-game broadcast tracking, including the NBA, but only to teams, leagues and media, with pricing behind sales calls. I found no evidence of sales to individuals. The NBA's official optical tracking (Sony Hawk-Eye) is far richer and is not publicly available.

### Cited Findings
- **SportsMOT academic benchmarks (basketball, soccer, volleyball broadcast clips):** Reported HOTA scores have risen over time:
  - MixSort-OC about 74.1, Deep-EIoU 77.2, GTA 81.04, and a 2026 SAM 3 + Deep-EIoU mask-propagation method 87.2 on the test set.
  - Per-sequence basketball validation results in ARC-SORT run in roughly the 80s to low 90s HOTA.
  - Scores come from different papers and splits, so they are not strictly comparable. They also measure image-space tracking on short clips, not court-coordinate accuracy.
  - [GTA arXiv 2411.08216](https://arxiv.org/pdf/2411.08216); [Selective Mask Propagation arXiv 2606.13033](https://arxiv.org/pdf/2606.13033); [Deep-EIoU](https://ar5iv.labs.arxiv.org/html/2306.13074); [ARC-SORT arXiv 2610.22306](https://arxiv.org/pdf/2610.22306)
- **Long-term identity:** A 2025 paper on long-term player tracking notes that camera movement makes in-frame position unreliable, so field registration is needed. — [arXiv 2502.21242](https://arxiv.org/pdf/2502.21242)
- **Broadcast vs. optical accuracy (independent study, soccer):** Crang et al. (Journal of Sports Analytics, 2026; arXiv 2508.19477) compared three commercial broadcast computer-vision providers against TRACAB Gen 5 optical tracking on one 2022 World Cup match. Position RMSE ranged from about 1.68 m to 16.39 m, and speed RMSE from 0.34 to 2.38 m/s, depending on the provider. Providers are not named in the material I saw. — [SAGE](https://journals.sagepub.com/doi/10.1177/22150218261445834); [arXiv 2508.19477](https://arxiv.org/pdf/2508.19477v1)
- **SkillCorner vendor validation (soccer):** SkillCorner reports high accuracy against Premier League tracking data across 10 camera positions. The material I saw gives no meter-level figures. — [SkillCorner](https://www.skillcorner.com/articles/does-camera-position-and-capture-style-affect-tracking-quality)
- **Off-screen players:** A DeepMind/Liverpool paper frames off-screen players as multi-agent imputation; it is soccer work. — [Sci. Reports 2022](https://www.nature.com/articles/s41598-022-12547-0)
- **Imputation methods tested on basketball:** TranSPORTmer handles imputation and ball inference and is evaluated on basketball datasets. — [arXiv 2410.17785](https://arxiv.org/html/2410.17785v2)
- **Ignoring off-screen players is costly:** A July 2026 preprint reports that ignoring them inflates error substantially in broadcast-based analytics (soccer). — [arXiv 2607.11548](https://arxiv.org/abs/2607.11548)
- **SkillCorner basketball product:**
  - Broadcast-only tracking: full-court x,y for all 10 players at 25 fps, plus x,y,z ball, from a single broadcast feed.
  - Off-camera players are "predicted using deep learning."
  - Coverage: NBA, NCAA, EuroLeague and others; 19 competitions, 130,000+ games, back to 2017-18.
  - Delivery: web hub, AWS flat files or API.
  - Customers named: Orlando Magic, University of Florida, BYU, "a number of NBA teams."
  - No pricing, no quantified accuracy and no mention of individual buyers. Access is through "Get a Demo."
  - [SkillCorner basketball](https://skillcorner.com/basketball)
- **Stats Perform AutoStats:** Basketball tracking from broadcast video only, synced with play-by-play to detect drives, screens, isolations and so on.
  - It is claimed to be "similar to" in-venue systems, with no accuracy figures given.
  - It started with college games and NBA draft prospects and has grown to 15+ leagues.
  - Customers include the Orlando Magic, FIBA and ESPN.
  - [SVG interview, Mar 2024](https://www.sportsvideo.org/2024/03/13/svg-sit-down-stats-performs-brian-orefice-on-how-player-tracking-with-ai-remote-based-technology-is-possible/)
  - Note: one search summary wrongly credited AutoStats to Sportlogiq; the primary source says Stats Perform.
- **Sportlogiq:** Its site focuses on hockey, football and soccer. I found no basketball broadcast-tracking product or public pricing. CB Insights lists pricing only behind a paywall. — [Sportlogiq technology](https://sportlogiq.com/en/technology/); [CB Insights](https://www.cbinsights.com/company/sportlogiq/financials)
- **Official NBA tracking:**
  - Sony Hawk-Eye became the official optical tracking system from 2023-24, replacing Second Spectrum's center-of-mass data.
  - It uses 12 cameras per arena and tracks 29 body points per player.
  - [ESPN](https://www.espn.com/nba/story/_/id/35818363/nba-use-hawk-eye-tracking-system-follow-players-ball); [NBA PR](https://pr.nba.com/nba-sony-hawk-eye-innovations-partnership); [SVG](https://www.sportsvideo.org/2023/03/09/nba-taps-sonys-hawk-eye-for-data-tracking-beginning-with-2023-24-season)
- **Second Spectrum:** Kept its League Pass augmentation and team-analytics roles. — [Wikipedia](https://www.wikipedia.org/wiki/Player_tracking_(National_Basketball_Association))

### Inferences
- **Accuracy expectations:**
  - Sub-meter, all-10-players, all-frames data like Hawk-Eye's is not achievable from broadcast.
  - Even the commercial broadcast vendors' soccer errors vary by about 10x between providers.
  - A well-built amateur pipeline would likely sit at the weaker end at first. This is extrapolation, not a measured result.
  - The basketball half-court is small and mostly in frame, which helps relative to soccer.
- **Buying instead of building:** Buying from SkillCorner or Stats Perform as an individual bettor looks unlikely or expensive. Their sales are B2B (teams, leagues, media) and unpriced. A sales inquiry is the only way to know.

### Gaps
- I found no published basketball-specific comparison of broadcast tracking against Hawk-Eye or Second Spectrum.
- I found no public pricing for SkillCorner, Stats Perform AutoStats or Sportlogiq.
- I found no evidence on whether they license to individuals or to betting customers.
- I found no dedicated CVPR 2024-2026 workshop paper on full-game NBA broadcast-to-court reconstruction. MMSports and CVsports exist, but I did not survey their basketball papers in depth.

## Practical issues: camera cuts, replays, occlusion, off-screen players, GPU hours

### Takeaway
Camera cuts, replays, close-ups and off-screen players are the main unsolved engineering problems for an individual. Compute is also heavy: the only measured basketball pipeline runs at 1-2 FPS on a T4. That works out to very roughly 5-30 T4 GPU-hours per game, depending on frame sampling. This range is my estimate.

### Cited Findings
- **Speed:** The Roboflow basketball pipeline runs at about 1-2 FPS on an NVIDIA T4 and is not real-time. SAM2 is the bottleneck and slows as more objects are tracked. Suggested speedups are lower resolution, a smaller SAM2 checkpoint or distillation. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players)
- **Tracking resets:** SAM2 tracking needs re-prompting for long clips, which in practice means after cuts. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players)
- **Partial court views:** Broadcast cameras show only part of the court at an angle, and the homography fails in many frames. — [CS231n Hoops Radar](https://cs231n.stanford.edu/papers/text_file_840593527-LaTeXAuthor_Guidelines_for_CVPR_Proceedings%20(3).pdf)
- **Occluded court lines:** Players covering court lines make keypoint detection hard. — [HoopVision](https://github.com/mosmar99/HoopVision)
- **Vendor approach to off-screen players:** Even SkillCorner has to predict off-camera players with deep learning rather than observe them. — [SkillCorner basketball](https://skillcorner.com/basketball)
- **Academic approach to off-screen players:** Off-screen positions are treated as a separate imputation problem, which is still an active research area in 2026. — [arXiv 2607.11548](https://arxiv.org/abs/2607.11548); [Sci. Reports](https://www.nature.com/articles/s41598-022-12547-0)
- **Replays and shot boundaries:** I found no basketball-specific paper on detecting replays or camera cuts in broadcasts.

### Inferences
- **GPU-hour estimate (my calculation, not sourced):**
  - An NBA broadcast is about 2-2.5 h. At 30 fps that is about 220-270k frames.
  - If roughly 60% of frames are live game-camera footage, that leaves about 150k frames. At 1.5 FPS, that is about 28 T4-hours per game.
  - Sampling at 5 fps instead of 30 cuts this to about 5 T4-hours.
  - Lighter trackers (ByteTrack on YOLO or RF-DETR boxes instead of SAM2) would likely be several times faster, at some cost in identity quality.
- **Required extra components:**
  - Cut and replay detection: a shot-boundary model, or a "court homography confidence" gate.
  - Re-identification after each cut, using jersey number plus team color.
  - Syncing to play-by-play via the game clock.
  - Off-screen imputation.
- **Usefulness for this project:** For a possession simulator, even partial on-ball and half-court data with gaps could be useful. Examples are shot location, defender distance and spacing. Full continuous tracks are not needed for many features.

### Gaps
- I found no measured per-game GPU cost for any full-game basketball pipeline.
- I found no data on the fraction of broadcast time that is usable wide game-camera footage.
- I found no open-source replay or cut detector tuned for NBA broadcasts.

## Video sources and legality (League Pass ToS, copyright/DMCA, YouTube, condensed games)

### Takeaway
Full-game video realistically means League Pass. Its subscriber agreement limits use to personal, non-commercial viewing and forbids copying or reproducing content and circumventing technical measures. Downloading streams to process them breaches the ToS and possibly DMCA §1201. On the other hand, the facts extracted from a game (positions, stats) are generally not copyrightable, per NBA v. Motorola. YouTube highlights and condensed games are not enough for full-game tracking.

### Cited Findings
- **NBA League Pass US Subscriber Agreement (updated June 2023):**
  - Content "may only be used or viewed by you for your personal, non-commercial use only."
  - "You agree not to copy, deep link, reproduce, retransmit, distribute, disseminate, sell, publish…"
  - "You may not attempt to circumvent technological measures employed to control access to, or the rights in, any Service."
  - "Make no modifications to the content."
  - No explicit clauses on automated means, scraping, data mining or AI/ML use.
  - [NBA Subscriber Agreement](https://www.nba.com/subscriberagreement)
- **Other terms:** There is a separate League Pass ToS for outside the US, which I did not read in full. — [NBA League Pass ToU (outside US)](https://www.nba.com/league-pass-termsofuse-outside-us); [NBA.com Terms](https://www.nba.com/terms)
- **NBA v. Motorola (2d Cir. 1997, 105 F.3d 841):**
  - Game statistics are uncopyrightable facts.
  - Reproducing facts from broadcasts did not infringe the broadcast copyright, which protects camera and director choices.
  - The NBA's state misappropriation claim was largely preempted, and the injunction was vacated.
  - [Wikipedia](https://en.wikipedia.org/wiki/National_Basketball_Ass%27n_v._Motorola,_Inc.); [Harvard Cyber opinion copy](https://cyber.harvard.edu/IPCoop/97nati2.html)
- **DMCA §1201:** It bans circumventing access controls; the Copyright Office's example is bypassing a streaming service's password protection. — [Copyright Office 1201 transcript](https://www.copyright.gov/1201/1201_background_transcript.pdf)
- **Stream ripping under §1201 is unsettled:**
  - In Yout v. RIAA, the district court ruled against the stream-ripper. The case is on appeal at the 2d Cir. (No. 22-2760).
  - Experts say what counts as "circumvention" is largely untested.
  - A reported 2026 California ruling, which I could not verify from a primary source, suggests that YouTube stream-ripping can create §1201 liability.
  - [Yout dismissal ruling](https://s3.documentcloud.org/documents/23119282/yout-dismiss-ruling.pdf); [Billboard](https://www.billboard.com/?p=9495075); [Slashdot/TorrentFreak](https://tech.slashdot.org/story/26/02/05/1924252/)
- **Not legal advice:** These are general summaries; specific use should be checked with a copyright attorney.

### Inferences
- **Legal risk:**
  - The output data (positions) is probably safe as facts.
  - Acquiring the video is the risky part: it breaches the contract (ToS), and DRM-stripping League Pass streams would be §1201 circumvention.
  - Screen-capturing playback for private analysis is a grey area. It still violates "not to copy/reproduce," but enforcement against private, non-distributed use looks unlikely. That is a risk judgment, not a legal conclusion.
  - Selling or redistributing the data or video would raise the risk.
- **Condensed games and highlights:**
  - Condensed games (about 10-15 min) and YouTube highlights drop most possessions, dead-ball context and many camera-stable sequences.
  - They are biased toward made shots and highlight plays, which is selection bias for a betting model.
  - They are fine for prototyping and training detectors, but not for per-possession tracking of every game.
- **YouTube full-game uploads:** These are usually unauthorized uploads, which adds a copyright problem.

### Gaps
- I did not read the full outside-US League Pass terms.
- I found no legal commentary specifically on deriving tracking data from broadcast video by individuals.
- I did not confirm what condensed-game lengths and coverage look like in the 2025-26 League Pass.

## Feasibility of processing a full season (~1,230 games) as an individual

### Takeaway
It is technically possible but a large project. Compute alone is roughly 6k-35k T4-hours, which suggests about $2k-$12k at cloud rates; both figures are my estimate. Engineering a robust full-game pipeline (cuts, identity, homography failures, off-screen imputation) and validating it without ground truth is the real bottleneck. Legal exposure on acquiring the video is also real. A pilot on 20-50 games, focused on specific features such as shot location and closest-defender distance, is far more realistic than a full-season dataset.

### Cited Findings
- **Measured throughput:** The only measured basketball pipeline throughput is about 1-2 FPS on a T4. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players)
- **What a full product requires:** Commercial vendors with dedicated teams (SkillCorner: 130,000+ games; Stats Perform AutoStats) still need deep-learning imputation for off-screen players and do not publish basketball accuracy. — [SkillCorner](https://skillcorner.com/basketball); [SVG](https://www.sportsvideo.org/2024/03/13/svg-sit-down-stats-performs-brian-orefice-on-how-player-tracking-with-ai-remote-based-technology-is-possible/)
- **Error spread:** Broadcast tracking quality varies widely even between commercial providers (1.7-16.4 m position RMSE in a soccer study). — [arXiv 2508.19477](https://arxiv.org/pdf/2508.19477v1)

### Inferences
- **Compute (my estimate):**
  - 1,230 games × 5-28 T4-hours is about 6k-35k GPU-hours.
  - Assuming roughly $0.35/hr for a cloud T4 (an unsourced assumption), that is about $2k-$12k.
  - A single local consumer GPU (e.g., an RTX 4090, likely several times faster than a T4) would still need months of continuous running.
  - Storing 1,230 full games of video at a few GB each means several TB.
- **Engineering:** This is months of work for one person, and validation without ground truth is hard. A small hand-labeled set of frames in court coordinates would be needed to measure error.
- **Fit for this project:** The project targets props and SGP correlations. The highest-value tracking-derived features (shot quality, defender distance, spacing, rebounding position) could be extracted from a subset, or only around events: about 2-4 seconds before each shot from the play-by-play. That would cut compute by an order of magnitude.
- **Alternative:** Before building, check the cheaper option of public tracking-derived aggregates from stats.nba.com (e.g., defender-distance shooting splits). Another researcher's scope likely covers this.

### Gaps
- I found no reports of an individual or hobbyist who processed a full NBA season from broadcast.
- I found no sourced cloud GPU pricing; the cost range above rests on my own assumption.

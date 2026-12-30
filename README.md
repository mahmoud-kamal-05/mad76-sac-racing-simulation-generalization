# Transfer Learning and Zero-Shot Generalization in Reinforcement Learning

### Soft Actor-Critic Racing Agents on Unseen Maps with Multiple Opponents

Bachelor thesis project by Mahmoud Kamal, German International University (GIU), Faculty of Engineering. Platform: MAD76, 1:76 miniature cars, in simulation. The words *map* and *track* mean the same here.

Learned driving policies for miniature autonomous cars are usually trained and tested on a single track. This project reproduces the **Soft Actor-Critic (SAC)** agent of the [MAD76](https://github.com/modbas/mad76) reference paper in simulation, then asks: **does the policy still drive track layouts it has never seen?** The answer for the unchanged policy is no, and a chain of one-change-at-a-time experiments fixes that.

![All tracks compared](assets/images/maps_compare.png)

## Final results

All results are **zero-shot**: 48 drives on six held-out tracks (H1-H6) and 64 drives on eight fresh tracks (F1-F8) that were generated right before the final test. Stage 1 uses the last checkpoint of each run, Stages 2 and 3 the checkpoint chosen on separate validation tracks; the table shows the better of two seeds for Stages 2 and 3 (the other seeds are in the sections below).

| Stage | Traffic | Driver | H1-H6, no filter | H1-H6, filter 7 | Fresh tracks |
|---|---|---|---|---|---|
| 1 | none | No-Position + Random-Start + Multi-Map, 3 seeds | **48/48** each | - | **64/64** each |
| 2 | 1 opponent | attempt 5, seed 0 | 44/48 | **48/48** | 62/64 without a filter (filter 7 not tested there) |
| 3 | 3 opponents | Baseline, seed 1 | 26/48 | **48/48** | 41/64 without a filter, **62/64** with filter 7 |

The price of filter 7 is speed: in traffic, laps of these drivers take 21 % (one opponent) and 24 % (three opponents) longer than driving alone.

![All test results on H1-H6](assets/figures/fig_heat_all.png)

## Key results

The numbered list follows the order of the work; "best result so far" statements refer to that moment.

**1. Reproduction (Stage 1, driving without opponents).** Over 50 simulated laps, lap times are 3.325–3.450 s with no violations, which falls inside the range reported for the real cars in the paper.

**2. The unchanged policy does not generalize.** On seven new tracks it left the road within about one second and completed **0 of 56 drives** (mean lap fraction 14 %).

**3. What fixed it.** One ingredient was changed at a time:

| Change | Mean lap fraction on held-out tracks |
|---|---|
| Unchanged Stage 1 policy (baseline) | 14 % |
| Remove the lap-position input (**No-Position** experiment) | 22–26 % |
| + start each episode at a random position (**No-Position + Random-Start** experiment) | 50–74 % |
| + train on five tracks (**No-Position + Random-Start + Multi-Map** experiment) | **94–100 %** |

With the last checkpoints of three seeds, the No-Position + Random-Start + Multi-Map experiment completed all drives on each of **eight held-out tracks**, four of them procedurally generated. All held-out results in this project are **zero-shot**: the agent never trained on these tracks and is not trained further while driving them.

**4. Adding an opponent car.** The curriculum was extended with an opponent on several tracks in six attempts. The first learned the opponent task but lost generalization; the second kept it by selecting checkpoints on the validation tracks V1 and V2; the third (three seeds) completed **29–40 of 48 laps** with an opponent on the six held-out tracks H1–H6 (zero-shot); the fourth (closer opponents in training, checkpoint chosen on 48 validation drives) completed **35–36 of 48**. The opponent-free control stayed at 48 of 48 throughout, so the remaining failures are collisions.

**5. Throttle safety filter.** A rule-based layer on top of the learned policy lowers the throttle when an opponent within the 0.30 m sensing range is in the car's path; it never steers. Its setting was chosen on V1 and V2 only (64 drives) and then tested once on H1–H6: the attempt-4 actor went from 35 to **41 of 48 laps**, collisions fell from 13 to 7, and the opponent-free control stayed at 48 of 48. Side contacts and the collisions on the sharp track H3 remained.

**6. Fine-tuning with a time-to-contact penalty (attempt 5, two seeds).** The attempt-4 actor was trained for 1,500 more episodes with a penalty for closing in on an opponent in its own lane and more stationary training opponents. It completed **44 of 48 laps** (91.7 %) without the filter and **45 of 48** with it, zero-shot on the six held-out tracks, the best results of the project. A second seed completed **39 of 48** (43 with the filter): the gain over attempt 4 appeared in both seeds but depended strongly on the seed.

**7. Crash analysis and throttle-and-steering safety filter.** All 13 remaining collisions of the best actor were analysed step by step; none was unavoidable (6 stationary or slow-moving opponents in the path, 4 overtaking manoeuvres that were too narrow, 3 opponent lane changes during an overtake). A second filter adds evasive steering around an opponent in the path; chosen on V1 and V2, it completed **44 of 48** with both seeds of attempt 5 (no filter: 44 and 39; throttle filter: 45 and 43). It equalised the seeds but did not reach 48 of 48.

**8. Attempt 6: extended perception range.** Same as attempt 5 (same start network, reward, opponents, budget and seeds), but the car also sees 0.15 m behind to 0.50 m ahead and the opponents' lateral speed (29 inputs; the new weights start at zero). Validation-selected actors: **41/48** and **37/48** against 44 and 39 in attempt 5; last actors: 41 and 41 against 39 and 36. The extended perception did not improve the result within the same budget, so the best result stays **45/48** (attempt 5, seed 0, throttle filter).

**9. Attempt 6 continued to 4,000 episodes.** Both seeds of attempt 6 were continued from 1,500 to 4,000 episodes in a copy of their run folders (`tools/run_v6x.sh`; about 18.3 h and 17.7 h for all 4,000 episodes). The validation-selected actors completed **42/48** (seed 0, now from episode 1,792) and **37/48** (seed 1, still the actor of episode 128), and **44/48** and 39–40/48 with the safety filters. The last actors went in different directions: seed 0 fell to **28/48** (19 collisions), seed 1 stayed at **41/48**. The opponent-free control stayed at 48/48 for all four actors. Longer training did not help, and validation-based selection protected the reported result from the decline of seed 0. The best result stays **45/48**.

**10. Speeds in the held-out test.** All 23 Stage 2 actors were driven again through the 48 test drives while recording the ego speed (`tools/test_speeds.py`, data in `data/test_speeds/`); laps and collisions matched the reported tests exactly. The ego car averaged **0.397–0.473 m/s**, 1.4–1.7 times a normal-speed opponent (0.281 m/s) and 5–6 times a slow-moving one (0.078 m/s), so it overtakes in almost every drive. It hardly slowed down behind a slow car (at most 0.018 m/s difference), and its speed says little about how many laps it completes (correlation 0.19).

**11. Track-boundary safety filters on all 23 Stage 2 actors.** Filter 3 predicts the car 0.2 s ahead (horizon 8 steps, chosen on V1/V2 for the best actor) and corrects actions that would take the rear or front axle off the road; filter 4 joins it with the throttle-and-steering filter. Over the 1,104 test drives of all 23 actors, filter 3 removed **every track departure (54 → 0)** and cut the drives with a rear-axle violation from 223 to 31; filter 4 raised the completed laps from 812 to **978 (73.6 % → 88.6 %)**, improving 21 of the 23 actors to **38–46 of 48**. The best actor (attempt 5, seed 0) stayed at 44/48 with both new filters. Data: `data/stage2_rear_filters/`.

**12. Stage 3 on several tracks, three opponents (seed 0).** The Baseline run starts from attempt 5 seed 0, the Wide-Perception run from attempt 6 continued seed 0 (extended perception range); 4,000 episodes each (18.6 h and 19.9 h). On the 48 held-out test drives with three opponents:

| | Laps before Stage 3 | Laps after (validation-selected) | Collisions before → after | Track departures before → after | Opponent-free |
|---|---|---|---|---|---|
| Baseline | 22/48 | **31/48** (+18.8 pp) | 26 → 16 | 0 → 1 | 48/48 |
| Wide-Perception | 21/48 | **32/48** (+22.9 pp) | 20 → 16 | 7 → 0 | 48/48 |

The generalization survived the training (opponent-free 48/48), but the gain was not confirmed on the 64 validation-map diagnostic drives, and the throttle-based filters 1, 2 and 4 *lowered* the laps with three opponents (20–27/48), partly because drives ran out of time behind stationary cars. Seed 1 follows in item 13 and the Shielded Training run in item 14. Data: `data/stage3_s0/`.

**13. Stage 3, second seed.** Seed 1 of the Baseline and Wide-Perception runs: **26/48** and **23/48** (seed 0: 31 and 32; before training: 22 and 21); opponent-free 48/48. Mean over the seeds: 28.5 and 27.5/48. With three opponents the throttle-based filters have no consistent effect (seed 0 lower, seed 1 higher, up to 33/48); their recorded drives show the car held at a standstill behind stationary or slower cars (34 drives ran out of time). Data: `data/stage3_s1/`, `data/stage3_s0_media_index/`.

**14. Shielded training (filter 2 active while learning, corrected steps penalized).** Did not help. Stage 2 attempt 7 (attempt 5 configuration + shield): 31 and 36/48 without a filter (attempt 5: 44, 39), 43 and 45/48 with filter 2, 46/48 with filter 4 (seed 1) — the actor learned to rely on the filter. Stage 3 Shielded Training: 18/48 (the Baseline run: 31), only 6 collisions but 19 drives out of time — it learned to hang back. A milder version (the Shielded Fine-Tuning run: small penalty, fading shield, corrected actions stored) is compared with a control run in item 16. Data: `data/stage2_attempt7/`, `data/stage3_runS/`, `data/stage3_runF/`.

**15. Filter 5 — passing a stationary car (no training).** Filters 1 and 2 stop behind a stationary car and never steer around it (their evasive steering needs the ego car to be faster than the opponent). Filter 5 keeps moving slowly and steers around it. Passing speed chosen on V1/V2, one test on H1–H6:

| Actor | No filter | Filter 5 | Collisions |
|---|---|---|---|
| Stage 3 Baseline, seed 0 | 31/48 | **34/48** | 16 → 11 |
| Stage 3 Wide-Perception, seed 0 | 32/48 | **34/48** | 16 → 11 |
| Stage 3 Baseline, seed 1 | 26/48 | **37/48** | 18 → 6 |
| Stage 3 Wide-Perception, seed 1 | 23/48 | **37/48** | 21 → 9 |
| Stage 2 attempt 5, seed 0 (1 opp.) | 44/48 | 44/48 | 4 → 3 |

The first filter that helps all Stage 3 actors (mean 28.0 → 35.5 laps). Data: `data/filter5/`.

**16. Shielded fine-tuning (the Shielded Fine-Tuning run) vs. control (the Control Fine-Tuning run).** Both continue the Baseline run for 1,500 episodes. Without a filter: Shielded Fine-Tuning 20/48 (14 track departures), Control Fine-Tuning 28/48 — the shield did not make the agent better on its own. With filter 4: F **38/48** (5 collisions), Control Fine-Tuning 28/48. Data: `data/stage3_runF_runC/`.

**17. Filter 6 — predictive safety filter (no training), all actors.** Filter 5 + a backup check: the action is rolled out a few steps ahead and must leave a safe way to stop, with the opponents predicted along the road. Horizon and opponent prediction chosen per actor on V1/V2, one test on H1–H6. Stage 3 (laps of 48, no filter → filter 5 → filter 6): Baseline s0 31 → 34 → **37**, Baseline s1 26 → 37 → **40**, Wide-Perception s0 32 → 34 → **33**, Wide-Perception s1 23 → 37 → **38**, Shielded Fine-Tuning 20 → – → **39**. Mean of the four actors 35.5 (filter 5) → 37.0 (filter 6); collisions not lower than with filter 5 (≈9.5); the gain comes from fewer departures; laps 26–39 % slower than without a filter (filter 5: 14–21 %). Stage 2 (one opponent) got worse: 44 → 41 and 39 → 37. Opponent-free 48/48 for all. Data: `data/filter6/`, parser `tools/parse_filter6.py`.

**18. Filter 7 - braking later, checking more strictly (no training).** `shield7.py` is filter 6 with half the time gap (0.15 s) and a stricter check: opponents may brake, a 0.012 m safety margin, a check in every step. Settings chosen per actor on V1/V2, one test on H1-H6 (completed laps, collisions):

| Actor | No filter | Filter 6 | Filter 7 | Collisions, none -> filter 7 | Lap time, filter 7 against alone |
|---|---|---|---|---|---|
| Stage 3 Baseline, seed 0 | 31/48 | 37/48 | **43/48** | 16 -> 3 | 1.32x |
| Stage 3 Baseline, seed 1 | 26/48 | 40/48 | **48/48** | 18 -> 0 | 1.24x |
| Stage 3 Wide-Perception, seed 0 | 32/48 | 33/48 | **42/48** | 16 -> 3 | 1.46x |
| Stage 3 Wide-Perception, seed 1 | 23/48 | 38/48 | **47/48** | 21 -> 0 | 1.38x |
| Stage 3 Shielded Fine-Tuning, seed 0 | 20/48 | 39/48 | **42/48** | 14 -> 3 | 1.13x |
| Stage 2 attempt 5, seed 0 | 44/48 | 41/48 | **48/48** | 4 -> 0 | 1.21x |
| Stage 2 attempt 5, seed 1 | 39/48 | 37/48 | **41/48** | 9 -> 0 | 1.22x |

The four main Stage 3 actors (Baseline and Wide-Perception) together: 112 -> **180 of 192 laps**, collisions 71 -> 6. A perfect result on 48 drives does not mean that the car never collides: on the validation drives the best Stage 3 actor completed 57 of 64 laps, with six collisions. Data: `data/filter7/`.

**19. Final training: did not improve the driver.** Two runs continued the Baseline run (seed 0) for 1,500 episodes with more difficult traffic, a short history of observations, a collision penalty that depends on fault and a bonus for every opponent passed. Targeted Training (no filter while learning): 12/48 without a filter, 41/48 with filter 7. Filter-Assisted Training (filter 7 while learning): 4/48 without a filter, 39/48 with it - it depends on its filter. Opponent-free 48/48 for both. Data: `data/final_training/`.

**20. Final test on fresh tracks.** Every earlier decision was made with the results on H1-H6 in view, so the final systems were tested once more on eight new tracks (kidney, boomerang, heart, triangle, dog-bone, L-shape, cross, T-shape; 3-18 m), generated from unused seeds right before the test. Driving alone: **192/192** laps in Stage 1. One opponent (attempt 5, seed 0): **62/64** without a filter, 63/64 with filter 2. Three opponents, four main actors: 168/256 without a filter, **244/256** with filter 7 (collisions 87 -> 10). The other three main actors (Baseline seed 1, both Wide-Perception seeds) were added after the first results without a filter were known, but before those with a filter were read; no actor, filter or setting was changed after the start of the test. Data: `data/fresh_results/`, tracks: `data/fresh/f1`-`f8`; scripts: `tools/make_fresh_tracks.py`, `tools/run_fresh.sh`, `tools/run_fresh2.sh`.

![Results on the fresh tracks](assets/figures/fig_freshres.png)

### Experiment and run names used in the thesis

The generalization experiments are named after what they change; each one adds one change to the one before it.


| Thesis name | Run folder(s) | What it is |
|---|---|---|
| No-Position experiment | `gen_A` | lap-position input removed, training on T1 only |
| No-Position + Random-Start experiment | `gen_C` | No-Position plus a random start position in every episode |
| No-Position + Random-Start + Multi-Map experiment | `gen_B`, `gen_B_s1`, `gen_B_s2` | No-Position + Random-Start plus training on the five tracks T1-T5 |
| Baseline | `gen3_A_s0`, `gen3_A_s1` | Stage 3 from the attempt-5 actor (19 inputs) |
| Wide-Perception | `gen3_B_s0`, `gen3_B_s1` | Stage 3 from the attempt-6 actor (extended perception range) |
| Shielded Training | `gen3_S_s0` | as Baseline, filter 2 active while learning |
| Shielded Fine-Tuning | `gen3_F_s0` | shielded fine-tuning of Baseline |
| Control Fine-Tuning | `gen3_C_s0` | the same fine-tuning without the shield (control) |
| Targeted Training | `gen3_GA_s0` | final training from Baseline, no filter while learning |
| Filter-Assisted Training | `gen3_GS_s0` | final training from Baseline with filter 7 while learning |

### Track names used in the thesis

The thesis names every track by its role; the code and the run folders keep the original file names.

| Thesis name | File name | Role |
|---|---|---|
| T1 | `mad76` | training track 1 (MAD76 track of the reference paper) |
| T2, T3, T4, T5 | `map2`, `map4`, `map6`, `map8` | training tracks 2–5 |
| V1, V2 | `newmap`, `x5` | validation tracks |
| H1, H2, H3 | `map3`, `map5`, `map7` | held-out test tracks |
| H4, H5, H6 | `x6`, `z1`, `z8` | generated held-out test tracks |

Five tracks are scaled-down versions of known tracks: T2 Austria, T3 Porto (F1TENTH), V1 Barcelona, H1 Monaco, H2 Silverstone.

Terms: *slow-moving* opponent = below 0.15 m/s, *stationary* = standing still, *opponent-free control* = the same test drives without an opponent, *throttle safety filter* = `shield.py`, *throttle-and-steering safety filter* = `shield2.py`, *time-to-contact penalty* = `--close-pen`, *extended perception range* = `--wide`.

**Limitations:** the results hold for corners like those of the training tracks; single seeds for some experiments, and no physical experiments.

## Media

| | |
|---|---|
| ![Trajectories](assets/images/trajectories.png) | ![Laps overview](assets/images/laps_overview.png) |

Videos: [`laps.mp4`](assets/videos/laps.mp4) · [`mad76_compare.mp4`](assets/videos/mad76_compare.mp4) · [`stage2_50laps.mp4`](assets/videos/stage2_50laps.mp4) · per-map comparisons in `assets/videos/`

**Drive videos of the Stage 2 tests.** Every recorded test and validation drive of the Stage 2 actors (1,329 drives, top view, ego car blue, opponent red) was rendered as a video. A selection of key drives (the best actor on the sharp track H3, the same drive without and with the throttle safety filter, a collision with a stationary opponent, and others) is in [`assets/videos/drives/`](assets/videos/drives/) with an index. All drives, sorted by actor, evaluation set and filter setting, are in the release [`drive-videos`](https://github.com/mahmoud-kamal-05/mad76-sac-racing-simulation-generalization/releases/tag/drive-videos) (zip files; each folder has an `index.csv` with the track, start, opponent type and result of every drive). Video file names use the original track file names (see the track table above).

Live training dashboard:

![Dashboard](assets/images/live-dashboard3.png)

## Results in pictures (figures of the thesis)

| | |
|---|---|
| ![Generalization overview](assets/figures/fig_overview.png) Held-out tracks: effect of each training ingredient | ![Held-out heatmap](assets/figures/fig_heatmap.png) Laps per held-out track and run |
| ![Attempts summary](assets/figures/fig_attempts_summary.png) Stage 2 attempts: held-out laps and validation collisions | ![Test heatmap](assets/figures/fig_s2_testheat.png) Held-out test of every Stage 2 actor per track |
| ![Crash before/after](assets/figures/fig_v2_crashes.png) Crash drives without a filter and with the throttle-and-steering filter | ![Attempt 5 vs 6](assets/figures/fig_att5_vs_att6.png) Attempt 5 vs attempt 6 (extended perception range), same seed |
| ![Series attempt 5](assets/figures/fig_series_att5.png) Monitoring drives, attempt 5 | ![Series attempt 6](assets/figures/fig_series_att6.png) Monitoring drives, attempt 6 |
| ![Test speeds](assets/figures/fig_test_speeds.png) Ego speed and completed laps in the 48 test drives | |
| ![Attempt 6 over 4,000 episodes](assets/figures/fig_att6x_training.png) Attempt 6 over 4,000 episodes: validation return and training outcomes | ![Series attempt 6 continued](assets/figures/fig_series_att6x.png) Monitoring drives, attempt 6 continued (episodes 1,792 to 3,968) |

| ![Stage 2 new filters](assets/figures/fig_s2_newfilters.png) All 23 Stage 2 actors without a filter and with filters 3 and 4 | ![Six versions](assets/figures/fig_s2_compare_grid.png) Every test drive of the best Stage 2 actor in six versions |
| ![Stage 3 heatmap](assets/figures/fig_s3_heat.png) Stage 3 (three opponents): laps per test track before/after training and with filters | ![Stage 3 summary](assets/figures/fig_s3_summary.png) Stage 3 totals: laps, collisions, departures |
| ![Stage 3 training](assets/figures/fig_s3_training.png) Stage 3 training curves, the Baseline and Wide-Perception runs | ![Stage 3 series](assets/figures/fig_s3_series.png) Stage 3 monitoring drives |
| ![Stage 3 collisions](assets/figures/fig_s3_colltype.png) Stage 3 collisions on the validation maps, before and after | ![All stages](assets/figures/fig_allstages.png) All stages compared on held-out tracks |

| ![Stage 3 both seeds](assets/figures/fig_s3_seeds.png) Stage 3, both seeds, all versions | ![Stage 3 grid](assets/figures/fig_s3_grid.png) Every Stage 3 test drive in six versions (seed 0) |
| ![Before/after](assets/figures/fig_s3_beforeafter.png) Same drive before and after Stage 3 training | ![Shielded training](assets/figures/fig_shieldtrain.png) Shielded training in Stages 2 and 3 |

| ![Filter 5](assets/figures/fig_f5.png) Filter 5 on all actors | ![Filter 6](assets/figures/fig_f6.png) Filter 6 on all seven actors |
| ![Filter 7](assets/figures/fig_f7.png) Filter 7 and the final training | ![Fresh tracks](assets/figures/fig_freshres.png) Final test on the fresh tracks |

All figures of the thesis that were produced by this project are in [`assets/figures/`](assets/figures/) (training curves, collisions and violations per run, map catalogue, picture series).

## Method in brief
- **Simulator:** Python, with an identified vehicle model of the 1:76 MAD76 car (25 ms time step), Frenet-coordinate track representation, 19-input observation space.
- **Agent:** SAC in PyTorch, 256-neuron hidden layers, trained on CPU only.
- **Curriculum:** Stage 1 driving without opponents → Stage 2 one opponent → Stage 3 three opponents (reproduction); Stage 2 later extended to several maps.
- **Evaluation:** protocol rules fixed before testing, fixed start positions and opponent seeds, deterministic actors, several seeds reported separately.

### SAC hyperparameters
| Parameter | Value | Parameter | Value |
|---|---|---|---|
| Time step | 25 ms | Replay buffer | 10⁵ steps |
| Discount γ | 0.992 | Mini-batch | 64 |
| Target smoothing τ | 0.1 | LR critics | 10⁻³ |
| N-step look-ahead | 6 | LR actor | 10⁻⁴ |
| Warm-start steps | 128 | LR α | 3·10⁻⁴ |
| Episode length | 200 steps | Target entropy | −2 |

One SAC update takes about 47 ms, so a run of 2,500–4,000 episodes takes roughly 9–20 hours on a CPU.

## Reproducing the experiments

```bash
git clone https://github.com/mahmoud-kamal-05/mad76-sac-racing-simulation-generalization.git
cd mad76-sac-racing-simulation-generalization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training runs (from thesis Appendix A). Each run writes its checkpoints and logs to `--out`:

| Run | Command |
|---|---|
| No-Position | `python train_gen.py --train-maps mad76 --max-episodes 2500 --out runs/gen_A` |
| No-Position + Random-Start | `python train_gen_B.py --train-maps mad76 --random-start --max-episodes 4000 --seed 0 --out runs/gen_C` |
| No-Position + Random-Start + Multi-Map, seed 0 | `python train_gen_B.py --train-maps mad76 map4 map6 map2 map8 --random-start --max-episodes 4000 --seed 0 --out runs/gen_B` |
| No-Position + Random-Start + Multi-Map, seeds 1 and 2 | same command with `--seed 1 --out runs/gen_B_s1` and `--seed 2 --out runs/gen_B_s2` |
| Stage 2, attempt 3 | `python train_gen2.py --init-actor runs/gen_B/actor_last.pt --seed 0 --actor-lr 3e-5 --p-hard 0.5 --out runs/gen2_v3` |
| Stage 2, attempt 4 | `python train_gen2.py --init-actor runs/gen_B/actor_last.pt --seed 0 --actor-lr 3e-5 --p-hard 0.5 --near-prob 0.5 --val-drives 48 --out runs/gen2_v4` |
| Stage 2, attempt 5 | `python train_gen2.py --init-actor runs/gen2_v4/actor_bestval.pt --seed 0 --actor-lr 3e-5 --p-hard 0.5 --stand-frac 0.6 --near-prob 0.5 --close-pen 0.5 --close-T 0.6 --val-drives 48 --max-episodes 1500 --out runs/gen2_v5` |
| Stage 2, attempt 5, seed 1 | same with `--seed 1 --out runs/gen2_v5_s1` |
| Stage 2, attempt 6 (extended perception) | same as attempt 5 with `--wide --out runs/gen2_v6` (and `--seed 1 --out runs/gen2_v6_s1`) |
| Stage 2, attempt 6 continued to 4,000 episodes | `bash tools/run_v6x.sh` (copies each run folder, continues it with `--max-episodes 4000 --resume`, then runs all tests) |

Evaluation of a trained actor on held-out tracks, without and with opponents:
```bash
python eval_gen.py --actor runs/gen_B/actor_last.pt --maps all
python eval_gen2.py --actor runs/gen_B/actor_last.pt --maps all
```
`eval_gen.py` also drives the MAD76 training track; `eval_gen2.py` skips it. Use `--use-s5` only for actors that were trained with the lap-position input (the Stage 1 baseline). The extra held-out maps (`newmap` and the generated tracks) are loaded by setting `EXTRA_MAPS=1 EXTRA_X=1` before the evaluation command.

## Repository layout
- `train_gen.py`, `train_gen_B.py`, `train_gen2.py`: training (generalization experiments and Stages 2, 3)
- `eval_gen.py`, `eval_gen2.py`: held-out evaluation (without and with opponents)
- `shield.py`: rule-based safety filter (throttle only) on top of a trained actor
- `shield2.py`: throttle-and-steering safety filter: the throttle rule plus evasive steering away from an opponent in the path
- `shield3.py`: track-boundary safety filter (filter 3: predicts the car in the vehicle model and corrects actions that would leave the road) and the throttle, steering and track-boundary safety filter (filter 4)
- `shield5.py`, `shield6.py`, `shield7.py`: filter 5 (steers around stationary cars), filter 6 (predictive, with a backup check), filter 7 (brakes later, checks more strictly)
- `tools/compare_videos.py`, `tools/compare_media.sh`: the same test drive in six versions (no filter, filters 1-4, opponent-free) side by side in one video
- `tools/s3_media.sh`: pictures and videos of Stage 3 before training (starting actors with three opponents) and after training (final actors, with and without the new filters)
- `tools/run_s3.sh`: Stage 3 on several tracks (three opponents, two runs started from the best Stage 2 actors), with all tests and the choice of the new filters
- `diag_g2.py`: collision analysis on the validation tracks, with or without the filter
- `agent_io.py`: loads actors with 19 or 29 inputs; widens a 19-input actor for attempt 6 (new input weights start at zero)
- `view_drive.py`: watch (and optionally save) one drive live
- `record_drives.py`, `render_drives.py`: record every drive of an evaluation set step by step, then render videos from the recordings
- `save_crash_drives.py`: save every collision of a diagnostic run as a video, without and with the filter
- `tools/publish_videos.py`: copies the key drive videos into `assets/videos/drives/` and packs all drive videos into zip files for the release
- `make_series.py`: figure series (grid of checkpoint pictures or dashboard captures over training) for one run
- `collect_for_thesis.py`: gather reduced-size dashboard captures, checkpoint pictures and training tables of every run into one zip for the thesis figures
- `results/`: summaries of the diagnostic and test runs
- `env*.py`, `sac*.py`, `track*.py`, `dynamics.py`, `genlib.py`, `opponents.py`: simulator, SAC agent and track code
- `data/`: MAD76 track and map parameters
- `tools/`: procedural track generator; `tools/make_maps_figure.py` draws all maps coloured by their role (training, validation, test)
- `live_dashboard.py`: live training dashboard
- `assets/`: result images and videos

## References
- F. Tränkle, *Partial end-to-end reinforcement learning of soft-actor-critic agents for miniature robot car racing*, 2026 European Control Conference (ECC), pp. 2136–2141.
- F. Tränkle, [MAD76 GitHub repository](https://github.com/modbas/mad76), 2025.
- T. Haarnoja et al., *Soft Actor-Critic Algorithms and Applications*, arXiv:1812.05905, 2018.

## Author
**Mahmoud Kamal** · [GitHub](https://github.com/mahmoud-kamal-05)
Supervisors: Dr. Yasmine Zaghloul, Prof. Ansgar Meroth

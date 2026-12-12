# Generalizing a SAC Racing Agent to Unseen Tracks (MAD76, 1:76 miniature cars)

Bachelor thesis project, German International University (GIU), Faculty of Engineering.

Learned driving policies for miniature autonomous cars are usually trained and tested on a single track. This project reproduces the **Soft Actor-Critic (SAC)** agent of the [MAD76](https://github.com/modbas/mad76) reference paper in simulation, then asks: **does the policy still drive track layouts it has never seen?** The answer for the unchanged policy is no, and a chain of one-change-at-a-time experiments fixes that.

![All tracks compared](assets/images/maps_compare.png)

## Key results

**1. Reproduction (Stage 1, solo driving).** Over 50 simulated laps, lap times are 3.325–3.450 s with no violations, which falls inside the range reported for the real cars in the paper.

**2. The unchanged policy does not generalize.** On seven new tracks it left the road within about one second and completed **0 of 56 drives** (mean lap fraction 14 %).

**3. What fixed it.** One ingredient was changed at a time:

| Change | Mean lap fraction on held-out tracks |
|---|---|
| Unchanged Stage 1 policy (baseline) | 14 % |
| Remove the lap-position input (**A**) | 22–26 % |
| + start each episode at a random position (**C**) | 50–74 % |
| + train on five tracks (**B**) | **94–100 %** |

With the last checkpoints of three seeds, experiment B completed all drives on each of **eight held-out tracks**, four of them procedurally generated.

**4. Adding an opponent car.** The curriculum was extended with an opponent on several tracks in four attempts. The first learned the opponent task but lost generalization. The second kept it by selecting checkpoints on validation tracks. The third (three seeds) completed **29–40 of 48 laps** with an opponent on six held-out tracks. The fourth (closer opponents in training, checkpoint chosen on 48 validation drives) completed **35–36 of 48**. The remaining failures are collisions; no attempt reached 48 of 48, while the solo control stayed at 48 of 48.

**5. Safety filter.** A rule-based filter on top of the learned policy lowers the throttle when an opponent within the 0.30 m sensing range is in the car's path; it never steers. Six settings were compared on the two validation tracks only (64 drives); the selected one (time gap 0.3 s, lateral width 0.055 m) was then tested once on the six held-out tracks. With the filter the attempt-4 actor completed **41 of 48 laps** (85.4 %) instead of 35, collisions fell from 13 to 7, and the solo control stayed at 48 of 48. Side contacts and the collisions on the sharp map7 remained, so 48 of 48 was not reached.

**6. Fine-tuning with a closing penalty (attempt 5, two seeds).** The attempt-4 actor was trained for 1,500 more episodes with a penalty for closing in on an opponent in its own lane and more standing training opponents. On the six held-out tracks it completed **44 of 48 laps** (91.7 %) without the filter and **45 of 48** with it, the best results so far; the solo control stayed at 48 of 48. A second seed with identical settings completed **39 of 48** (43 with the filter): the fine-tuning raised the lap count over attempt 4 (35 of 48) in both seeds, but by a strongly seed-dependent amount, and the validation diagnostic did not predict the result of either seed.

**7. Crash analysis and safety filter version 2.** All 13 remaining collisions of the best actor were analysed step by step: none was unavoidable (6 standing or crawling opponents in the path, 4 too narrow overtaking manoeuvres, 3 opponent lane changes during an overtaking manoeuvre). Filter version 2 adds evasive steering around an opponent in the path; its setting was chosen on the validation tracks (55 of 64 laps). On the held-out tracks it completed **44 of 48** with both seeds of attempt 5 (no filter: 44 and 39; version 1: 45 and 43). It equalised the seeds, but 48 of 48 was not reached.

**8. Attempt 6: wider sensing range.** Same as attempt 5 (same start network, reward, opponents, 1,500 episodes, seeds 0 and 1), but the car also sees 0.15 m behind to 0.50 m ahead and the opponents' lateral speed (29 inputs; new weights start at zero). Held-out test, validation-selected: **41/48** (seed 0) and **37/48** (seed 1) vs 44 and 39 in attempt 5; last checkpoint: 41 and 41 vs 39 and 36; solo 47/48 and 48/48. The wider sensing did not improve the result within the same budget; the best result stays **45/48** (attempt 5, seed 0, filter v1). Run script: `tools/run_v6.sh`; crash before/after figure: `tools/make_v2crash_figure.py`.

**Limitations (stated in the thesis):** one held-out track with sharp corners, single seeds for some experiments, and no physical experiments.

## Media

| | |
|---|---|
| ![Trajectories](assets/images/trajectories.png) | ![Laps overview](assets/images/laps_overview.png) |

Videos: [`laps.mp4`](assets/videos/laps.mp4) · [`mad76_compare.mp4`](assets/videos/mad76_compare.mp4) · [`stage2_50laps.mp4`](assets/videos/stage2_50laps.mp4) · per-map comparisons in `assets/videos/`

Live training dashboard:

![Dashboard](assets/images/live-dashboard3.png)

## Results in pictures (figures of the thesis)

| | |
|---|---|
| ![Generalization overview](assets/figures/fig_overview.png) Held-out tracks: effect of each training ingredient | ![Held-out heatmap](assets/figures/fig_heatmap.png) Laps per held-out track and run |
| ![Attempts summary](assets/figures/fig_attempts_summary.png) Stage 2 attempts: held-out laps and validation collisions | ![Test heatmap](assets/figures/fig_s2_testheat.png) Held-out test of every Stage 2 actor per track |
| ![Crash before/after](assets/figures/fig_v2_crashes.png) Crash drives without filter and with safety filter v2 | ![Attempt 5 vs 6](assets/figures/fig_att5_vs_att6.png) Attempt 5 vs attempt 6 (wider sensing), same seed |
| ![Series attempt 5](assets/figures/fig_series_att5.png) Monitoring drives, attempt 5 | ![Series attempt 6](assets/figures/fig_series_att6.png) Monitoring drives, attempt 6 |

All figures of the thesis that were produced by this project are in [`assets/figures/`](assets/figures/) (training curves, collisions and violations per run, map catalogue, picture series).

## Method in brief
- **Simulator:** Python, with an identified vehicle model of the 1:76 MAD76 car (25 ms time step), Frenet-coordinate track representation, 19-input observation space.
- **Agent:** SAC in PyTorch, 256-neuron hidden layers, trained on CPU only.
- **Curriculum:** Stage 1 solo driving → Stage 2 one opponent → Stage 3 three opponents (reproduction); Stage 2 later extended to several maps.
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
| A | `python train_gen.py --train-maps mad76 --max-episodes 2500 --out runs/gen_A` |
| C | `python train_gen_B.py --train-maps mad76 --random-start --max-episodes 4000 --seed 0 --out runs/gen_C` |
| B, seed 0 | `python train_gen_B.py --train-maps mad76 map4 map6 map2 map8 --random-start --max-episodes 4000 --seed 0 --out runs/gen_B` |
| B, seeds 1 and 2 | same command with `--seed 1 --out runs/gen_B_s1` and `--seed 2 --out runs/gen_B_s2` |
| Stage 2, attempt 3 | `python train_gen2.py --init-actor runs/gen_B/actor_last.pt --seed 0 --actor-lr 3e-5 --p-hard 0.5 --out runs/gen2_v3` |
| Stage 2, attempt 4 | `python train_gen2.py --init-actor runs/gen_B/actor_last.pt --seed 0 --actor-lr 3e-5 --p-hard 0.5 --near-prob 0.5 --val-drives 48 --out runs/gen2_v4` |
| Stage 2, attempt 5 | `python train_gen2.py --init-actor runs/gen2_v4/actor_bestval.pt --seed 0 --actor-lr 3e-5 --p-hard 0.5 --stand-frac 0.6 --near-prob 0.5 --close-pen 0.5 --close-T 0.6 --val-drives 48 --max-episodes 1500 --out runs/gen2_v5` |
| Stage 2, attempt 5, seed 1 | same with `--seed 1 --out runs/gen2_v5_s1` |
| Stage 2, attempt 6 (wider sensing) | same as attempt 5 with `--wide --out runs/gen2_v6` (and `--seed 1 --out runs/gen2_v6_s1`) |

Evaluation of a trained actor on held-out tracks, solo and with one opponent:
```bash
python eval_gen.py --actor runs/gen_B/actor_last.pt --maps all
python eval_gen2.py --actor runs/gen_B/actor_last.pt --maps all
```
`eval_gen.py` also drives the MAD76 training track; `eval_gen2.py` skips it. Use `--use-s5` only for actors that were trained with the lap-position input (the Stage 1 baseline). The extra held-out maps (`newmap` and the generated tracks) are loaded by setting `EXTRA_MAPS=1 EXTRA_X=1` before the evaluation command.

## Repository layout
- `train_gen.py`, `train_gen_B.py`, `train_gen2.py`: training (experiments A, B/C and Stage 2)
- `eval_gen.py`, `eval_gen2.py`: held-out evaluation (solo and with opponent)
- `shield.py`: rule-based safety filter (throttle only) on top of a trained actor
- `shield2.py`: safety filter version 2: the throttle rule plus evasive steering away from an opponent in the path
- `diag_g2.py`: collision analysis on the validation tracks, with or without the filter
- `agent_io.py`: loads actors with 19 or 29 inputs; widens a 19-input actor for attempt 6 (new input weights start at zero)
- `view_drive.py`: watch (and optionally save) one drive live
- `record_drives.py`, `render_drives.py`: record every drive of an evaluation set step by step, then render videos from the recordings
- `save_crash_drives.py`: save every collision of a diagnostic run as a video, without and with the filter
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

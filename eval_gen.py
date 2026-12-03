"""eval_gen.py - how far does an actor get on each map?  (one lap, several start positions, no noise)
  new policy:  python eval_gen.py --actor runs/gen_A/actor_best.pt --maps all
  old policy:  python eval_gen.py --actor runs/solo/actor_best.pt --use-s5 --maps all"""
import argparse, csv
import numpy as np
import torch
torch.set_num_threads(1)
import track as tk0
from sac import SAC
from env_gen import MAD76GenEnv
from genlib import load_tracks, pick

p = argparse.ArgumentParser()
p.add_argument("--actor", required=True)
p.add_argument("--maps", nargs="+", default=["all"])
p.add_argument("--starts", type=int, default=8, help="start positions per map, evenly spread over the lap")
p.add_argument("--use-s5", action="store_true", help="needed for actors that were trained WITH the lap-position input")
p.add_argument("--kappa-ref", type=float, default=None)
p.add_argument("--csv", default=None)
args = p.parse_args()

T = load_tracks()
names = list(T) if args.maps == ["all"] else args.maps
tracks = pick(T, names)
kref = args.kappa_ref or tk0.kappa_max
agent = SAC(); agent.load_actor(args.actor)
env = MAD76GenEnv(tracks, kref, use_s5=args.use_s5, random_start=False, max_steps=10 ** 9)
print(f"actor {args.actor} | s5 {'ON' if args.use_s5 else 'OFF'} | kappa_ref {kref:.1f} | {args.starts} starts per map\n")
print(f"{'map':<8}{'L [m]':>8}{'laps done':>11}{'left track':>12}{'rear axle out':>15}{'mean lap fraction':>19}{'mean lap time':>15}")
rows = []
for t in tracks:
    cap = int(t.L / 0.15 / 0.025) + 200                 # give up below 0.15 m/s average speed
    done = left = rear = 0; frac = []; times = []
    for k in range(args.starts):
        opts = {"track": t}
        if k > 0:
            opts["s0"] = float(t.L * k / args.starts)       # k = 0: fixed start (start grid / finish line)
        o, _ = env.reset(seed=k, options=opts)
        prog, s_prev, steps, rear_out = 0.0, env.s5, 0, False
        while True:
            o, r, te, tr, info = env.step(agent.act(o, deterministic=True)); steps += 1
            prog += (info["s5"] - s_prev + t.L / 2) % t.L - t.L / 2; s_prev = info["s5"]
            if not t.inside(env._car_points())[0]: rear_out = True
            if prog >= t.L: done += 1; times.append(steps * 0.025); break
            if te: left += 1; break
            if steps >= cap: break
        frac.append(min(max(prog, 0.0) / t.L, 1.0)); rear += rear_out
    mt = f"{np.mean(times):.1f} s" if times else "-"
    print(f"{t.name:<8}{t.L:8.2f}{done:>8}/{args.starts:<3}{left:>9}/{args.starts:<3}{rear:>12}/{args.starts:<3}{np.mean(frac)*100:>17.0f} %{mt:>15}")
    rows.append([t.name, round(t.L, 2), done, left, rear, round(float(np.mean(frac)), 3), mt, args.starts])
others = [r for r in rows if r[0] != "mad76"]
if others:
    print(f"\nmean lap fraction over the {len(others)} maps other than mad76: {np.mean([r[5] for r in others])*100:.0f} %")
if args.csv:
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["map", "L", "laps_done", "left_track", "rear_axle_out", "mean_lap_fraction", "mean_lap_time", "starts"]); w.writerows(rows)
    print("saved", args.csv)

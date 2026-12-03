"""Stage-1 (solo) training for generalisation: same SAC / replay / hyper-parameters as train.py,
but on env_gen (several tracks, lap position s5 removed, fixed curvature scale).
  Experiment A:  python train_gen.py --train-maps mad76 --out runs/gen_A
  Experiment B:  python train_gen.py --train-maps mad76 map4 map6 map2 map8 --val-maps map7 \
                     --kappa-ref 56 --random-start --max-episodes 6000 --out runs/gen_B"""
import argparse, csv, os, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import track as tk0
from sac import SAC
from nstep import NStepReplay
from env_gen import MAD76GenEnv
from genlib import load_tracks, pick

p = argparse.ArgumentParser()
p.add_argument("--train-maps", nargs="+", default=["mad76"])
p.add_argument("--val-maps", nargs="*", default=[], help="maps used to pick the best checkpoint (default: the training maps)")
p.add_argument("--kappa-ref", type=float, default=None, help="fixed curvature scale; default = MAD76 track's kappa_max (23.9)")
p.add_argument("--use-s5", action="store_true", help="keep the lap-position input (default: removed = constant 0)")
p.add_argument("--random-start", action="store_true", help="random start position on the track (default: fixed start)")
p.add_argument("--max-episodes", type=int, default=3000)
p.add_argument("--max-steps", type=int, default=200)
p.add_argument("--eval-every", type=int, default=128)
p.add_argument("--target-return", type=float, default=105.0, help="stage-1 level from the paper (only shown on the dashboard)")
p.add_argument("--n-step", type=int, default=6)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="runs/gen")
p.add_argument("--resume", action="store_true", help="continue from <out>/state.pt")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
MODE = "a" if args.resume else "w"
if args.resume:
    S = torch.load(os.path.join(args.out, "state.pt"), map_location="cpu", weights_only=False)
    for f_ in ("episodes.csv", "evals.csv"):
        p_ = os.path.join(args.out, f_)
        rows_ = list(csv.reader(open(p_)))
        keep_ = [rows_[0]] + [r_ for r_ in rows_[1:] if int(r_[0]) <= S["ep"]]
        with open(p_, "w", newline="") as fh_:
            csv.writer(fh_).writerows(keep_)
np.random.seed(args.seed)
ep_f = open(os.path.join(args.out, "episodes.csv"), MODE, newline=""); ep_w = csv.writer(ep_f)
if MODE == "w":
    ep_w.writerow(["episode", "return", "steps", "ended", "rear_outside", "avg_speed", "end_s5", "opp_mode", "opp_v"]); ep_f.flush()
ev_f = open(os.path.join(args.out, "evals.csv"), MODE, newline=""); ev_w = csv.writer(ev_f)
if MODE == "w":
    ev_w.writerow(["episode", "return", "collisions", "violations", "n_eval"]); ev_f.flush()

T = load_tracks()
train_tracks = pick(T, args.train_maps)
val_tracks = pick(T, args.val_maps) if args.val_maps else train_tracks
kref = args.kappa_ref or tk0.kappa_max
print(f"train maps {[t.name for t in train_tracks]} | val maps {[t.name for t in val_tracks]} | kappa_ref {kref:.1f} "
      f"| s5 {'ON' if args.use_s5 else 'OFF'} | random start {args.random_start}", flush=True)

env = MAD76GenEnv(train_tracks, kref, use_s5=args.use_s5, random_start=args.random_start, max_steps=args.max_steps)
env_eval = MAD76GenEnv(val_tracks, kref, use_s5=args.use_s5, random_start=False, max_steps=args.max_steps)
agent = SAC(gamma=0.992, tau=0.1, lr_critic=1e-3, lr_actor=1e-4, seed=args.seed)
buf = NStepReplay(100_000, 19, 2, args.n_step, 0.992, seed=args.seed)
BATCH, WARM = 64, 128
def save_state(ep_):
    try:
        S_ = dict(ep=ep_, steps=steps, best=best, elapsed=time.time() - t0, buf=buf, log_alpha=agent.log_alpha.data.clone(),
                  actor=agent.actor.state_dict(), q1=agent.q1.state_dict(), q2=agent.q2.state_dict(),
                  q1_t=agent.q1_t.state_dict(), q2_t=agent.q2_t.state_dict(), opt_a=agent.opt_a.state_dict(),
                  opt_c=agent.opt_c.state_dict(), opt_al=agent.opt_al.state_dict())
        tmp_ = os.path.join(args.out, "state.tmp"); torch.save(S_, tmp_); os.replace(tmp_, os.path.join(args.out, "state.pt"))
    except Exception as ex_:
        print("STATE SAVE FAILED:", repr(ex_), flush=True)
if args.resume:
    agent.actor.load_state_dict(S["actor"]); agent.q1.load_state_dict(S["q1"]); agent.q2.load_state_dict(S["q2"])
    agent.q1_t.load_state_dict(S["q1_t"]); agent.q2_t.load_state_dict(S["q2_t"])
    agent.opt_a.load_state_dict(S["opt_a"]); agent.opt_c.load_state_dict(S["opt_c"]); agent.opt_al.load_state_dict(S["opt_al"])
    agent.log_alpha.data.copy_(S["log_alpha"]); buf = S["buf"]


def evaluate():
    """mean return over the validation maps; 3 fixed start positions per map (start, 1/3, 2/3 of the lap)"""
    per = {}; nviol = 0; nep = 0
    for t in val_tracks:
        rets = []
        for s0 in (None, t.L / 3, 2 * t.L / 3):
            opts = {"track": t}
            if s0 is not None:
                opts["s0"] = float(s0)
            o, _ = env_eval.reset(seed=10_000, options=opts); R = 0.0; vflag = False
            while True:
                o, r, te, tr, inf = env_eval.step(agent.act(o, deterministic=True)); R += r
                vflag = vflag or bool(inf["rear_outside"])
                if te or tr: break
            rets.append(R); nviol += int(vflag); nep += 1
        per[t.name] = float(np.mean(rets))
    return float(np.mean(list(per.values()))), per, nviol, nep


log = []; evals = []; viols = []; best = -1e9; t0 = time.time(); steps = 0; START = 1
if args.resume:
    START = S["ep"] + 1; steps = S["steps"]; best = S["best"]; t0 = time.time() - S["elapsed"]
    for r_ in csv.DictReader(open(os.path.join(args.out, "episodes.csv"))):
        log.append((int(r_["episode"]), float(r_["return"]), int(r_["steps"]), "mix")); viols.append(bool(int(r_["rear_outside"])))
    for r_ in csv.DictReader(open(os.path.join(args.out, "evals.csv"))):
        evals.append((int(r_["episode"]), float(r_["return"])))
    print(f"RESUMED at episode {START} | best eval so far {best:.1f} | steps {steps}", flush=True)
for ep in range(START, args.max_episodes + 1):
    o, info0 = env.reset(seed=args.seed + ep); R = 0.0; n = 0; viol_ep = False; spd = 0.0
    while True:
        a = agent.act(o)
        o2, r, te, tr, inf = env.step(a)
        buf.add(o, a, r, o2, te, tr); o = o2; R += r; n += 1; steps += 1
        viol_ep = viol_ep or bool(inf["rear_outside"]); spd += inf["speed"]
        if buf.size >= WARM:
            st = agent.update(buf.sample(BATCH))
        if te or tr: break
    log.append((ep, R, n, info0["track"])); viols.append(viol_ep)
    ep_w.writerow([ep, round(R, 3), n, "crash" if te else "timeout", int(viol_ep), round(spd / max(n, 1), 4),
                   round(float(inf["s5"]), 3), info0["track"], ""]); ep_f.flush()
    if ep % 25 == 0:
        ma = np.mean([x[1] for x in log[-50:]])
        v50 = int(round(100 * np.mean(viols[-50:])))
        print(f"ep {ep:5d} | return {R:7.1f} | avg50 {ma:7.1f} | coll50 {0:3d}% | viol50 {v50:3d}% | alpha {st['alpha']:.3f} | steps {steps} | {time.time()-t0:.0f}s", flush=True)
    if ep % args.eval_every == 0:
        ev, per, nv, ne = evaluate(); evals.append((ep, ev))
        print(f"  >>> EVALUATION after {ep} episodes: return {ev:.1f}   (target {args.target_return})", flush=True)
        print(f"      collisions in 0/{ne} episodes, rear-axle violations in {nv}/{ne} episodes   per map: " +
              "  ".join(f"{k} {v:.1f}" for k, v in per.items()), flush=True)
        ev_w.writerow([ep, round(ev, 3), 0, nv, ne]); ev_f.flush()
        agent.save(os.path.join(args.out, f"actor_ep{ep}.pt"))
        if ev > best:
            best = ev; agent.save(os.path.join(args.out, "actor_best.pt"))
        save_state(ep)
agent.save(os.path.join(args.out, "actor_last.pt"))

with open(os.path.join(args.out, "train_log.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["episode", "return", "steps", "track"]); w.writerows(log)

R = np.array([x[1] for x in log]); k = 50
ma = np.convolve(R, np.ones(k) / k, mode="valid") if len(R) >= k else R
plt.figure(figsize=(10, 4))
plt.plot(np.arange(1, len(R) + 1), R, color="0.7", lw=0.6, label="episode return")
plt.plot(np.arange(k, len(R) + 1) if len(R) >= k else np.arange(1, len(R) + 1), ma, "k", label="average return (50)")
if evals: plt.plot(*zip(*evals), "r.", ms=10, label="evaluation return (val maps)")
plt.xlabel("episode"); plt.ylabel("return"); plt.legend(loc="lower right"); plt.grid(True)
plt.tight_layout(); plt.savefig(os.path.join(args.out, "learning_curve.png"), dpi=120)
print("saved", os.path.join(args.out, "learning_curve.png"), "| best evaluation return:", round(best, 1))

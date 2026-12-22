"""Stage 2 (one opponent) on several maps, started from a Stage-1 multi-map actor. Based on train2.py."""
import argparse, csv, json, os, shutil, time
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
import track as tk0
from sac2 import SAC2
from nstep import NStepReplay
from ckpt import save_buffer, load_buffer, save_progress, load_progress
from env_gen2 import MAD76GenEnvOpp, OBS_DIM, OBS_DIM_WIDE
from agent_io import load_actor_widened, load_actor_history
from genlib import load_tracks, pick

p = argparse.ArgumentParser()
p.add_argument("--init-actor", required=True)
p.add_argument("--train-maps", nargs="+", default=["mad76", "map4", "map6", "map2", "map8"])
p.add_argument("--max-episodes", type=int, default=4000)
p.add_argument("--max-steps", type=int, default=200)
p.add_argument("--eval-every", type=int, default=128)
p.add_argument("--eval-episodes", type=int, default=32)
p.add_argument("--warm-solo-episodes", type=int, default=100)
p.add_argument("--pretrain-updates", type=int, default=3000)
p.add_argument("--init-alpha", type=float, default=0.02)
p.add_argument("--n-step", type=int, default=6)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--resume", action="store_true")
p.add_argument("--out", required=True)
p.add_argument("--val-maps", nargs="+", default=["newmap", "x5"])
p.add_argument("--actor-lr", type=float, default=1e-5)
p.add_argument("--p-hard", type=float, default=0.3)
p.add_argument("--near-prob", type=float, default=0.0)
p.add_argument("--val-drives", type=int, default=16)
p.add_argument("--stand-frac", type=float, default=0.5, help="share of standing opponents among the hard ones (training only)")
p.add_argument("--close-pen", type=float, default=0.0, help="max. penalty per step for closing in on an opponent ahead in the own lane (training only)")
p.add_argument("--close-T", type=float, default=0.6, help="time to contact below which the closing penalty starts [s]")
p.add_argument("--n-opp", type=int, default=1, help="number of opponents in training, evaluation and validation (Stage 3 on several tracks: 3)")
p.add_argument("--shield-train", type=int, default=0, help="shielded training: safety filter active while learning (0 off, 1 throttle, 2 throttle-and-steering)")
p.add_argument("--shield-pen", type=float, default=0.5, help="shielded training: penalty for a corrected step, times the size of the correction (at most 1)")
p.add_argument("--shield-fade", type=float, default=0.0, help="shielded training: the filter is used in an episode with probability 1 - episode/(fade * max episodes), so it is off after this share of the training (0 = always on)")
p.add_argument("--shield-both", action="store_true", help="shielded training: also store the corrected (executed) action with the unpenalized reward")
p.add_argument("--history", type=int, default=1, help="recipe step 3: the actor sees the last N observations (1 = only the current one); the weights of the earlier ones start at zero")
p.add_argument("--coll-grade", type=float, default=0.0, help="recipe step 4: collision penalty 0.5 + coll_grade * (ego speed / 0.45 m/s, at most 1) instead of 1.0 (0 = unchanged)")
p.add_argument("--lane-change", type=float, nargs=2, default=[1.0, 3.0], help="recipe step 2 (training only): range of the time between two opponent lane changes [s]")
p.add_argument("--scen", type=float, default=0.0, help="recipe step 2 (training only): probability that the first opponent stands or crawls in the own lane 0.25-0.6 m ahead")
p.add_argument("--short-x2", action="store_true", help="recipe step 2 (training only): training tracks shorter than 4 m are drawn twice as often")
p.add_argument("--coll-replay", type=float, default=0.0, help="recipe step 2: share of every batch drawn from a memory of the last 40 steps before each collision (0 = off)")
p.add_argument("--fault-pen", type=float, default=0.0, help="final recipe: collision penalty 0.3, plus up to this (times ego speed / 0.45 m/s) when the ego car is at fault (0 = off)")
p.add_argument("--pass-bonus", type=float, default=0.0, help="final recipe: reward for every opponent passed (0 = off)")
p.add_argument("--opp-brake", type=float, default=0.0, help="final recipe (training only): sudden braking events per second of every moving opponent (0 = off)")
p.add_argument("--sh7", default="4 own 0.15", help="--shield-train 7: horizon, opponent lanes and passing speed of filter 7")
p.add_argument("--val-shield", action="store_true", help="evaluation and validation with the training filter as well (the checkpoint is chosen for use with the filter)")
p.add_argument("--wide", action="store_true", help="attempt 6: 10 extra inputs (0.15 m behind to 0.50 m ahead, lateral speed); new input weights start at zero")
args = p.parse_args()
OUT = args.out; os.makedirs(OUT, exist_ok=True)
STATE, BUF, PROG = (os.path.join(OUT, n) for n in ("state.pt", "buffer.npz", "progress.json"))
os.environ["EXTRA_MAPS"] = "1"; os.environ["EXTRA_X"] = "1"
ALL = load_tracks(); tracks = pick(ALL, args.train_maps); vtracks = pick(ALL, args.val_maps); kref = tk0.kappa_max
import env_gen2 as _eg2; _eg2.HISTORY = args.history
ttracks = tracks + ([t for t in tracks if t.L < 4.0] if args.short_x2 else [])      # training draws only
mk = lambda n, ph=0.3, near=0.0, sf=0.5, cp=0.0: MAD76GenEnvOpp(tracks, kref, use_s5=False, random_start=True, max_steps=args.max_steps, n_opp=n, p_hard=ph, v_range=(0.15, 0.40), near_prob=near, stand_frac=sf, close_pen=cp, close_T=args.close_T, wide=args.wide)
env = MAD76GenEnvOpp(ttracks, kref, use_s5=False, random_start=True, max_steps=args.max_steps, n_opp=args.n_opp, p_hard=args.p_hard, v_range=(0.15, 0.40), near_prob=args.near_prob, stand_frac=args.stand_frac, close_pen=args.close_pen, close_T=args.close_T, wide=args.wide,
                     coll_grade=args.coll_grade, lane_change=tuple(args.lane_change), scen=args.scen,
                     fault_pen=args.fault_pen, pass_bonus=args.pass_bonus, opp_brake=args.opp_brake)
eval_env = mk(args.n_opp)   # evaluation and validation: default opponent mix
val_env = MAD76GenEnvOpp(vtracks, kref, use_s5=False, random_start=True, max_steps=args.max_steps, n_opp=args.n_opp, p_hard=0.3, v_range=(0.15, 0.40), wide=args.wide)
OD = (OBS_DIM_WIDE if args.wide else OBS_DIM) * args.history
SHT = None
if args.shield_train:   # filter settings chosen in Stage 2 (headway 0.3 s, lateral 0.055 m; t_act 0.8 s, clear 0.09 m)
    from shield import Shield
    from shield2 import Shield2
    if args.shield_train == 7:
        from shield7 import Shield7
        h7, l7, v7 = args.sh7.replace("_", " ").split()
        SHT = Shield7(headway=0.15, lat=0.055, t_act=0.8, clear=0.09, v_pass=float(v7), horizon=int(h7), backup=12, lanes=l7)
    else:
        SHT = Shield(headway=0.3, lat=0.055) if args.shield_train == 1 else Shield2(headway=0.3, lat=0.055, t_act=0.8, clear=0.09)
    print(f"shielded training: filter {args.shield_train}" + (f" (horizon, lanes, v_pass: {args.sh7})" if args.shield_train == 7 else "") + f" active while learning, penalty {args.shield_pen} per corrected step (times the size of the correction); evaluation and validation " + ("with" if args.val_shield else "without") + " the filter" + (f"; used in an episode with probability 1 - episode/{args.shield_fade * args.max_episodes:.0f}" if args.shield_fade > 0 else "") + ("; the executed action is stored as well" if args.shield_both else ""), flush=True)
VSH = SHT is not None and args.val_shield
agent = SAC2(obs_dim=OD, gamma=0.992, tau=0.1, lr_critic=1e-3, lr_actor=args.actor_lr, seed=args.seed)
buf = NStepReplay(100_000, OD, 2, args.n_step, 0.992, seed=args.seed)
BATCH = 64
if args.fault_pen > 0 or args.pass_bonus > 0 or args.opp_brake > 0:
    print(f"final recipe: collision penalty 0.3 + up to {args.fault_pen} when at fault | pass bonus {args.pass_bonus} | opponent braking {args.opp_brake} per second", flush=True)
if args.history > 1 or args.coll_grade > 0 or args.scen > 0 or args.short_x2 or args.coll_replay > 0 or tuple(args.lane_change) != (1.0, 3.0):
    print(f"recipe: history {args.history} observations | collision penalty graded {args.coll_grade} | lane changes every {args.lane_change[0]}-{args.lane_change[1]} s | scenario prob {args.scen} | short tracks x2 {args.short_x2} | collision replay share {args.coll_replay}", flush=True)
print(f"train maps {[t.name for t in tracks]} | kappa_ref {kref:.1f} | s5 OFF | random start True | {args.n_opp} opponent(s)", flush=True)
print(f"training opponents: p_hard {args.p_hard}, standing share of hard {args.stand_frac}, near_prob {args.near_prob} | closing penalty {args.close_pen} (T {args.close_T} s) | validation drives {args.val_drives} | inputs {OD}", flush=True)
log, evals, best, steps, elapsed0, start_ep = [], [], -1e9, 0, 0.0, 1

def trim(path, maxep):
    rows = list(csv.reader(open(path)))
    keep = [rows[0]] + [r for r in rows[1:] if int(r[0]) <= maxep]
    with open(path, "w", newline="") as f: csv.writer(f).writerows(keep)

if args.resume and os.path.exists(PROG):
    agent.load_state(STATE); load_buffer(buf, BUF); pr = load_progress(PROG)
    log, evals, best, steps, elapsed0, start_ep = pr["log"], pr["evals"], pr["best"], pr["steps"], pr["elapsed"], pr["episode"] + 1
    for f_ in ("episodes.csv", "evals.csv"): trim(os.path.join(OUT, f_), pr["episode"])
    print(f"RESUMED at episode {start_ep} | best eval so far {best:.1f} | steps {steps}", flush=True)
else:
    if args.history > 1: load_actor_history(agent, args.init_actor, args.history, args.wide)
    else: load_actor_widened(agent, args.init_actor) if args.wide else agent.load_actor(args.init_actor)
    agent.set_alpha(args.init_alpha)
    print(f"starting from the actor {args.init_actor}", flush=True)
    solo = mk(0)
    for ep in range(args.warm_solo_episodes):
        o, _ = solo.reset(seed=900_000 + ep)
        while True:
            a = agent.act(o); o2, r, te, tr, _ = solo.step(a); buf.add(o, a, r, o2, te, tr); o = o2
            if te or tr: break
    print(f"replay buffer filled with {buf.size} solo transitions; pre-training the critics ({args.pretrain_updates} updates)", flush=True)
    for i in range(args.pretrain_updates):
        l = agent.update_critics(buf.sample(BATCH))
        if (i + 1) % 500 == 0: print(f"   critic pre-training {i+1}/{args.pretrain_updates}: loss {l:.3f}", flush=True)

def open_csv(name, header):
    path = os.path.join(OUT, name); new = (not os.path.exists(path)) or os.path.getsize(path) == 0
    f = open(path, "a", newline=""); w = csv.writer(f)
    if new: w.writerow(header); f.flush()
    return f, w
EPH = ["episode", "return", "steps", "ended", "rear_outside", "avg_speed", "end_s5", "opp_mode", "opp_v", "elapsed_s", "map"] + (["opp_types"] if args.n_opp > 1 else [])
epf, epw = open_csv("episodes.csv", EPH)
evf, evw = open_csv("evals.csv", ["episode", "return", "collisions", "violations", "n_eval"])
REC_PATH = os.path.join(OUT, "records.json")
try: REC = json.load(open(REC_PATH))
except Exception: REC = {}
def save_rec():
    with open(REC_PATH + ".tmp", "w") as f: json.dump(REC, f)
    os.replace(REC_PATH + ".tmp", REC_PATH)

def evaluate(n):
    rets, col, vio = [], 0, 0
    for i in range(n):
        o, _ = eval_env.reset(seed=10_000 + i, options={"track": tracks[i % len(tracks)]}); R, c, v = 0.0, False, False
        while True:
            ac = agent.act(o, deterministic=True)
            if VSH: ac = SHT.filter(eval_env, ac)
            o, r, te, tr, inf = eval_env.step(ac); R += r; c |= inf["collision"]; v |= inf["rear_outside"]
            if te or tr: break
        rets.append(R); col += c; vio += v
    return float(np.mean(rets)), col, vio

def evaluate_val(n=None):
    n = n or args.val_drives
    rets = []
    for i in range(n):
        o, _ = val_env.reset(seed=30_000 + i, options={"track": vtracks[i % len(vtracks)]}); R = 0.0
        while True:
            ac = agent.act(o, deterministic=True)
            if VSH: ac = SHT.filter(val_env, ac)
            o, r, te, tr, inf = val_env.step(ac); R += r
            if te or tr: break
        rets.append(R)
    return float(np.mean(rets))
BV_PATH = os.path.join(OUT, "bestval.json")
try: BV = json.load(open(BV_PATH))["best"]
except Exception: BV = -1e9
def checkpoint(ep):
    agent.save_state(STATE); save_buffer(buf, BUF)
    save_progress(PROG, episode=ep, log=log, evals=evals, best=best, steps=steps, elapsed=elapsed0 + time.time() - t0)

def record_eval(ep, ev, c, v):
    t, ch = time.time(), False
    b = REC.get("best_return")
    if b is None or ev > b["ret"]: REC["best_return"] = dict(ep=ep, ret=round(ev, 2), coll=c, viol=v, t=t); ch = True
    f = c + v; cb = REC.get("best_clean")
    if cb is None or f < cb["failures"] or (f == cb["failures"] and ev > cb["ret"]):
        name = f"actor_clean_ep{ep}.pt"; agent.save(os.path.join(OUT, name)); shutil.copy2(os.path.join(OUT, name), os.path.join(OUT, "actor_best_clean.pt"))
        REC["best_clean"] = dict(ep=ep, ret=round(ev, 2), coll=c, viol=v, failures=f, file=name, t=t); ch = True
    if ch: save_rec()

t0 = time.time(); st = {"alpha": float("nan")}; shlog = []; shrng = np.random.default_rng(args.seed + 777)
cbuf = NStepReplay(20_000, OD, 2, args.n_step, 0.992, seed=args.seed + 555) if args.coll_replay > 0 else None
def sample_batch():
    if cbuf is None or cbuf.size < BATCH:
        return buf.sample(BATCH)
    nc = int(round(BATCH * args.coll_replay)); b1, b2 = buf.sample(BATCH - nc), cbuf.sample(nc)
    return {k: np.concatenate([b1[k], b2[k]]) for k in b1}
for ep in range(start_ep, args.max_episodes + 1):
    o, info0 = env.reset(seed=args.seed * 1_000_000 + ep); R, n, col, vio, spd, nsh = 0.0, 0, False, False, 0.0, 0
    eptr = []
    sh_on = SHT is not None and (args.shield_fade <= 0 or shrng.random() < 1.0 - ep / (args.shield_fade * args.max_episodes))
    op = env.opps[0]; om, ov = str(op.mode), float(op.v_ref)
    otypes = ";".join("stand" if q.mode == "stand" else ("crawl" if q.v_ref < 0.13 else "normal") for q in env.opps)
    while True:
        a = agent.act(o); ae, d = a, 0.0
        if SHT is not None and sh_on:
            ae = SHT.filter(env, a); d = float(np.abs(np.asarray(ae) - np.asarray(a)).sum())
        o2, r, te, tr, info = env.step(ae); alt = None
        if d > 1e-6:                                                   # the actor's own action is stored, with the penalty
            if args.shield_both: alt = (np.asarray(ae, np.float32), r)  # and the executed one with the plain reward
            r -= args.shield_pen * min(1.0, d); nsh += 1
        buf.add(o, a, r, o2, te, tr, alt=alt)
        if cbuf is not None:
            eptr.append((o, a, r, o2, te, tr))
            if info["collision"]:                     # the last 40 steps before the collision go into the collision memory
                for q in eptr[-40:]: cbuf.add(*q)
        o = o2; R += r; n += 1; steps += 1; col |= info["collision"]; vio |= info["rear_outside"]; spd += info["speed"]
        st = agent.update(sample_batch())
        if te or tr: break
    log.append([ep, float(R), n, int(col), int(vio)])
    ended = "collision" if (te and info["collision"]) else ("crash" if te else "timeout")
    epw.writerow([ep, round(R, 2), n, ended, int(vio), round(spd / max(n, 1), 3), round(float(info["s5"]), 3), om, round(ov, 3), round(elapsed0 + time.time() - t0), info0["track"]] + ([otypes] if args.n_opp > 1 else [])); epf.flush()
    if SHT is not None:
        shlog.append(nsh / max(n, 1))
        with open(os.path.join(OUT, "shield.csv"), "a") as fs: fs.write(f"{ep},{nsh},{n},{int(sh_on)}\n")
        if ep % 25 == 0: print(f"      shield: corrected {np.mean(shlog[-50:]):.1%} of the steps (last 50 episodes)", flush=True)
    b = REC.get("best_episode")
    if b is None or R > b["ret"]: REC["best_episode"] = dict(ep=ep, ret=round(R, 2), t=time.time()); save_rec()
    if ep % 25 == 0:
        w = log[-50:]
        print(f"ep {ep:5d} | return {R:7.1f} | avg50 {np.mean([x[1] for x in w]):7.1f} | coll50 {np.mean([x[3] for x in w]):4.0%} | "
              f"viol50 {np.mean([x[4] for x in w]):4.0%} | alpha {st['alpha']:.3f} | steps {steps} | {elapsed0 + time.time() - t0:.0f}s", flush=True)
    if ep % args.eval_every == 0:
        ev, c, v = evaluate(args.eval_episodes); evals.append([ep, ev])
        print(f"  >>> EVALUATION after {ep} episodes: return {ev:.1f}   (target 95.0)", flush=True)
        print(f"      evaluation details: collisions in {c}/{args.eval_episodes} episodes, rear-axle violations in {v}/{args.eval_episodes}", flush=True)
        evw.writerow([ep, round(ev, 2), c, v, args.eval_episodes]); evf.flush(); record_eval(ep, ev, c, v)
        vr = evaluate_val(); print(f"      validation ({args.val_maps}) return {vr:.1f}", flush=True)
        with open(os.path.join(OUT, "val_evals.csv"), "a") as fv: fv.write(f"{ep},{vr:.3f}\n")
        if vr > BV:
            BV = vr; agent.save(os.path.join(OUT, "actor_bestval.pt")); json.dump({"best": BV, "ep": ep}, open(BV_PATH, "w"))
        agent.save(os.path.join(OUT, f"actor_ep{ep}.pt"))
        if ev > best: best = ev; agent.save(os.path.join(OUT, "actor_best.pt"))
        checkpoint(ep)
agent.save(os.path.join(OUT, "actor_last.pt")); checkpoint(args.max_episodes)
print("saved", OUT, "| best evaluation return:", round(best, 1))

"""Speed of the ego car and of the opponent, and rear-axle violations, in the 48 test drives (H1-H6, eight starts each, one opponent),
optionally with safety filter 3 or 4 or without the opponent.

Drives exactly the drives of eval_gen2.py (same tracks, starts and opponent seeds 20000+i, deterministic actor, no filter),
so the laps and collisions it prints must equal the held-out test results. For every drive it stores the mean ego speed
over the driven steps, the opponent type and reference speed, and the outcome.

usage (from the project folder, with the virtual environment active):
    EXTRA_MAPS=1 EXTRA_X=1 python tools/test_speeds.py            # all Stage 2 actors found under runs/
    EXTRA_MAPS=1 EXTRA_X=1 python tools/test_speeds.py --only gen2_v6x
"""
import argparse, csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import track as tk0, dynamics as dy
from agent_io import load_agent
from env_gen2 import MAD76GenEnvOpp
from genlib import load_tracks

RUNS = [("Attempt 1", "gen2_s0"), ("Attempt 2", "gen2_v0"), ("Attempt 3, seed 0", "gen2_v3"), ("Attempt 3, seed 1", "gen2_v3_s1"),
        ("Attempt 3, seed 2", "gen2_v3_s2"), ("Attempt 4", "gen2_v4"), ("Attempt 5, seed 0", "gen2_v5"), ("Attempt 5, seed 1", "gen2_v5_s1"),
        ("Attempt 6, seed 0", "gen2_v6"), ("Attempt 6, seed 1", "gen2_v6_s1"), ("Attempt 6 ext., seed 0", "gen2_v6x"), ("Attempt 6 ext., seed 1", "gen2_v6x_s1")]
TEST = ["map3", "map5", "map7", "x6", "z1", "z8"]
ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*", default=None, help="run folders to include (default: all)")
ap.add_argument("--starts", type=int, default=8)
ap.add_argument("--out", default="results/test_speeds")
ap.add_argument("--filter", type=int, default=0, help="0 none, 3 track boundary, 4 combined (Stage 2 settings of filter 2)")
ap.add_argument("--horizon", type=int, default=12, help="filters 3 and 4: prediction horizon [steps]")
ap.add_argument("--no-opp", action="store_true", help="opponent-free control")
a = ap.parse_args()
def make_filter():
    if a.filter == 0: return None
    from shield3 import BoundaryFilter, CombinedFilter
    return BoundaryFilter(horizon=a.horizon) if a.filter == 3 else \
        CombinedFilter(headway=0.3, lat=0.055, t_act=0.8, clear=0.09, horizon=a.horizon)
os.makedirs(a.out, exist_ok=True)
T = load_tracks()
kind = lambda op: "none" if op is None else ("stationary" if op.mode == "stand" else ("slow-moving" if op.v_ref < 0.13 else "normal"))

summary = []
for label, run in RUNS:
    if a.only and run not in a.only: continue
    for ck in ("bestval", "last"):
        path = f"runs/{run}/actor_{ck}.pt"
        if not os.path.exists(path): continue
        ag, WIDE = load_agent(path); rows = []
        for n in TEST:
            tk = T[n]; env = MAD76GenEnvOpp([tk], tk0.kappa_max, random_start=False, max_steps=int(tk.L * 160) + 200, n_opp=0 if a.no_opp else 1, wide=WIDE)
            for i in range(a.starts):
                o, _ = env.reset(seed=20_000 + i, options={"track": tk, "s0": float(tk.L * i / a.starts)})
                op = env.opps[0] if env.opps else None; typ, vref = kind(op), (float(op.v_ref) if op else float("nan"))
                prog, prev, c, te_, done, sp, rear = 0.0, env.s5, False, False, False, [], 0
                SH = make_filter() if i == 0 else SH
                while True:
                    act = ag.act(o, deterministic=True)
                    if SH is not None: act = SH.filter(env, act)
                    o, r, te, tr, inf = env.step(act); sp.append(inf["speed"]); rear += int(inf["rear_outside"])
                    prog += (inf["s5"] - prev + tk.L / 2) % tk.L - tk.L / 2; prev = inf["s5"]
                    if inf["collision"]: c = True
                    if prog >= tk.L: done = True; break
                    if te or tr: te_ = te; break
                out = "lap" if done else ("collision" if c else ("left track" if te_ else "timeout"))
                rows.append([n, i, typ, round(vref, 3), out, len(sp), round(float(np.mean(sp)), 4), round(env.n * dy.Ts, 2) if done else "", rear])
        fn = f"{a.out}/{run}_{ck}.csv"
        with open(fn, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["map", "start", "opp_type", "opp_v_ref", "outcome", "steps", "ego_mean_speed", "lap_time", "rear_axle_steps"]); w.writerows(rows)
        R = np.array(rows, dtype=object); spd = R[:, 6].astype(float); st = R[:, 5].astype(float); ty = R[:, 2]
        wmean = lambda m: float((spd[m] * st[m]).sum() / st[m].sum()) if m.any() else float("nan")   # step-weighted mean speed
        s = {"run": label, "folder": run, "checkpoint": ck, "laps": int((R[:, 4] == "lap").sum()), "collisions": int((R[:, 4] == "collision").sum()),
             "ego_all": wmean(np.ones(len(R), bool)), "ego_normal": wmean(ty == "normal"), "ego_slow": wmean(ty == "slow-moving"),
             "ego_stationary": wmean(ty == "stationary"), "ego_laps": wmean(R[:, 4] == "lap"),
             "n_normal": int((ty == "normal").sum()), "n_slow": int((ty == "slow-moving").sum()), "n_stationary": int((ty == "stationary").sum()),
             "opp_normal": float(R[ty == "normal", 3].astype(float).mean()) if (ty == "normal").any() else float("nan"),
             "opp_slow": float(R[ty == "slow-moving", 3].astype(float).mean()) if (ty == "slow-moving").any() else float("nan"),
             "left_track": int((R[:, 4] == "left track").sum()), "drives_rear_axle_outside": int((R[:, 8].astype(int) > 0).sum()),
             "laps_rear_axle_outside": int(((R[:, 8].astype(int) > 0) & (R[:, 4] == "lap")).sum()),
             "rear_axle_share_of_steps": float(R[:, 8].astype(int).sum() / st.sum())}
        summary.append(s)
        print(f"{label:24s} {ck:8s} laps {s['laps']:2d}/48 coll {s['collisions']:2d} left {s['left_track']:2d} | rear axle out in {s['drives_rear_axle_outside']:2d} drives ({s['laps_rear_axle_outside']:2d} laps), {100 * s['rear_axle_share_of_steps']:.2f} % of steps | ego {s['ego_all']:.3f} m/s (normal {s['ego_normal']:.3f}, "
              f"slow {s['ego_slow']:.3f}, stationary {s['ego_stationary']:.3f}, laps only {s['ego_laps']:.3f}) | opp normal {s['opp_normal']:.3f}, slow {s['opp_slow']:.3f}", flush=True)
with open(f"{a.out}/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
print("saved", a.out)

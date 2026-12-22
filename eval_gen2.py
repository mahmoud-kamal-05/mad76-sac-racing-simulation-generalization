import argparse, csv
import numpy as np
import track as tk0, dynamics as dy
from sac import SAC
from agent_io import load_agent
from env_gen2 import MAD76GenEnvOpp
from genlib import load_tracks
ap = argparse.ArgumentParser()
ap.add_argument("--actor", required=True); ap.add_argument("--maps", nargs="+", default=["all"])
ap.add_argument("--starts", type=int, default=8); ap.add_argument("--csv", default=None)
ap.add_argument("--no-opp", action="store_true", help="solo control (no opponent)")
ap.add_argument("--headway", type=float, default=0.0, help="safety filter time gap in s (0 = filter off)")
ap.add_argument("--lat", type=float, default=0.035, help="safety filter lateral width in m")
ap.add_argument("--version", type=int, default=1, help="safety filter version: 1 throttle only, 2 throttle + evasive steering")
ap.add_argument("--t-act", type=float, default=0.8, help="version 2: time to contact that starts the evasive steering [s]")
ap.add_argument("--clear", type=float, default=0.07, help="version 2: lateral distance to keep from the opponent [m]")
ap.add_argument("--n-opp", type=int, default=1, help="number of opponents (Stage 3: 3)")
ap.add_argument("--horizon", type=int, default=12, help="versions 3 and 4: prediction horizon of the track-boundary check [steps]")
ap.add_argument("--edge", type=float, default=0.0, help="versions 3 and 4: extra margin to the road edge [m]")
ap.add_argument("--v-pass", type=float, default=0.15, help="version 5: speed limit while driving around a stationary car [m/s]")
ap.add_argument("--backup", type=int, default=12, help="version 6: steps of the backup manoeuvre in the prediction")
ap.add_argument("--lanes", default="own", choices=["own", "all"], help="version 6: opponent prediction on its own lateral offset, or also on every lane")
ap.add_argument("--sense-wide", action="store_true", help="version 6: the filter watches opponents 0.50 m ahead and 0.15 m behind (step 1b)")
a = ap.parse_args()
T = load_tracks(); names = [n for n in T if n != "mad76"] if a.maps == ["all"] else a.maps
ag, WIDE = load_agent(a.actor)
SH = None
if a.headway > 0 or a.version == 3:
    from shield import Shield
    from shield2 import Shield2
    from shield3 import BoundaryFilter, CombinedFilter
    SH = {1: lambda: Shield(headway=a.headway, lat=a.lat), 2: lambda: Shield2(headway=a.headway, lat=a.lat, t_act=a.t_act, clear=a.clear),
          3: lambda: BoundaryFilter(horizon=a.horizon, edge=a.edge),
          4: lambda: CombinedFilter(headway=a.headway, lat=a.lat, t_act=a.t_act, clear=a.clear, horizon=a.horizon, edge=a.edge),
          5: lambda: __import__("shield5").Shield5(headway=a.headway, lat=a.lat, t_act=a.t_act, clear=a.clear, v_pass=a.v_pass),
          6: lambda: __import__("shield6").Shield6(headway=a.headway, lat=a.lat, t_act=a.t_act, clear=a.clear, v_pass=a.v_pass, horizon=a.horizon, backup=a.backup, lanes=a.lanes, sense_wide=a.sense_wide),
          7: lambda: __import__("shield7").Shield7(headway=a.headway, lat=a.lat, t_act=a.t_act, clear=a.clear, v_pass=a.v_pass, horizon=a.horizon, backup=a.backup, lanes=a.lanes)}[a.version]()
print("safety filter:", "off" if SH is None else f"on (version {a.version}), headway {a.headway} s, lateral {a.lat} m" + (f", t_act {a.t_act} s, clear {a.clear} m" if a.version in (2, 4, 5, 6) else "") + (f", v_pass {a.v_pass} m/s" if a.version in (5, 6, 7) else "") + (f", horizon {a.horizon} + backup {a.backup} steps, opponent lanes {a.lanes}" + (", wide view" if a.sense_wide else "") if a.version in (6, 7) else "") + (f", horizon {a.horizon} steps, edge {a.edge} m" if a.version in (3, 4) else ""))
print(f"actor {a.actor} | s5 OFF | kappa_ref {tk0.kappa_max:.1f} | {a.starts} starts per map | opponents {0 if a.no_opp else a.n_opp}\n")
print(f"{'map':8s} {'L [m]':>6s} {'laps done':>10s} {'collisions':>11s} {'left track':>11s} {'rear out':>9s} {'lap frac':>9s} {'lap time':>9s}")
rows, fr_all = [], []
for n in names:
    tk = T[n]; env = MAD76GenEnvOpp([tk], tk0.kappa_max, random_start=False, max_steps=int(tk.L * 160) + 200, n_opp=0 if a.no_opp else a.n_opp, wide=WIDE)
    laps = cols = outs = rear = 0; fr = []; lt = []
    for i in range(a.starts):
        o, _ = env.reset(seed=20_000 + i, options={"track": tk, "s0": float(tk.L * i / a.starts)})
        prog, prev, R_v, c, te_ = 0.0, env.s5, False, False, False; done = False
        while True:
            act = ag.act(o, deterministic=True)
            if SH is not None: act = SH.filter(env, act)
            o, r, te, tr, inf = env.step(act)
            prog += (inf["s5"] - prev + tk.L / 2) % tk.L - tk.L / 2; prev = inf["s5"]; R_v |= inf["rear_outside"]
            if inf["collision"]: c = True
            if prog >= tk.L: done = True; break
            if te or tr: te_ = te; break
        laps += done; cols += (c and not done); outs += (te_ and not c and not done); rear += R_v
        fr.append(min(prog / tk.L, 1.0))
        if done: lt.append(env.n * dy.Ts)
    fr_all.append(np.mean(fr))
    print(f"{n:8s} {tk.L:6.2f} {laps:>7d}/{a.starts:<2d} {cols:>8d}/{a.starts:<2d} {outs:>8d}/{a.starts:<2d} {rear:>6d}/{a.starts:<2d} {100*np.mean(fr):7.0f} % {np.mean(lt) if lt else float('nan'):7.1f} s")
    rows.append([n, round(tk.L, 2), laps, cols, outs, rear, a.starts, round(float(np.mean(fr)), 3)])
print(f"\nmean lap fraction over these {len(names)} maps: {100*np.mean(fr_all):.0f} %")
if a.csv:
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["map", "L", "laps", "collisions", "left_track", "rear_out", "n", "mean_lap_frac"]); w.writerows(rows)
    print("saved", a.csv)

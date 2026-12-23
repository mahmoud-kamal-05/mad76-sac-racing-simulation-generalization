"""record_drives.py - drive a whole evaluation set again and save every drive step by step (CSV),
so that every drive can be rendered as a video later with render_drives.py.
The drives are deterministic, so they are identical to those of diag_g2.py / eval_gen2.py."""
import argparse, csv, os
import numpy as np
import track as tk0, dynamics as dy
from sac import SAC
from env_gen2 import MAD76GenEnvOpp
from genlib import load_tracks
from shield import Shield

SETS = {"val": (["newmap", "x5"], 32, 40000),                                   # collision diagnostic
        "test": (["map3", "map5", "map7", "x6", "z1", "z8"], 8, 20000),          # held-out test (eval_gen2.py)
        "fresh": (["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"], 8, 20000),  # final test on fresh tracks (needs FRESH=1)
        "train": (["map2", "map4", "map6", "map8"], 8, 20000)}                   # training maps (eval_gen2.py)
ap = argparse.ArgumentParser()
ap.add_argument("--actor", default="runs/gen2_v4/actor_bestval.pt")
ap.add_argument("--set", choices=list(SETS), default="val")
ap.add_argument("--headway", type=float, nargs="+", default=[0.0], help="0 = no filter")
ap.add_argument("--lat", type=float, default=0.035)
ap.add_argument("--no-opp", action="store_true", help="solo control")
ap.add_argument("--n-opp", type=int, default=1, help="number of opponents (Stage 3: 3)")
ap.add_argument("--version", type=int, default=1, help="filter: 1 throttle, 2 throttle + steering, 3 track boundary, 4 combined")
ap.add_argument("--t-act", type=float, default=0.8); ap.add_argument("--clear", type=float, default=0.09)
ap.add_argument("--horizon", type=int, default=12)
ap.add_argument("--v-pass", type=float, default=0.15, help="version 5: speed limit while driving around a stationary car [m/s]")
ap.add_argument("--backup", type=int, default=12, help="version 6: steps of the backup manoeuvre in the prediction")
ap.add_argument("--lanes", default="own", choices=["own", "all"], help="version 6: opponent prediction on its own lateral offset, or also on every lane")
ap.add_argument("--sense-wide", action="store_true", help="version 6: the filter watches opponents 0.50 m ahead and 0.15 m behind (step 1b)")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "media", "drives"))
a = ap.parse_args()
maps, n_drives, seed0 = SETS[a.set]
from agent_io import load_agent
T = load_tracks(); ag, WIDE = load_agent(a.actor)
actor_tag = os.path.basename(os.path.dirname(a.actor)) + "_" + os.path.splitext(os.path.basename(a.actor))[0]
HEAD = ["t_s", "ego_x", "ego_y", "ego_yaw", "ego_v", "throttle_actor", "throttle_applied", "steering", "filter_braking",
        "opp_x", "opp_y", "opp_yaw", "opp_v", "gap_ds", "lateral", "opp_lane_change", "lap_frac"] + \
       ([f"opp{j}_{c}" for j in range(2, a.n_opp + 1) for c in ("x", "y", "yaw")] if a.n_opp > 1 and not a.no_opp else [])
for hw in a.headway:
    if a.version == 1:
        sh = Shield(headway=hw, lat=a.lat) if hw > 0 else None
        ftag = "solo" if a.no_opp else ("nofilter" if not sh else f"filter_hw{hw:.1f}_lat{a.lat:.3f}")
    else:
        from shield2 import Shield2
        from shield3 import BoundaryFilter, CombinedFilter
        sh = {2: lambda: Shield2(headway=hw, lat=a.lat, t_act=a.t_act, clear=a.clear), 3: lambda: BoundaryFilter(horizon=a.horizon),
              4: lambda: CombinedFilter(headway=hw, lat=a.lat, t_act=a.t_act, clear=a.clear, horizon=a.horizon),
              5: lambda: __import__("shield5").Shield5(headway=hw, lat=a.lat, t_act=a.t_act, clear=a.clear, v_pass=a.v_pass),
          6: lambda: __import__("shield6").Shield6(headway=hw, lat=a.lat, t_act=a.t_act, clear=a.clear, v_pass=a.v_pass, horizon=a.horizon, backup=a.backup, lanes=a.lanes, sense_wide=a.sense_wide),
          7: lambda: __import__("shield7").Shield7(headway=hw, lat=a.lat, t_act=a.t_act, clear=a.clear, v_pass=a.v_pass, horizon=a.horizon, backup=a.backup, lanes=a.lanes)}[a.version]()
        ftag = ("solo_" if a.no_opp else "") + f"filter{a.version}" + (f"_h{a.horizon}" if a.version in (3, 4) else "") + (f"_v{a.v_pass:.2f}" if a.version == 5 else "") + (f"_h{a.horizon}_{a.lanes}_v{a.v_pass:.2f}" + ("_wide" if a.sense_wide else "") if a.version in (6, 7) else "")
    if a.n_opp > 1 and not a.no_opp: ftag = f"{a.n_opp}opp_" + ftag
    d = os.path.join(a.out, actor_tag, a.set, ftag); os.makedirs(d, exist_ok=True)
    index, tot = [], {}
    for n in maps:
        tk = T[n]
        env = MAD76GenEnvOpp([tk], tk0.kappa_max, random_start=False, max_steps=int(tk.L * 160) + 200, n_opp=0 if a.no_opp else a.n_opp, wide=WIDE)
        for i in range(n_drives):
            o, _ = env.reset(seed=seed0 + i, options={"track": tk, "s0": float(tk.L * i / n_drives)})
            op = env.opps[0] if env.opps else None
            mode = "none" if op is None else ("stand" if op.mode == "stand" else ("crawl" if op.v_ref < 0.15 else "normal"))
            prog, prev, rows, result, nb = 0.0, env.s5, [], "timeout", 0
            while True:
                raw = np.asarray(ag.act(o, deterministic=True), np.float32).reshape(2)
                act = sh.filter(env, raw) if sh else raw
                br = int(sh is not None and (act[0] < raw[0] - 1e-6 or (a.version >= 2 and abs(act[1] - raw[1]) > 1e-6))); nb += br
                o, r, te, tr, inf = env.step(act)
                prog += (inf["s5"] - prev + tk.L / 2) % tk.L - tk.L / 2; prev = inf["s5"]
                if op is not None:
                    so, s3o, _ = tk.frenet(op.x[1:3], op.x[3]); ds = (so - env.s5 + tk.L / 2) % tk.L - tk.L / 2
                    oppv = [round(float(op.x[1]), 4), round(float(op.x[2]), 4), round(float(op.x[3]), 4), round(float(op.x[0]), 3),
                            round(float(ds), 3), round(float(s3o - env.s3), 3), int(op.w < 1.0)]
                else:
                    oppv = ["", "", "", "", "", "", 0]
                rows.append([round(env.n * dy.Ts, 3), round(float(env.x[1]), 4), round(float(env.x[2]), 4), round(float(env.x[3]), 4),
                             round(float(env.x[0]), 3), round(float(raw[0]), 3), round(float(act[0]), 3), round(float(act[1]), 3), br]
                            + oppv + [round(prog / tk.L, 4)]
                            + [v for q in env.opps[1:] for v in (round(float(q.x[1]), 4), round(float(q.x[2]), 4), round(float(q.x[3]), 4))])
                if inf["collision"]: result = "collision"; break
                if prog >= tk.L: result = "lap"; break
                if te: result = "left_road"; break
                if tr: break
            with open(os.path.join(d, f"{n}_drive{i:02d}.csv"), "w", newline="") as f:
                w = csv.writer(f); w.writerow(HEAD); w.writerows(rows)
            index.append([n, i, n_drives, seed0 + i, mode, round(float(op.v_ref), 3) if op is not None else "", result,
                          round(env.n * dy.Ts, 2), round(min(prog / tk.L, 1.0), 3), nb])
            tot[result] = tot.get(result, 0) + 1
    with open(os.path.join(d, "index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["map", "drive", "drives_per_map", "seed", "opponent", "opp_v_ref", "result", "time_s", "lap_frac", "filter_steps"])
        w.writerows(index)
    print(f"{actor_tag} | {a.set} | {ftag}: {len(index)} drives | " + ", ".join(f"{k} {v}" for k, v in sorted(tot.items())) + f" | saved in {d}", flush=True)

"""diag_g2.py - collision analysis on the validation maps, with or without the safety filter."""
import argparse, csv, collections
import numpy as np
import track as tk0, dynamics as dy
from sac import SAC
from agent_io import load_agent
from env_gen2 import MAD76GenEnvOpp, R_SENSE
from genlib import load_tracks
from shield import Shield
from shield2 import Shield2
from shield3 import BoundaryFilter, CombinedFilter
from opponents import collide

ap = argparse.ArgumentParser()
ap.add_argument("--actor", required=True)
ap.add_argument("--maps", nargs="+", default=["newmap", "x5"])
ap.add_argument("--drives", type=int, default=32)
ap.add_argument("--headway", type=float, nargs="+", default=[0.0], help="0 = no safety filter")
ap.add_argument("--csv", default=None)
ap.add_argument("--lat", type=float, default=0.035)
ap.add_argument("--version", type=int, default=1, help="1: throttle only, 2: throttle + evasive steering")
ap.add_argument("--t-act", type=float, default=0.8, help="version 2: time to contact that starts the evasive steering [s]")
ap.add_argument("--clear", type=float, default=0.07, help="version 2: lateral distance to keep from the opponent [m]")
ap.add_argument("--n-opp", type=int, default=1, help="number of opponents (Stage 3: 3)")
ap.add_argument("--horizon", type=int, default=12, help="versions 3 and 4: prediction horizon [steps]")
ap.add_argument("--edge", type=float, default=0.0, help="versions 3 and 4: extra margin to the road edge [m]")
ap.add_argument("--v-pass", type=float, default=0.15, help="version 5: speed limit while driving around a stationary car [m/s]")
ap.add_argument("--backup", type=int, default=12, help="version 6: steps of the backup manoeuvre in the prediction")
ap.add_argument("--lanes", default="own", choices=["own", "all"], help="version 6: opponent prediction on its own lateral offset, or also on every lane")
ap.add_argument("--sense-wide", action="store_true", help="version 6: the filter watches opponents 0.50 m ahead and 0.15 m behind (step 1b)")
a = ap.parse_args()
T = load_tracks(); ag, WIDE = load_agent(a.actor)
print(f"actor {a.actor} | maps {a.maps} | {a.drives} drives per map | sensing range {R_SENSE} m")
rows = []
for hw in a.headway:
    mkf = {1: lambda: Shield(headway=hw, lat=a.lat), 2: lambda: Shield2(headway=hw, lat=a.lat, t_act=a.t_act, clear=a.clear),
           3: lambda: BoundaryFilter(horizon=a.horizon, edge=a.edge),
           4: lambda: CombinedFilter(headway=hw, lat=a.lat, t_act=a.t_act, clear=a.clear, horizon=a.horizon, edge=a.edge),
           5: lambda: __import__("shield5").Shield5(headway=hw, lat=a.lat, t_act=a.t_act, clear=a.clear, v_pass=a.v_pass),
          6: lambda: __import__("shield6").Shield6(headway=hw, lat=a.lat, t_act=a.t_act, clear=a.clear, v_pass=a.v_pass, horizon=a.horizon, backup=a.backup, lanes=a.lanes, sense_wide=a.sense_wide),
          7: lambda: __import__("shield7").Shield7(headway=hw, lat=a.lat, t_act=a.t_act, clear=a.clear, v_pass=a.v_pass, horizon=a.horizon, backup=a.backup, lanes=a.lanes)}
    sh = mkf[a.version]() if (hw > 0 or a.version == 3) else None
    S = collections.Counter(); per = collections.defaultdict(collections.Counter); lt = []
    for n in a.maps:
        tk = T[n]; env = MAD76GenEnvOpp([tk], tk0.kappa_max, random_start=False, max_steps=int(tk.L * 160) + 200, n_opp=a.n_opp, wide=WIDE)
        for i in range(a.drives):
            o, _ = env.reset(seed=40000 + i, options={"track": tk, "s0": float(tk.L * i / a.drives)})
            kind = lambda q: "stand" if q.mode == "stand" else ("crawl" if q.v_ref < 0.15 else "normal")
            op = env.opps[0]; mode = kind(op)
            prog, prev, seen, a1h, res = 0.0, env.s5, None, [], "timeout"
            while True:
                act = ag.act(o, deterministic=True)
                if sh: act = sh.filter(env, act)
                a1h.append(float(act[0]))
                o, r, te, tr, inf = env.step(act)
                prog += (inf["s5"] - prev + tk.L / 2) % tk.L - tk.L / 2; prev = inf["s5"]
                so, s3o, _ = tk.frenet(op.x[1:3], op.x[3]); ds = (so - env.s5 + tk.L / 2) % tk.L - tk.L / 2
                if seen is None and 0.0 < ds < R_SENSE: seen = env.n
                if inf["collision"]:
                    hit = [q for q in env.opps if collide(env.x, q.x)]
                    if hit: op = hit[0]; mode = kind(op); so, s3o, _ = tk.frenet(op.x[1:3], op.x[3]); ds = (so - env.s5 + tk.L / 2) % tk.L - tk.L / 2
                    res = "collision"; k = int(round(1.0 / dy.Ts))
                    rows.append(dict(headway=hw, map=n, start=i, mode=mode, opp_v_ref=round(float(op.v_ref), 3),
                                     gap_ds=round(float(ds), 3), lat=round(float(s3o - env.s3), 3),
                                     ego_v=round(float(env.x[0]), 3), opp_v=round(float(op.x[0]), 3),
                                     opp_lane_change=int(op.w < 1.0),
                                     t_seen_to_hit=round((env.n - seen) * dy.Ts, 2) if seen is not None else -1,
                                     min_throttle_1s=round(min(a1h[-k:]), 2), lap_frac=round(prog / tk.L, 2)))
                    break
                if prog >= tk.L: res = "lap"; lt.append(env.n * dy.Ts); break
                if te: res = "left road"; break
                if tr: break
            S[res] += 1; per[mode][res] += 1; per[mode]["drives"] += 1
    N = sum(S.values())
    tag = "no filter" if not sh else f"filter v{a.version}, headway {hw:.1f} s, lateral {a.lat:.3f} m" + (f", t_act {a.t_act} s, clear {a.clear} m" if a.version == 2 else "")
    print(f"\n=== {tag}: laps {S['lap']}/{N} ({100*S['lap']/N:.1f}%) | collisions {S['collision']} | left road {S['left road']} | "
          f"timeout {S['timeout']} | mean lap time {np.mean(lt) if lt else float('nan'):.1f} s" + (f" | filter braked in {sh.n_on} steps" if sh else "") + (f", steered in {sh.n_steer} steps" if sh is not None and hasattr(sh, "n_steer") else ""))
    for m in ("normal", "crawl", "stand"):
        c = per[m]
        print(f"   {m:6s} drives {c['drives']:2d} | laps {c['lap']:2d} | collisions {c['collision']:2d} | timeout {c['timeout']:2d} | left road {c['left road']:2d}")
if rows:
    print("\ncollision details (gap_ds = distance along the track at contact, lat = lateral offset opp - ego, "
          "t_seen_to_hit = seconds from entering the 0.30 m range to contact, min_throttle_1s = lowest throttle action in the last second)")
    keys = list(rows[0])
    print(" ".join(f"{k:>10s}" for k in keys))
    for r in rows: print(" ".join(f"{str(r[k]):>10s}" for k in keys))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
        print("saved", a.csv)

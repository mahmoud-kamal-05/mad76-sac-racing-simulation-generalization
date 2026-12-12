"""build figdata/<name>/ (evals, val_evals, bestval, rolling.json) and summary/progress entries from a run's csv files"""
import csv, json, sys, os, shutil
import numpy as np
name, src, pre = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""
D = "figdata/"; out = D + name; os.makedirs(out, exist_ok=True)
for f in ("evals.csv", "val_evals.csv", "bestval.json"): shutil.copy(os.path.join(src, pre + f), os.path.join(out, f))
E = list(csv.DictReader(open(os.path.join(src, pre + "episodes.csv"))))
end = np.array([e["ended"] for e in E]); rear = np.array([int(e["rear_outside"]) for e in E]).astype(float)
spd = np.array([float(e["avg_speed"]) for e in E]); ret = np.array([float(e["return"]) for e in E]); ep = np.array([int(e["episode"]) for e in E])
mp = np.array([e["map"] for e in E]); ov = np.array([float(e["opp_v"]) for e in E])
typ = np.where(np.array([e["opp_mode"] for e in E]) == "stand", "stand", np.where(ov < 0.13, "crawl", "normal"))
crash = (end == "crash").astype(float); coll = (end == "collision").astype(float)
roll = lambda x, w: np.convolve(x, np.ones(w) / w, "valid")
R = {"ep": ep[199:].tolist(), "crash": roll(crash, 200).tolist(), "coll": roll(coll, 200).tolist(), "rear": roll(rear, 200).tolist(),
     "speed": roll(spd, 200).tolist(), "ret": roll(ret, 200).tolist(), "ep100": ep[99:].tolist(),
     "coll100": roll(coll, 100).tolist(), "crash100": roll(crash, 100).tolist(), "rear100": roll(rear, 100).tolist()}
json.dump(R, open(out + "/rolling.json", "w"))
L = slice(-1000, None); M = ("mad76", "map2", "map4", "map6", "map8"); TY = ("normal", "crawl", "stand")
by = lambda x, keys, lab: {k: float(x[L][lab[L] == k].mean()) for k in keys}
S = json.load(open(D + "summary.json"))
S[name] = {"episodes": len(E), "steps": int(sum(int(e["steps"]) for e in E)), "crash_last1000": float(crash[L].mean()), "coll_last1000": float(coll[L].mean()),
           "rear_last1000": float(rear[L].mean()), "speed_last1000": float(spd[L].mean()), "coll_by_map": by(coll, M, mp), "coll_by_type": by(coll, TY, typ),
           "share_type_all": {t: float((typ == t).mean()) for t in TY}, "n_by_type": {t: int((typ[L] == t).sum()) for t in TY},
           "crash_by_map": by(crash, M, mp), "rear_by_map": by(rear, M, mp), "ret_by_map": by(ret, M, mp)}
json.dump(S, open(D + "summary.json", "w"), indent=1)
V = list(csv.DictReader(open(out + "/evals.csv"))); r = [float(x["return"]) for x in V]
P = json.load(open(D + "progress.json"))
P[name] = {"first_eval": r[0], "best": max(r), "best_ep": int(V[int(np.argmax(r))]["episode"]), "last": r[-1], "last_ep": int(V[-1]["episode"]),
           "last10": float(np.mean(r[-10:])), "ret_first200": float(ret[:200].mean()), "ret_last200": float(ret[-200:].mean()),
           "crash_first200": float(crash[:200].mean()), "crash_last200": float(crash[-200:].mean()), "coll_first200": float(coll[:200].mean()), "coll_last200": float(coll[-200:].mean())}
json.dump(P, open(D + "progress.json", "w"), indent=1)
print(name, S[name]["episodes"], S[name]["steps"], "coll", round(S[name]["coll_last1000"], 3), "crash", round(S[name]["crash_last1000"], 3), P[name])

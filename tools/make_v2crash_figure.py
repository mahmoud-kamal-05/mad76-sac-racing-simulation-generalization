"""Before/after figure: crash drives of attempt 5 seed 0 without filter and with the throttle-and-steering filter (validation tracks)."""
import csv, glob, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
REPO, MEDIA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.chdir(REPO); sys.path.insert(0, REPO); os.environ["EXTRA_MAPS"] = "1"; os.environ["EXTRA_X"] = "1"
import track as tk0
from genlib import load_tracks
from env_gen2 import MAD76GenEnvOpp
from opponents import corners
T = load_tracks()
CASES = [("newmap", 21, "A: stationary car in the path"), ("newmap", 6, "B: narrow overtaking"),
         ("x5", 28, "C: opponent changes lane"), ("x5", 16, "C: remaining collision")]
def load(m, i, sub):
    f = glob.glob(os.path.join(MEDIA, sub, f"*_{m}_drive{i:02d}of32_*_log.csv"))[0]
    R = list(csv.DictReader(open(f))); g = lambda k: np.array([float(r[k]) for r in R])
    return dict(t=g("t_s"), ex=g("ego_x"), ey=g("ego_y"), ox=g("opp_x"), oy=g("opp_y"), frac=g("lap_frac"), gap=g("gap_ds"), lat=g("lateral"), v=g("ego_v"))
def heading(x, y, k, fallback):
    for d in range(1, 6):
        a, b = max(k - d, 0), min(k + d, len(x) - 1)
        if np.hypot(x[b] - x[a], y[b] - y[a]) > 1e-3: return np.arctan2(y[b] - y[a], x[b] - x[a])
    return fallback
def ends(D):
    if D["frac"][-1] >= 1.0: return "lap completed"
    if D["v"][-1] < 0.01: return "stopped (step limit)"
    return "collision"
fig, axs = plt.subplots(2, 4, figsize=(13, 6.6))
for c, (m, i, title) in enumerate(CASES):
    tk = T[m]; env = MAD76GenEnvOpp([tk], tk0.kappa_max, random_start=False, max_steps=10, n_opp=1)
    env.reset(seed=40000 + i, options={"track": tk, "s0": float(tk.L * i / 32)}); oyaw0 = float(env.opps[0].x[3])
    N = load(m, i, "nofilter"); V = load(m, i, "filter_v2"); tc = N["t"][-1]
    t0 = tc - 1.0; t1 = tc + 0.5
    boxes = []
    for D in (N, V):
        k = (D["t"] >= t0) & (D["t"] <= t1)
        boxes.append(np.r_[D["ex"][k], D["ox"][k]]); boxes.append(np.r_[D["ey"][k], D["oy"][k]])
    xs = np.r_[boxes[0], boxes[2]]; ys = np.r_[boxes[1], boxes[3]]
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2; h = max(np.ptp(xs), np.ptp(ys)) / 2 + 0.05
    for r, (D, lab) in enumerate(((N, "no filter"), (V, "throttle-and-steering filter"))):
        ax = axs[r, c]
        ax.fill(tk.poly[:, 0], tk.poly[:, 1], color="#d9d9d9", zorder=0)
        s = np.linspace(0, tk.L, 1500, endpoint=False); cl = np.array([tk.pose_at(float(v), 0.0)[:2] for v in s])
        ax.plot(*cl.T, ls="--", color="#999999", lw=0.6, zorder=1)
        k = (D["t"] >= t0) & (D["t"] <= t1); idx = np.where(k)[0]
        ax.plot(D["ex"][k], D["ey"][k], color="#1f77b4", lw=1.6, label="ego car", zorder=3)
        ax.plot(D["ox"][k], D["oy"][k], color="#d62728", lw=1.6, label="opponent", zorder=3)
        for j in idx[::10]:
            ax.plot(D["ex"][j], D["ey"][j], "o", color="#1f77b4", ms=2.5, zorder=4); ax.plot(D["ox"][j], D["oy"][j], "o", color="#d62728", ms=2.5, zorder=4)
        j = idx[-1]
        ye = heading(D["ex"], D["ey"], j, 0.0); yo = heading(D["ox"], D["oy"], j, oyaw0)
        for (x, y, yaw, col) in ((D["ex"][j], D["ey"][j], ye, "#1f77b4"), (D["ox"][j], D["oy"][j], yo, "#d62728")):
            ax.add_patch(Polygon(corners(np.array([0, x, y, yaw])), closed=True, fc=col, ec="k", lw=0.6, alpha=0.85, zorder=5))
        ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy - h, cy + h); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        res = ends(D)
        ax.set_title((f"{title}\n" if r == 0 else "") + f"{lab}: {res}", fontsize=9)
        if r == 0 and c == 0: ax.legend(fontsize=7, loc="lower left")
        ax.text(0.02, 0.98, f"{ {'newmap':'V1','x5':'V2'}[m] }, drive {i}", transform=ax.transAxes, fontsize=7, va="top")
fig.tight_layout(); fig.savefig(OUT, bbox_inches="tight"); print("saved", OUT)

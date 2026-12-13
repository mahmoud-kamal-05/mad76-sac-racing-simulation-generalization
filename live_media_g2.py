import argparse, glob, os, re, shutil, time, traceback
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Polygon
import torch
torch.set_num_threads(1)
import track as tk0, dynamics as dy
from sac import SAC
from agent_io import load_agent
from env_gen2 import MAD76GenEnvOpp
from opponents import corners
from genlib import load_tracks

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", default="runs/gen2_s0")
ap.add_argument("--maps", nargs="+", default=["mad76", "map4", "map3", "map7"])
ap.add_argument("--video-map", default="map7")
ap.add_argument("--starts", type=int, default=4)
ap.add_argument("--speed", type=float, default=4.0)
ap.add_argument("--once", action="store_true")
ap.add_argument("--n-opp", type=int, default=1, help="number of opponents (Stage 3: 3)")
a = ap.parse_args()
media = os.path.join(a.run_dir, "live_media"); hist = os.path.join(a.run_dir, "history")
os.makedirs(media, exist_ok=True); os.makedirs(hist, exist_ok=True)
T = load_tracks()
if a.video_map not in a.maps: a.maps.append(a.video_map)

def rollout(ag, tk, i, wide=False):
    env = MAD76GenEnvOpp([tk], tk0.kappa_max, random_start=False, max_steps=int(tk.L * 160) + 200, n_opp=a.n_opp, wide=wide)
    o, _ = env.reset(seed=20_000 + i, options={"track": tk, "s0": float(tk.L * i / a.starts)})
    E, P = [env.x.copy()], [np.array([q.x.copy() for q in env.opps])]; prog, prev, ended = 0.0, env.s5, "timeout"
    while True:
        o, r, te, tr, inf = env.step(ag.act(o, deterministic=True))
        prog += (inf["s5"] - prev + tk.L / 2) % tk.L - tk.L / 2; prev = inf["s5"]
        E.append(env.x.copy()); P.append(np.array([q.x.copy() for q in env.opps]))
        if inf["collision"]: ended = "collision"; break
        if prog >= tk.L: ended = "LAP DONE"; break
        if te: ended = "left track"; break
        if tr: break
    return dict(E=np.array(E), P=np.array(P), frac=min(prog / tk.L, 1.0), ended=ended)

def base(ax, tk):
    ax.fill(tk.poly[:, 0], tk.poly[:, 1], color="#2b2b2b")
    s = np.linspace(0, tk.L, 300, endpoint=False)
    c = np.array([tk.pose_at(float(v), 0.0)[:2] for v in s]); ax.plot(*c.T, "c--", lw=0.5)
    f = tk.pose_at(0.0, 0.0); ax.plot(f[0], f[1], "w|", ms=12, mew=2)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])

def put(tmp, name):
    os.replace(tmp, os.path.join(media, name))

def process(path, tag):
    ag, wide = load_agent(path); R = {}
    for n in a.maps:
        for i in range(a.starts): R[(n, i)] = rollout(ag, T[n], i, wide)
    stamp = time.strftime("%H:%M:%S")
    cols = 2; rows = int(np.ceil(len(a.maps) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(6 * cols, 4.2 * rows), squeeze=False); sc = None
    for k, n in enumerate(a.maps):
        ax = axs[k // cols, k % cols]; base(ax, T[n])
        for i in range(a.starts):
            r = R[(n, i)]; sc = ax.scatter(r["E"][:, 1], r["E"][:, 2], c=r["E"][:, 0], s=4, cmap="viridis", vmin=0, vmax=0.55, zorder=4)
        for j in range(R[(n, 0)]["P"].shape[1]): ax.plot(R[(n, 0)]["P"][:, j, 1], R[(n, 0)]["P"][:, j, 2], "--", color="red", lw=1.2, zorder=3)
        out = [R[(n, i)]["ended"] for i in range(a.starts)]
        ax.set_title(f"{n}: laps {out.count('LAP DONE')}/{a.starts}, collisions {out.count('collision')}", fontsize=9)
    for k in range(len(a.maps), rows * cols): axs[k // cols, k % cols].axis("off")
    fig.colorbar(sc, ax=axs, label="speed [m/s]", shrink=0.7)
    fig.suptitle(f"{tag}: trajectories coloured by speed (dashed red = opponents, start 0) - {stamp}")
    tmp = os.path.join(media, "tmp_trajectories.png"); fig.savefig(tmp, dpi=100); plt.close(fig); put(tmp, "trajectories.png")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    fr = [100 * np.mean([R[(n, i)]["frac"] for i in range(a.starts)]) for n in a.maps]
    ax[0].bar(a.maps, fr, edgecolor="k"); ax[0].set(ylim=(0, 105), ylabel="% of lap reached", title=f"{tag}: lap fraction per map (with opponent)")
    ax[1].hist(np.concatenate([r["E"][:, 0] for r in R.values()]), bins=25, edgecolor="k"); ax[1].set(title="ego speed", xlabel="speed [m/s]", ylabel="count")
    tmp = os.path.join(media, "tmp_stats.png"); fig.savefig(tmp, dpi=100); plt.close(fig); put(tmp, "stats.png")
    tk = T[a.video_map]; r = R[(a.video_map, 0)]
    fig, ax = plt.subplots(figsize=(7, 6)); base(ax, tk)
    trail = ax.scatter([], [], c=[], s=6, cmap="viridis", vmin=0, vmax=0.55, zorder=4)
    ego = Polygon(np.zeros((4, 2)), closed=True, fc="white", ec="k", lw=1, zorder=5)
    opps = [Polygon(np.zeros((4, 2)), closed=True, fc="red", ec="k", lw=1, zorder=5) for _ in range(r["P"].shape[1])]
    ax.add_patch(ego); [ax.add_patch(q) for q in opps]; ttl = ax.set_title(""); stride = 4
    def upd(f):
        k = min(f * stride, len(r["E"]) - 1)
        trail.set_offsets(r["E"][:k + 1, 1:3]); trail.set_array(r["E"][:k + 1, 0])
        ego.set_xy(corners(r["E"][k])); [q.set_xy(corners(r["P"][k][j])) for j, q in enumerate(opps)]
        ttl.set_text(f"{tag} | {a.video_map} | t={k * dy.Ts:.1f}s" + (f" -> {r['ended']}" if k == len(r["E"]) - 1 else ""))
        return []
    anim = FuncAnimation(fig, upd, frames=len(r["E"]) // stride + 1, blit=False)
    tmp = os.path.join(media, "tmp_latest.mp4")
    anim.save(tmp, writer=FFMpegWriter(fps=max(1, int(round(a.speed / dy.Ts / stride))), codec="libx264", extra_args=["-pix_fmt", "yuv420p"]))
    plt.close(fig); put(tmp, "latest.mp4")
    for f, nm in (("trajectories.png", "traj.png"), ("stats.png", "stats.png"), ("latest.mp4", "drive.mp4")):
        shutil.copy(os.path.join(media, f), os.path.join(hist, f"{tag}_{nm}"))
    print(stamp, tag, "updated;", {n: [R[(n, i)]["ended"] for i in range(a.starts)] for n in a.maps}, flush=True)

try: os.nice(10)
except Exception: pass
done = set()
while True:
    cps = sorted(glob.glob(os.path.join(a.run_dir, "actor_ep*.pt")), key=lambda p: int(re.search(r"actor_ep(\d+)", p).group(1)))
    if cps:
        p = cps[-1]; tag = os.path.basename(p)[6:-3]
        if tag not in done and time.time() - os.path.getmtime(p) > 5:
            try: process(p, tag); done.add(tag)
            except Exception: print("failed on", tag); traceback.print_exc()
    elif a.once: print("no checkpoint yet (the first appears at episode 128)")
    if a.once: break
    time.sleep(30)

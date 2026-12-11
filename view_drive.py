"""view_drive.py - watch one drive of the collision diagnostic, with or without the safety filter,
and optionally save it (video, last picture and a CSV log of every step) to media/drives."""
import argparse, csv, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--actor", default="runs/gen2_v4/actor_bestval.pt")
ap.add_argument("--map", default="newmap")
ap.add_argument("--start", type=int, default=0, help="drive number i (start s0 = i*L/drives, seed 40000+i)")
ap.add_argument("--drives", type=int, default=32)
ap.add_argument("--headway", type=float, default=0.0, help="0 = filter off")
ap.add_argument("--lat", type=float, default=0.035)
ap.add_argument("--version", type=int, default=1, help="safety filter version: 1 throttle only, 2 throttle + evasive steering")
ap.add_argument("--t-act", type=float, default=0.8)
ap.add_argument("--clear", type=float, default=0.07)
ap.add_argument("--speed", type=float, default=1.0, help="playback speed on screen, 2 = twice as fast")
ap.add_argument("--zoom", type=float, default=0.8, help="width of the close-up window in metres")
ap.add_argument("--save", action="store_true", help="save video, picture and CSV log")
ap.add_argument("--no-show", action="store_true", help="do not open a window (for saving many drives)")
ap.add_argument("--every", type=int, default=2, help="video frame every N steps (2 = 20 frames per second, real time)")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "media", "drives"))
a = ap.parse_args()

import matplotlib
if a.no_show: matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Polygon, Circle
import track as tk0, dynamics as dy
from sac import SAC
from env_gen2 import MAD76GenEnvOpp, R_SENSE
from genlib import load_tracks
from shield import Shield
from shield2 import Shield2

T = load_tracks(); tk = T[a.map]; from agent_io import load_agent; ag, WIDE = load_agent(a.actor)
sh = (Shield2(headway=a.headway, lat=a.lat, t_act=a.t_act, clear=a.clear) if a.version == 2 else Shield(headway=a.headway, lat=a.lat)) if a.headway > 0 else None
env = MAD76GenEnvOpp([tk], tk0.kappa_max, random_start=False, max_steps=int(tk.L * 160) + 200, n_opp=1, wide=WIDE)
o, _ = env.reset(seed=40000 + a.start, options={"track": tk, "s0": float(tk.L * a.start / a.drives)})
op = env.opps[0]; mode = "standing" if op.mode == "stand" else ("crawling" if op.v_ref < 0.15 else "normal")
actor_tag = os.path.basename(os.path.dirname(a.actor)) + "_" + os.path.splitext(os.path.basename(a.actor))[0]
filt_tag = "nofilter" if not sh else (f"filter_hw{a.headway:.1f}_lat{a.lat:.3f}" + (f"_v2_ta{a.t_act}_c{a.clear}" if a.version == 2 else ""))
base = f"{actor_tag}_{a.map}_drive{a.start:02d}of{a.drives}_{filt_tag}"

def car(x, y, yaw):                       # 49 x 22 mm outline, rear axle at (x, y)
    c, s = np.cos(yaw), np.sin(yaw)
    pts = [(-0.008, -0.011), (0.041, -0.011), (0.041, 0.011), (-0.008, 0.011)]
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in pts]

ss = np.linspace(0.0, tk.L, 2000)
lanes = {off: np.array([tk.pose_at(si, off)[:2] for si in ss]) for off in (-0.045, 0.0, 0.045)}
if not a.no_show: plt.ion()
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 6.5))
for ax in (ax0, ax1):
    for off, P in lanes.items():
        ax.plot(P[:, 0], P[:, 1], "-" if off == 0 else "--", color="0.6", lw=0.8)
    ax.set_aspect("equal")
ax0.set_title(f"{a.map}, drive {a.start} of {a.drives}, opponent: {mode} (v_ref {op.v_ref:.2f} m/s)")
ego0, = ax0.plot([], [], "o", color="tab:blue", ms=6); opp0, = ax0.plot([], [], "o", color="tab:orange", ms=6)
trail, = ax1.plot([], [], "-", color="tab:blue", lw=1, alpha=0.5)
egoP = Polygon(car(0, 0, 0), color="tab:blue"); oppP = Polygon(car(0, 0, 0), color="tab:orange")
sense = Circle((0, 0), R_SENSE, fill=False, ls=":", color="tab:blue")
for p in (egoP, oppP, sense): ax1.add_patch(p)
info = ax1.text(0.02, 0.98, "", transform=ax1.transAxes, va="top", family="monospace", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.8))
fig.suptitle(f"{a.actor} | " + ("filter OFF" if not sh else f"filter v{a.version} ON (headway {a.headway} s, lateral {a.lat} m" + (f", t_act {a.t_act} s, clear {a.clear} m" if a.version == 2 else "") + ")"))

writer, log = None, []
if a.save:
    os.makedirs(a.out, exist_ok=True)
    fps = max(1, int(round(1.0 / (dy.Ts * a.every))))
    if animation.FFMpegWriter.isAvailable():
        writer, ext = animation.FFMpegWriter(fps=fps, bitrate=1800), "mp4"
    else:
        writer, ext = animation.PillowWriter(fps=fps), "gif"
    video = os.path.join(a.out, base + "." + ext)
    writer.setup(fig, video, dpi=80)

prog, prev, hist, result = 0.0, env.s5, [], "step limit reached"
while plt.fignum_exists(fig.number):
    raw = np.asarray(ag.act(o, deterministic=True), np.float32).reshape(2)
    act = sh.filter(env, raw) if sh else raw
    braking = sh is not None and act[0] < raw[0] - 1e-6
    steer_fix = sh is not None and abs(act[1] - raw[1]) > 1e-6
    o, r, te, tr, inf = env.step(act)
    prog += (inf["s5"] - prev + tk.L / 2) % tk.L - tk.L / 2; prev = inf["s5"]
    ex, ey, eyaw = env.x[1], env.x[2], env.x[3]; ox, oy, oyaw = op.x[1], op.x[2], op.x[3]
    so, s3o, _ = tk.frenet(op.x[1:3], op.x[3]); ds = (so - env.s5 + tk.L / 2) % tk.L - tk.L / 2
    hist.append((ex, ey))
    log.append([round(env.n * dy.Ts, 3), round(float(ex), 4), round(float(ey), 4), round(float(env.x[0]), 3),
                round(float(raw[0]), 3), round(float(act[0]), 3), round(float(act[1]), 3), int(braking),
                round(float(ox), 4), round(float(oy), 4), round(float(op.x[0]), 3), round(float(ds), 3),
                round(float(s3o - env.s3), 3), int(op.w < 1.0), round(prog / tk.L, 4)])
    if inf["collision"]: result = "COLLISION"
    elif prog >= tk.L: result = "LAP COMPLETED"
    elif te: result = "LEFT THE ROAD"
    done = inf["collision"] or prog >= tk.L or te or tr
    if done or not a.no_show or env.n % a.every == 0:
        egoP.set_xy(car(ex, ey, eyaw)); egoP.set_color("tab:purple" if steer_fix else ("tab:red" if braking else "tab:blue"))
        oppP.set_xy(car(ox, oy, oyaw)); sense.center = (ex, ey)
        ego0.set_data([ex], [ey]); opp0.set_data([ox], [oy])
        H = np.array(hist[-400:]); trail.set_data(H[:, 0], H[:, 1])
        ax1.set_xlim(ex - a.zoom / 2, ex + a.zoom / 2); ax1.set_ylim(ey - a.zoom / 2, ey + a.zoom / 2)
        info.set_text(f"t {env.n * dy.Ts:5.2f} s   lap {100 * prog / tk.L:5.1f} %\n"
                      f"ego speed {env.x[0]:.2f} m/s   throttle {act[0]:+.2f}" + ("  FILTER BRAKING" if braking else "") + ("  FILTER STEERING" if steer_fix else "") + "\n"
                      f"opp speed {op.x[0]:.2f} m/s   gap {ds:+.3f} m   lateral {s3o - env.s3:+.3f} m"
                      + ("\nopponent changing lane" if op.w < 1.0 else "") + (f"\n\n>>> {result}" if done else ""))
    if writer and (done or env.n % a.every == 0): writer.grab_frame()
    if not a.no_show: fig.canvas.draw_idle(); plt.pause(max(dy.Ts / a.speed, 0.001))
    if done: break

msg = f"{a.map} drive {a.start}: {result} after {env.n * dy.Ts:.1f} s ({100 * prog / tk.L:.0f} % of the lap)"
print(msg)
if writer:
    for _ in range(int(1.0 / (dy.Ts * a.every))): writer.grab_frame()   # hold the last picture for 1 s
    writer.finish()
    fig.savefig(os.path.join(a.out, base + "_end.png"), dpi=120)
    with open(os.path.join(a.out, base + "_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "ego_x", "ego_y", "ego_v", "throttle_actor", "throttle_applied", "steering", "filter_braking",
                    "opp_x", "opp_y", "opp_v", "gap_ds", "lateral", "opp_lane_change", "lap_frac"])
        w.writerows(log)
    with open(os.path.join(a.out, "index.csv"), "a") as f:
        f.write(f"{base},{a.actor},{a.map},{a.start},{a.drives},{a.headway},{a.lat},{mode},{result},{env.n * dy.Ts:.2f},{prog / tk.L:.3f}\n")
    print("saved", video, "+ _end.png + _log.csv")
if not a.no_show: plt.ioff(); plt.show()

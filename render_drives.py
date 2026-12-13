"""render_drives.py - turn the drives saved by record_drives.py into videos (and a picture of the last moment).
No simulation: it only reads the CSV files. Drives that already have a video are skipped."""
import argparse, csv, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Polygon, Circle
from genlib import load_tracks

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+", help="folders that contain index.csv (wildcards allowed)")
ap.add_argument("--only", nargs="+", default=["all"], help="all, or any of: collision lap left_road timeout")
ap.add_argument("--every", type=int, default=2, help="one frame every N steps (2 = real time at 20 fps)")
ap.add_argument("--zoom", type=float, default=0.8)
ap.add_argument("--pick", nargs="+", default=None, help="only these drives, e.g. map3:7 z8:0")
ap.add_argument("--force", action="store_true", help="render again even if the video exists")
a = ap.parse_args()
T = load_tracks(); Ts = 0.025; lanes_cache = {}
FFM = animation.FFMpegWriter.isAvailable()

def car(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in [(-0.008, -0.011), (0.041, -0.011), (0.041, 0.011), (-0.008, 0.011)]]

def lanes(n):
    if n not in lanes_cache:
        tk = T[n]; ss = np.linspace(0.0, tk.L, 2000)
        lanes_cache[n] = {off: np.array([tk.pose_at(si, off)[:2] for si in ss]) for off in (-0.045, 0.0, 0.045)}
    return lanes_cache[n]

dirs = sorted({x for p in a.dirs for x in glob.glob(p)})
for d in dirs:
    idx = list(csv.DictReader(open(os.path.join(d, "index.csv"))))
    todo = [r for r in idx if "all" in a.only or r["result"] in a.only]
    if a.pick: todo = [r for r in todo if f"{r['map']}:{int(r['drive'])}" in a.pick]
    print(f"{d}: {len(todo)} of {len(idx)} drives to render", flush=True)
    for k, r in enumerate(todo):
        base = os.path.join(d, f"{r['map']}_drive{int(r['drive']):02d}")
        video = base + (".mp4" if FFM else ".gif")
        if os.path.exists(video) and not a.force: continue
        rows = list(csv.DictReader(open(base + ".csv")))
        has_opp = rows[0]["opp_x"] != ""
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 6.5))
        tk = T[r["map"]]
        for ax in (ax0, ax1):
            ax.fill(tk.poly[:, 0], tk.poly[:, 1], color="0.93", zorder=0)                       # road surface
            for pp in (tk.right_pp, tk.left_pp):                                                 # road edges
                E = pp(np.linspace(0, pp.x[-1], 3000)); ax.plot(E[:, 0], E[:, 1], "-", color="0.25", lw=1.3)
            for off, P in lanes(r["map"]).items():
                ax.plot(P[:, 0], P[:, 1], "-" if off == 0 else "--", color="0.6", lw=0.8)
            ax.set_aspect("equal")
        rel = os.path.relpath(d, os.path.join(os.path.dirname(os.path.abspath(__file__)), "media", "drives"))
        fig.suptitle(rel.replace(os.sep, " | "))
        ax0.set_title(f"{r['map']}, drive {r['drive']} of {r['drives_per_map']}, opponent: {r['opponent']}"
                      + (f" (v_ref {r['opp_v_ref']} m/s)" if r['opp_v_ref'] else "") + f" -> {r['result']}")
        ego0, = ax0.plot([], [], "o", color="tab:blue", ms=6); opp0, = ax0.plot([], [], "o", color="tab:orange", ms=6)
        trail, = ax1.plot([], [], "-", color="tab:blue", lw=1, alpha=0.5)
        egoP = Polygon(car(0, 0, 0), color="tab:blue"); oppP = Polygon(car(0, 0, 0), color="tab:orange", visible=has_opp)
        extra = sorted({k[:-2] for k in rows[0] if k.startswith("opp") and k.endswith("_x") and k != "opp_x"})   # Stage 3: opp2, opp3
        exP = [Polygon(car(0, 0, 0), color="tab:orange") for _ in extra]; ex0 = [ax0.plot([], [], "o", color="tab:orange", ms=6)[0] for _ in extra]
        for p in exP: ax1.add_patch(p)
        sense = Circle((0, 0), 0.30, fill=False, ls=":", color="tab:blue")
        for p in (egoP, oppP, sense): ax1.add_patch(p)
        info = ax1.text(0.02, 0.98, "", transform=ax1.transAxes, va="top", family="monospace", fontsize=9,
                        bbox=dict(facecolor="white", alpha=0.8))
        fps = max(1, int(round(1.0 / (Ts * a.every))))
        writer = animation.FFMpegWriter(fps=fps, bitrate=1800) if FFM else animation.PillowWriter(fps=fps)
        writer.setup(fig, video, dpi=80)
        rear_out = ~tk.inside(np.array([[float(x["ego_x"]), float(x["ego_y"])] for x in rows]))   # rear axle outside the road
        frames = list(range(0, len(rows), a.every))
        if frames[-1] != len(rows) - 1: frames.append(len(rows) - 1)
        for j in frames:
            q = rows[j]; ex, ey, eyaw = float(q["ego_x"]), float(q["ego_y"]), float(q["ego_yaw"]); br = q["filter_braking"] == "1"
            ro = bool(rear_out[j])
            egoP.set_xy(car(ex, ey, eyaw)); egoP.set_color("magenta" if ro else ("tab:red" if br else "tab:blue")); sense.center = (ex, ey)
            ego0.set_data([ex], [ey])
            H = np.array([(float(x["ego_x"]), float(x["ego_y"])) for x in rows[max(0, j - 400):j + 1]]); trail.set_data(H[:, 0], H[:, 1])
            txt = (f"t {float(q['t_s']):5.2f} s   lap {100 * float(q['lap_frac']):5.1f} %\n"
                   f"ego speed {float(q['ego_v']):.2f} m/s   throttle {float(q['throttle_applied']):+.2f}" + ("  FILTER ACTIVE" if br else ""))
            if has_opp:
                ox, oy = float(q["opp_x"]), float(q["opp_y"])
                oppP.set_xy(car(ox, oy, float(q["opp_yaw"]))); opp0.set_data([ox], [oy])
                txt += (f"\nopp speed {float(q['opp_v']):.2f} m/s   gap {float(q['gap_ds']):+.3f} m   lateral {float(q['lateral']):+.3f} m"
                        + ("\nopponent changing lane" if q["opp_lane_change"] == "1" else ""))
            for e, P_, P0 in zip(extra, exP, ex0):
                P_.set_xy(car(float(q[e + "_x"]), float(q[e + "_y"]), float(q[e + "_yaw"]))); P0.set_data([float(q[e + "_x"])], [float(q[e + "_y"])])
            if ro: txt += "\nREAR AXLE OUTSIDE THE ROAD"
            if j == len(rows) - 1: txt += f"\n\n>>> {r['result'].upper()}   (rear axle outside in {int(rear_out.sum())} of {len(rows)} steps)"
            info.set_text(txt)
            ax1.set_xlim(ex - a.zoom / 2, ex + a.zoom / 2); ax1.set_ylim(ey - a.zoom / 2, ey + a.zoom / 2)
            writer.grab_frame()
        for _ in range(fps): writer.grab_frame()
        writer.finish(); fig.savefig(base + "_end.png", dpi=120); plt.close(fig)
        print(f"   [{k + 1}/{len(todo)}] {os.path.basename(video)} ({r['result']})", flush=True)

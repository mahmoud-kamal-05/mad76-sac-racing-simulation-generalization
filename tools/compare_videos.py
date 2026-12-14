"""Side-by-side comparison videos: the same test drive in several versions (no filter, filters 1-4, opponent-free).

For every drive that exists in all given sets, the rendered videos are placed in a 2 x 3 grid (shorter videos hold their
last frame), so the same situation can be compared at the same moment in every version.

usage: python tools/compare_videos.py --base media/drives/gen2_v5_actor_bestval/test \
           --sets nofilter filter_hw0.3_lat0.055 filter2 filter3_h8 filter4_h8 solo --out media/compare/gen2_v5_actor_bestval
"""
import argparse, csv, glob, os, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--sets", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=780, help="width of one tile [px]")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dur = lambda f: float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f],
                                     capture_output=True, text=True).stdout.strip() or 0)
sets = [s for s in a.sets if os.path.exists(os.path.join(a.base, s, "index.csv"))]
missing = set(a.sets) - set(sets)
if missing: print("not found, left out:", ", ".join(sorted(missing)))
idx = list(csv.DictReader(open(os.path.join(a.base, sets[0], "index.csv"))))
rows = []
for r in idx:
    name = f"{r['map']}_drive{int(r['drive']):02d}"
    vids = [os.path.join(a.base, s, name + ".mp4") for s in sets]
    if not all(os.path.exists(v) for v in vids): continue
    out = os.path.join(a.out, name + "_compare.mp4")
    res = [list(csv.DictReader(open(os.path.join(a.base, s, "index.csv")))) for s in sets]
    res = [next((x["result"] for x in rr if x["map"] == r["map"] and x["drive"] == r["drive"]), "?") for rr in res]
    rows.append([r["map"], r["drive"]] + res)
    if os.path.exists(out): continue
    T = max(dur(v) for v in vids); n = len(vids); w, h = a.width, a.width // 2
    cols = 3 if n > 4 else 2
    lay = "|".join(f"{(k % cols) * w}_{(k // cols) * h}" for k in range(n))
    fc = "".join(f"[{k}:v]scale={w}:{h},tpad=stop_mode=clone:stop_duration={T:.1f}[v{k}];" for k in range(n))
    fc += "".join(f"[v{k}]" for k in range(n)) + f"xstack=inputs={n}:layout={lay}:fill=white[o]"
    cmd = ["ffmpeg", "-v", "error", "-y"] + sum([["-i", v] for v in vids], []) + \
          ["-filter_complex", fc, "-map", "[o]", "-t", f"{T:.1f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", out]
    subprocess.run(cmd, check=True); print("  ", os.path.basename(out), " / ".join(res), flush=True)
with open(os.path.join(a.out, "index.csv"), "w", newline="") as f:
    w_ = csv.writer(f); w_.writerow(["map", "drive"] + sets); w_.writerows(rows)
print(f"{len(rows)} comparison videos in {a.out}")

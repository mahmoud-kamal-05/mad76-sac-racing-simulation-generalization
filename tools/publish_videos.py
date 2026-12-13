"""Prepare the drive videos for GitHub.

1. copies a small set of key videos into <repo>/assets/videos/drives/ (thesis track names in the file names) and writes an index there;
2. packs all rendered drives (media/drives) into zip files of at most 1.9 GB for a GitHub Release.

usage (from the project folder):  python tools/publish_videos.py --repo ~/mad76-github --zips ~/mad76_videos_release
"""
import argparse, csv, glob, os, shutil, zipfile

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True); ap.add_argument("--zips", required=True)
ap.add_argument("--drives", default="media/drives")
ap.add_argument("--no-zips", action="store_true", help="only copy the key videos (no release zips)")
ap.add_argument("--rerender", action="store_true", help="render each key drive again (current renderer) before copying it")
a = ap.parse_args()
NAME = {"mad76": "T1", "map2": "T2", "map4": "T3", "map6": "T4", "map8": "T5", "newmap": "V1", "x5": "V2",
        "map3": "H1", "map5": "H2", "map7": "H3", "x6": "H4", "z1": "H5", "z8": "H6"}
ACTOR = {"gen2_s0_actor_last": "Attempt 1, last", "gen2_v0_actor_bestval": "Attempt 2, validation-selected", "gen2_v0_actor_last": "Attempt 2, last",
         "gen2_v3_actor_bestval": "Attempt 3 seed 0, validation-selected", "gen2_v3_actor_last": "Attempt 3 seed 0, last",
         "gen2_v3_s1_actor_bestval": "Attempt 3 seed 1, validation-selected", "gen2_v3_s1_actor_last": "Attempt 3 seed 1, last",
         "gen2_v3_s2_actor_bestval": "Attempt 3 seed 2, validation-selected", "gen2_v3_s2_actor_last": "Attempt 3 seed 2, last",
         "gen2_v4_actor_bestval": "Attempt 4, validation-selected", "gen2_v4_actor_last": "Attempt 4, last",
         "gen2_v5_actor_bestval": "Attempt 5 seed 0, validation-selected"}
SETNAME = {"nofilter": "no filter", "solo": "opponent-free control", "filter_hw0.3_lat0.055": "throttle safety filter"}

def idx(d):
    f = os.path.join(d, "index.csv")
    return list(csv.DictReader(open(f))) if os.path.exists(f) else []
def opp(r):
    if r["opponent"] in ("", "none"): return "no opponent"
    return {"stand": "stationary opponent", "crawl": "slow-moving opponent"}.get(r["opponent"], "normal-speed opponent")
def video(d, r): return os.path.join(d, f"{r['map']}_drive{int(r['drive']):02d}.mp4")

picks = []  # (source, short name, description)
def add(d, r, tag, note=""):
    actor, sset = d.split("/")[-3], d.split("/")[-1]; kind = d.split("/")[-2]
    src = video(d, r)
    if not os.path.exists(src) or any(p[0] == src for p in picks): return False
    short = f"{len(picks) + 1:02d}_{tag}_{NAME.get(r['map'], r['map'])}_drive{int(r['drive']):02d}_{r['result']}.mp4"
    desc = f"{ACTOR.get(actor, actor)}; {'test' if kind == 'test' else 'validation'} drive on {NAME.get(r['map'], r['map'])}, {opp(r)}, {SETNAME.get(sset, sset)}: {r['result'].replace('_', ' ')}"
    picks.append((src, short, desc + (f" ({note})" if note else ""))); return True

D = a.drives.rstrip("/")
best = f"{D}/gen2_v5_actor_bestval/test/nofilter"
# best actor: laps on the sharp track H3 and on two other tracks, and its collisions
for m, k in (("map7", 1), ("map5", 1), ("z8", 1)):
    for r in idx(best):
        if r["map"] == m and r["result"] == "lap": add(best, r, "best_actor", "best actor without a filter, 44 of 48 laps"); break
for r in [r for r in idx(best) if r["result"] == "collision"][:2]: add(best, r, "best_actor")
# throttle safety filter: the same drive without and with the filter (collision -> lap), up to three pairs
nf, fl = f"{D}/gen2_v4_actor_bestval/test/nofilter", f"{D}/gen2_v4_actor_bestval/test/filter_hw0.3_lat0.055"
F = {(r["map"], r["drive"]): r for r in idx(fl)}; n = 0
for r in idx(nf):
    q = F.get((r["map"], r["drive"]))
    if q and r["result"] == "collision" and q["result"] == "lap" and n < 3:
        add(nf, r, "filter_pair_without", "same drive as the next video"); add(fl, q, "filter_pair_with", "same drive as the previous video"); n += 1
# opponent-free control of attempt 4 on H3
for r in idx(f"{D}/gen2_v4_actor_bestval/test/solo"):
    if r["map"] == "map7" and r["result"] == "lap": add(f"{D}/gen2_v4_actor_bestval/test/solo", r, "opponent_free"); break
# a collision with a stationary opponent on the validation tracks (best actor)
for r in idx(f"{D}/gen2_v5_actor_bestval/val/nofilter"):
    if r["opponent"] == "stand" and r["result"] == "collision": add(f"{D}/gen2_v5_actor_bestval/val/nofilter", r, "stationary_collision"); break
# attempt 1 (generalization lost) and attempt 3 (first good multi-map attempt)
for r in idx(f"{D}/gen2_s0_actor_last/test/nofilter"):
    if r["result"] != "lap": add(f"{D}/gen2_s0_actor_last/test/nofilter", r, "attempt1", "8 of 48 laps"); break
for r in idx(f"{D}/gen2_v3_actor_last/test/nofilter"):
    if r["result"] == "lap" and r["map"] == "map7": add(f"{D}/gen2_v3_actor_last/test/nofilter", r, "attempt3"); break

out = os.path.join(os.path.expanduser(a.repo), "assets", "videos", "drives"); os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "README.md"), "w") as f:
    f.write("# Key drive videos\n\nTop view of single drives of the held-out test (H1-H6) and of the validation maps (V1, V2), rendered from the recorded drives. "
            "Track names as in the thesis (see the main README). Road surface light grey with its edges; ego car blue (red while a safety filter acts, magenta while its rear axle is outside the road), opponent orange. All other drives are in the GitHub Release [`drive-videos`](https://github.com/mahmoud-kamal-05/mad76-sac-racing-simulation-generalization/releases/tag/drive-videos).\n\n| Video | What it shows |\n|---|---|\n")
    for src, short, desc in picks:
        if a.rerender:
            import re, subprocess, sys
            m = re.match(r"(.+)_drive(\d+)\.mp4$", os.path.basename(src))
            subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "render_drives.py"),
                            os.path.dirname(src), "--pick", f"{m.group(1)}:{int(m.group(2))}", "--force"], check=True)
        shutil.copy2(src, os.path.join(out, short)); f.write(f"| [{short}]({short}) | {desc} |\n")
print(f"{len(picks)} key videos copied to {out}")

# zips for the release (videos are already compressed, so they are stored); skip copies of earlier checkpoints
if a.no_zips: raise SystemExit(0)
os.makedirs(os.path.expanduser(a.zips), exist_ok=True)
dirs = sorted({os.path.dirname(p) for p in glob.glob(f"{D}/**/index.csv", recursive=True)})
dirs = [d for d in dirs if "backup" not in d]
LIMIT, part, size, zf = int(1.9e9), 0, 0, None
def new_zip():
    global part, size, zf
    if zf: zf.close()
    part += 1; size = 0; zf = zipfile.ZipFile(os.path.join(os.path.expanduser(a.zips), f"drive_videos_part{part}.zip"), "w", zipfile.ZIP_STORED)
new_zip()
for d in dirs:
    files = [os.path.join(d, "index.csv")] + sorted(glob.glob(os.path.join(d, "*.mp4")))
    s = sum(os.path.getsize(x) for x in files)
    if size and size + s > LIMIT: new_zip()
    for x in files: zf.write(x, os.path.relpath(x, os.path.dirname(D)))
    size += s; print(f"part {part}: {d} ({s / 1e6:.0f} MB)")
zf.close()
for z in sorted(glob.glob(os.path.join(os.path.expanduser(a.zips), "*.zip"))): print(z, f"{os.path.getsize(z) / 1e9:.2f} GB")

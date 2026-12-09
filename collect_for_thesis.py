"""collect_for_thesis.py - gather the pictures and tables needed for the thesis figures into one small zip.
Only reads; the originals are not changed. Pictures are copied at reduced size."""
import os, glob, json, shutil, zipfile
import numpy as np
from PIL import Image

RUNS = [  # label, dashboard captures, run folder
    ("repro_stage2", "stage2/screenshots", "runs/stage2_final"),
    ("repro_stage3", "screenshots_stage3", "runs/stage3"),
    ("gen_A", "shots/gen_A", "runs/gen_A"),
    ("gen_C", "shots/gen_C", "runs/gen_C"),
    ("gen_B", "shots/gen_B", "runs/gen_B"),
    ("gen_B_s1", "shots/gen_B_s1", "runs/gen_B_s1"),
    ("gen_B_s2", "shots/gen_B_s2", "runs/gen_B_s2"),
    ("gen2_attempt1", "shots/gen2_s0", "runs/gen2_s0"),
    ("gen2_attempt2", "shots/gen2_v0", "runs/gen2_v0"),
    ("gen2_attempt3_s0", "shots/gen2_v3", "runs/gen2_v3"),
    ("gen2_attempt3_s1", "shots/gen2_v3_s1", "runs/gen2_v3_s1"),
    ("gen2_attempt3_s2", "shots/gen2_v3_s2", "runs/gen2_v3_s2"),
    ("gen2_attempt4", "shots/gen2_v4", "runs/gen2_v4"),
]
IMG = (".png", ".jpg", ".jpeg")
OUT = "thesis_media"; N_CAPTURES = 12
shutil.rmtree(OUT, ignore_errors=True)

def put(src, dst, size=1400):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        im = Image.open(src); im.thumbnail((size, size)); im.save(os.path.splitext(dst)[0] + ".png", optimize=True)
    except Exception as e:
        print("   skipped", src, e)

report = {}
for label, shots, run in RUNS:
    r = report[label] = {}
    caps = sorted(d for d in glob.glob(os.path.join(shots, "*")) if os.path.isdir(d)
                  and any(f.lower().endswith(IMG) for f in os.listdir(d)))
    r["captures"] = len(caps)
    if caps:
        for f in os.listdir(caps[-1]):                              # last capture: every panel
            if f.lower().endswith(IMG): put(os.path.join(caps[-1], f), os.path.join(OUT, label, "dashboard_last", f))
        r["last_capture"] = os.path.basename(caps[-1]); r["panels"] = sorted(f for f in os.listdir(caps[-1]) if f.lower().endswith(IMG))
        pick = sorted({caps[int(round(i))] for i in np.linspace(0, len(caps) - 1, min(N_CAPTURES, len(caps)))})
        for d in pick:                                              # evenly spaced captures: full page only
            full = [f for f in sorted(os.listdir(d)) if f.lower().endswith(IMG) and "full" in f.lower()] or \
                   [f for f in sorted(os.listdir(d)) if f.lower().endswith(IMG)][:1]
            for f in full: put(os.path.join(d, f), os.path.join(OUT, label, "dashboard_over_time", os.path.basename(d) + "_" + f))
    hist = os.path.join(run, "history")
    hs = sorted(f for f in glob.glob(os.path.join(hist, "*")) if f.lower().endswith(IMG))
    r["history_pictures"] = len(hs)
    for f in hs: put(f, os.path.join(OUT, label, "history", os.path.basename(f)), size=1200)
    for t in ("episodes.csv", "evals.csv", "val_evals.csv", "bestval.json", "records.json"):
        p = os.path.join(run, t)
        if os.path.exists(p):
            os.makedirs(os.path.join(OUT, label, "tables"), exist_ok=True); shutil.copy2(p, os.path.join(OUT, label, "tables", t))
    print(f"{label:18s} captures {r['captures']:3d} | history pictures {r['history_pictures']:3d} | panels {len(r.get('panels', []))}", flush=True)
json.dump(report, open(os.path.join(OUT, "report.json"), "w"), indent=1)
with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT):
        for f in files: z.write(os.path.join(root, f))
print(f"\nsaved {OUT}.zip ({os.path.getsize(OUT + '.zip') / 1e6:.1f} MB)")

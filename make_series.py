"""make_series.py - build a figure series (grid of pictures over training time) for one run.

Works on two kinds of folders:
  runs/<run>/history      one picture per checkpoint (file names contain the episode, e.g. ...ep1024...)
  shots/<run>             one sub-folder per 30-minute capture, each with the same set of panel pictures
Use --list first to see which pictures are available, then pick one with --panel."""
import argparse, glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.image import imread

ap = argparse.ArgumentParser()
ap.add_argument("src", help="runs/<run>/history or shots/<run>")
ap.add_argument("--panel", default="", help="part of the file name to use (e.g. trajector, evaluation, 00_full)")
ap.add_argument("--n", type=int, default=6, help="number of pictures in the series")
ap.add_argument("--cols", type=int, default=3)
ap.add_argument("--title", default=None)
ap.add_argument("--out", default=None, help="output PNG (default figures/series/<run>_<panel>.png)")
ap.add_argument("--list", action="store_true", help="only list the available picture names")
a = ap.parse_args()

IMG = (".png", ".jpg", ".jpeg")
src = a.src.rstrip("/")
subdirs = sorted(d for d in glob.glob(os.path.join(src, "*")) if os.path.isdir(d))
if subdirs:                                     # shots/<run>: one sub-folder per capture
    mode = "captures"
    groups = [(os.path.basename(d), sorted(f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(IMG))) for d in subdirs]
    groups = [(k, fs) for k, fs in groups if fs]
else:                                           # history: one picture per checkpoint
    mode = "checkpoints"
    groups = [("", sorted(f for f in glob.glob(os.path.join(src, "*")) if f.lower().endswith(IMG)))]

def ep_of(path):
    m = re.search(r"ep(?:isode)?[_-]?(\d+)", os.path.basename(path), re.I)
    return int(m.group(1)) if m else None

if a.list:
    names = sorted({re.sub(r"\d+", "#", os.path.basename(f)) for _, fs in groups for f in fs})
    print(f"{src}: {mode}, {len(groups) if mode == 'captures' else len(groups[0][1])} items")
    for n in names: print("   ", n)
    raise SystemExit

items = []                                      # (label, path)
if mode == "captures":
    for k, fs in groups:
        hit = [f for f in fs if a.panel.lower() in os.path.basename(f).lower()]
        if hit: items.append((k.replace("_", " "), hit[0]))
else:
    fs = [f for f in groups[0][1] if a.panel.lower() in os.path.basename(f).lower()]
    fs.sort(key=lambda f: (ep_of(f) is None, ep_of(f) or 0, f))
    items = [(f"episode {ep_of(f)}" if ep_of(f) is not None else os.path.basename(f), f) for f in fs]
if not items:
    raise SystemExit(f"no picture matches --panel '{a.panel}' in {src}; run with --list to see the names")
n = min(a.n, len(items))
pick = [items[int(round(i))] for i in np.linspace(0, len(items) - 1, n)]
cols = min(a.cols, n); rows = int(np.ceil(n / cols))
first = imread(pick[0][1]); h, w = first.shape[:2]
fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, (4.2 * h / w + 0.5) * rows), squeeze=False)
for ax in axs.ravel(): ax.axis("off")
for k, (lab, f) in enumerate(pick):
    ax = axs.ravel()[k]; ax.imshow(imread(f)); ax.set_title(f"({chr(97 + k)}) {lab}", fontsize=10)
run = os.path.basename(src if mode == "captures" else os.path.dirname(src))
fig.suptitle(a.title or f"{run}: {a.panel or 'pictures'} over training ({n} of {len(items)})", fontsize=12)
fig.tight_layout()
out = a.out or os.path.join("figures", "series", f"{run}_{re.sub(r'[^A-Za-z0-9]+', '_', a.panel or 'all').strip('_')}.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200); print("saved", out, "|", ", ".join(l for l, _ in pick))

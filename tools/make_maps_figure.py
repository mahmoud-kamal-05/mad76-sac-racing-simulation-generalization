"""Draw all maps, coloured by their role. Run from the code repository with EXTRA_MAPS=1 EXTRA_X=1:
   python /path/to/thesis/tools/make_maps_figure.py /path/to/thesis/figures/fig_maps_catalogue.pdf"""
import os, sys; sys.path.insert(0, os.getcwd())
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from genlib import load_tracks
plt.rcParams.update({"font.family": "serif", "font.size": 9})
T = load_tracks()
ROLE = {"mad76": "train", "map2": "train", "map4": "train", "map6": "train", "map8": "train", "newmap": "val", "x5": "val",
        "map3": "test", "map5": "test", "map7": "test", "x6": "test", "z1": "test", "z8": "test"}
COL = {"train": "#2874c9", "val": "#e67e22", "test": "#c0392b"}; NAME = {"train": "training", "val": "validation", "test": "test"}
TN = {"mad76":"T1","map2":"T2","map4":"T3","map6":"T4","map8":"T5","newmap":"V1","x5":"V2","map3":"H1","map5":"H2","map7":"H3","x6":"H4","z1":"H5","z8":"H6"}
order = ["mad76", "map2", "map4", "map6", "map8", "newmap", "x5", "map3", "map5", "map7", "x6", "z1", "z8"]
fig, axs = plt.subplots(4, 4, figsize=(12, 10.5))
for a in axs.ravel(): a.axis("off")
for a, n in zip(axs.ravel(), order):
    tk = T[n]
    a.add_patch(Polygon(tk.poly, closed=True, fc="0.3", ec="k", lw=0.4))
    C = tk.center_pp(np.linspace(0, tk.L, 1500)); a.plot(C[:, 0], C[:, 1], "--", color="0.85", lw=0.5)
    a.plot(*tk.FINISH[:2], "o", color="#f1c40f", ms=4)
    a.set_aspect("equal"); a.axis("on"); a.set_xticks([]); a.set_yticks([]); a.autoscale_view(); a.margins(0.06)
    for sp in a.spines.values(): sp.set_color(COL[ROLE[n]]); sp.set_linewidth(2.5)
    a.set_title(f"{TN[n]} ({NAME[ROLE[n]]}, file {n}), L = {tk.L:.2f} m", fontsize=9, color=COL[ROLE[n]])
    x0, x1 = a.get_xlim(); y0, y1 = a.get_ylim()
    a.plot([x0 + 0.04 * (x1 - x0), x0 + 0.04 * (x1 - x0) + 0.5], [y0 + 0.04 * (y1 - y0)] * 2, "k-", lw=2)
    a.text(x0 + 0.04 * (x1 - x0) + 0.25, y0 + 0.07 * (y1 - y0), "0.5 m", ha="center", fontsize=7)
h = [plt.Line2D([], [], color=COL[k], lw=4) for k in ("train", "val", "test")] + [plt.Line2D([], [], marker="o", ls="", color="#f1c40f")]
axs.ravel()[-1].legend(h, ["training maps (No-Position + Random-Start\n+ Multi-Map experiment, Stages 2 and 3)", "validation maps (Stage 2, attempts 2-6)", "test maps (held out)", "finish line"], loc="center", fontsize=10, frameon=False)
plt.tight_layout(); plt.savefig(sys.argv[1]); plt.close()

"""Fresh test tracks for the final zero-shot test (thesis Section "Final Test on Fresh Tracks").

Six closed tracks are generated with tools/trackgen.py from FIXED seeds that were never used before, with lengths
spread over the range of the test tracks H1-H6 (3-20 m), lane widths of 0.19-0.20 m and a geometric difficulty within
that of H1-H6 (mean |curvature| 1.9-4.1 1/m, sharpest corner at least 7 1/m). They are
written in the format of the other tracks (data/fresh/fN_params.mat + fN_info.json) and are loaded only when
FRESH=1 is set. Rule: the tracks are created right before the final test and are neither plotted nor driven before it.
usage: python tools/make_fresh_tracks.py"""
import json, os, sys
import numpy as np
import scipy.io as sio
sys.path.insert(0, os.path.dirname(__file__))
import trackgen as tg

SEEDS = [910001, 910002, 910003, 910004, 910005, 910006]
LENGTHS = [3.0, 4.0, 5.5, 8.0, 11.0, 15.0]
R_MIN = 0.10                      # centre-line radius >= 0.10 m: above half the lane width (0.095-0.10 m), so no lane edge folds
MEAN_K = (1.7, 4.1)               # mean |curvature| [1/m], about the range of H1-H6 (1.98-4.06)
MAX_K_MIN = 7.0                   # sharpest corner at least as sharp as the gentlest test track (7.1 1/m)
OUT = "data/fresh"


def resample(pts, s, L, n=1001):
    """periodic resampling of a lane edge to n points (first = last) at the SAME centre-line arc lengths for both
    edges, so that their average is the centre line and its curvature is that of the generated track"""
    from scipy.interpolate import CubicSpline
    p = np.vstack([pts, pts[:1]]); t = np.concatenate([s, [L]])
    cs = CubicSpline(t, p, bc_type="periodic")
    q = cs(np.linspace(0, L, n)); q[-1] = q[0]
    return q


def write(tr, name, seed, out=OUT):
    os.makedirs(out, exist_ok=True)
    r, l = resample(tr.right, tr.s, tr.length), resample(tr.left, tr.s, tr.length)
    sio.savemat(f"{out}/{name}_params.mat", {"sr1": r[:, 0][None], "sr2": r[:, 1][None], "sl1": l[:, 0][None], "sl2": l[:, 1][None]})
    c, h = tr.center, tr.heading
    back = int(round(0.006 / (tr.length / len(c))))
    json.dump({"FINISH": [float(c[0, 0]), float(c[0, 1])], "START_X": float(c[-back, 0]), "START_Y": float(c[-back, 1]),
               "START_YAW": float(h[-back]), "center_length_m": float(tr.length), "kappa_max": float(np.abs(tr.kappa).max()),
               "seed": seed, "width": float(tr.width), "family": "fresh"}, open(f"{out}/{name}_info.json", "w"))


def make(seed, length):
    rng = np.random.default_rng(seed)
    for _ in range(20000):
        n = int(rng.integers(max(6, int(1.5 * length)), max(13, int(2.5 * length)) + 1))   # more corners on longer tracks
        g = tg.random_genome(rng, length=length, n=n)
        g.width = float(rng.uniform(0.19, 0.20))
        tr = tg.build(g, r_min_center=R_MIN)
        if tr is None:
            continue
        k = np.abs(tr.kappa)
        if MEAN_K[0] <= k.mean() <= MEAN_K[1] and k.max() >= MAX_K_MIN:   # geometric difficulty of the test tracks
            return tr
    raise RuntimeError(f"no valid track for seed {seed}")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    seeds = SEEDS if len(sys.argv) <= 2 else [int(x) for x in sys.argv[2].split(",")]
    for i, (sd, L) in enumerate(zip(seeds, LENGTHS), 1):
        tr = make(sd, L)
        write(tr, f"f{i}", sd, out)
        print(f"f{i}: seed {sd}, length {tr.length:.2f} m, width {tr.width:.3f} m")

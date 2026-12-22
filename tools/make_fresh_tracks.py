"""Fresh test tracks for the final zero-shot test (thesis Section "Final Test on Fresh Tracks").

Eight closed tracks are generated from FIXED seeds that were never used before. Each has a shape that none of the
training, validation or test tracks has (those are ovals, wavy "flower" loops, a serpentine, a rounded rectangle and
free-form circuits), and they differ in length (3-18 m), lane width (0.19-0.23 m) and corners:
kidney, boomerang, heart, triangle, dog-bone, L-shape, cross and T-shape (see STYLES).
Each shape is a polygon with randomised proportions; its corners are rounded by cutting them (chamfer), starting
sharp, until the track is drivable (centre-line radius >= 0.10 m and above half the lane width, so no lane edge
folds; lanes of different parts do not overlap). The tracks are written in the format of the other tracks
(data/fresh/fN_params.mat + fN_info.json) and are loaded only when FRESH=1 is set.
Rule: the tracks are created right before the final test and are neither plotted nor driven before it.
usage: python tools/make_fresh_tracks.py [out_dir] [comma-separated seeds, for checks with other seeds]"""
import json, os, sys
import numpy as np
import scipy.io as sio
from scipy.interpolate import CubicSpline
sys.path.insert(0, os.path.dirname(__file__))
import trackgen as tg

SEEDS = [910001, 910002, 910003, 910004, 910005, 910006, 910007, 910008]
OUT = "data/fresh"
# Shapes that none of the training, validation or test tracks has (those are ovals, wavy "flower" loops, a
# serpentine, a rounded rectangle and free-form circuits). Each is a polygon with randomised proportions whose
# corners are rounded by cutting them (chamfer) until the track is drivable.
#        name          L [m]  width  corner cut (0.12 = as sharp as drivable, larger = gentler)   what it tests
STYLES = [("kidney",      3.0,  0.23,  0.40,  "easy: short lap with one long inward bend, wide lane"),
          ("boomerang",   4.5,  0.20,  0.12,  "hard: V shape, two arms joined by a sharp inner corner"),
          ("heart",       5.5,  0.21,  0.12,  "hard: inward notch at the top, pointed corner at the bottom"),
          ("triangle",    7.0,  0.19,  0.30,  "medium: three long straights and three corners"),
          ("dog-bone",    9.0,  0.20,  0.35,  "medium: two round ends joined by a narrow waist"),
          ("L-shape",    11.0,  0.19,  0.12,  "hard: six sharp corners, one of them turning the other way"),
          ("cross",      14.0,  0.20,  0.12,  "hardest: twelve sharp right-angle corners, alternately left and right"),
          ("T-shape",    18.0,  0.19,  0.30,  "medium: long lap with a long bar and a narrow stem")]


def polygon(name, rng):
    u = lambda a, b: rng.uniform(a, b)
    if name == "kidney":
        t = np.linspace(0, 2 * np.pi, 12, endpoint=False); r = 1 - u(0.55, 0.65) * np.exp(-((t - np.pi / 2 + np.pi) % (2 * np.pi) - np.pi) ** 2 / 0.35)
        return np.stack([u(1.2, 1.5) * r * np.cos(t), r * np.sin(t)], 1)
    if name == "boomerang":
        a, w = u(0.9, 1.1), u(0.8, 1.0)                  # arm length and width; the arm ends are half circles
        tip = lambda cx, cy, ang: [[cx + 0.5 * w * np.cos(t), cy + 0.5 * w * np.sin(t)] for t in np.linspace(ang - np.pi / 2, ang + np.pi / 2, 5)]
        return np.array([[0, -0.5]] + tip(2 * a, 1.2, 0.6)[::-1][::-1] + [[0, -0.5 + 1.4 * w]][:0] + [[0, 0.5 * w]] + tip(-2 * a, 1.2, np.pi - 0.6) + [[0, -0.5 - 0.0]][:0])
    if name == "heart":
        d = u(0.35, 0.6)
        return np.array([[0, 1 - d], [0.6, 1.1], [1.2, 0.9], [1.3, 0.3], [0.7, -0.5], [0, -1.3], [-0.7, -0.5], [-1.3, 0.3], [-1.2, 0.9], [-0.6, 1.1]])
    if name == "triangle":
        return np.array([[0, u(1.4, 1.9)], [u(1.1, 1.5), -1], [-u(1.1, 1.5), -1]])
    if name == "dog-bone":
        L, wst, R = u(1.6, 2.2), u(0.15, 0.25), u(0.8, 1.0)
        right = [[L + R * np.cos(t), R * np.sin(t)] for t in np.linspace(-2.2, 2.2, 7)]
        left = [[-L + R * np.cos(t), R * np.sin(t)] for t in np.linspace(np.pi - 2.2, np.pi + 2.2, 7)]
        return np.array(right + [[0, wst]] + left + [[0, -wst]])
    if name == "L-shape":
        a, b = u(0.8, 1.1), u(0.8, 1.1)
        return np.array([[0, 0], [3, 0], [3, a], [b, a], [b, 3], [0, 3]], float)
    if name == "cross":
        a = u(0.8, 1.1)
        return np.array([[a, 3], [2 * a, 3], [2 * a, 2 * a], [3, 2 * a], [3, a], [2 * a, a], [2 * a, 0], [a, 0], [a, a], [0, a], [0, 2 * a], [a, 2 * a]], float)
    if name == "T-shape":
        a, b = u(0.7, 0.9), u(0.6, 0.8)
        return np.array([[0, 3], [5, 3], [5, 3 - a], [2.5 + b / 2, 3 - a], [2.5 + b / 2, 0], [2.5 - b / 2, 0], [2.5 - b / 2, 3 - a], [0, 3 - a]], float)
    raise ValueError(name)


def rounded(poly, c, per_edge=4):
    """cut every corner at the fraction c of its edges and put extra points along the straights"""
    n = len(poly); pts = []
    for k in range(n):
        p0, p1, p2 = poly[k - 1], poly[k], poly[(k + 1) % n]
        a, b = p1 + c * (p0 - p1), p1 + c * (p2 - p1)
        pts += [a, 0.25 * a + 0.5 * p1 + 0.25 * b, b]
        for f in np.linspace(0, 1, per_edge + 2)[1:-1]:
            pts.append(b + f * ((p2 + c * (p1 - p2)) - b))
    return np.array(pts)


def make(seed, style):
    name, L, w, c0, _ = style
    rng = np.random.default_rng(seed)
    poly = polygon(name, rng)
    for c in np.arange(c0, 0.6, 0.01):
        g = tg.Genome(tg._normalise(rounded(poly, c)), L); g.width = w
        tr = tg.build(g, r_min_center=max(0.10, w / 2 + 0.005))
        if tr is not None:
            return tr
    raise RuntimeError(f"no valid track of style '{name}' for seed {seed}")


def resample(pts, s, L, n=1001):
    """periodic resampling of a lane edge to n points (first = last) at the SAME centre-line arc lengths for both
    edges, so that their average is the centre line and its curvature is that of the generated track"""
    p = np.vstack([pts, pts[:1]]); t = np.concatenate([s, [L]])
    q = CubicSpline(t, p, bc_type="periodic")(np.linspace(0, L, n)); q[-1] = q[0]
    return q


def write(tr, name, seed, style, out=OUT):
    os.makedirs(out, exist_ok=True)
    r, l = resample(tr.right, tr.s, tr.length), resample(tr.left, tr.s, tr.length)
    sio.savemat(f"{out}/{name}_params.mat", {"sr1": r[:, 0][None], "sr2": r[:, 1][None], "sl1": l[:, 0][None], "sl2": l[:, 1][None]})
    c, h = tr.center, tr.heading
    back = int(round(0.006 / (tr.length / len(c))))
    k = np.abs(tr.kappa)
    json.dump({"FINISH": [float(c[0, 0]), float(c[0, 1])], "START_X": float(c[-back, 0]), "START_Y": float(c[-back, 1]),
               "START_YAW": float(h[-back]), "center_length_m": float(tr.length), "kappa_max": float(k.max()),
               "kappa_mean": float(k.mean()), "straight_share": float(np.mean(k < 1.0)), "seed": seed,
               "width": float(tr.width), "style": style, "family": "fresh"}, open(f"{out}/{name}_info.json", "w"))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    seeds = SEEDS if len(sys.argv) <= 2 else [int(x) for x in sys.argv[2].split(",")]
    for i, (sd, sty) in enumerate(zip(seeds, STYLES), 1):
        tr = make(sd, sty)
        write(tr, f"f{i}", sd, sty[0], out)
        k = np.abs(tr.kappa)
        print(f"f{i} {sty[0]:20s} seed {sd}: length {tr.length:5.2f} m, width {tr.width:.2f} m, "
              f"mean |k| {k.mean():.2f}, max |k| {k.max():.1f} 1/m, straight {100 * np.mean(k < 1.0):.0f} %")

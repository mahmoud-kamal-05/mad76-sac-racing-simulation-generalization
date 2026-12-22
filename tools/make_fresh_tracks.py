"""Fresh test tracks for the final zero-shot test (thesis Section "Final Test on Fresh Tracks").

Eight closed tracks of different lengths, shapes, curvature and difficulty are generated with tools/trackgen.py from
FIXED seeds that were never used before, so that the final test covers every kind of layout:

  name  style                      length   shape and what it tests
  f1    short and twisty           2.5 m    many corners on a very short lap; crowded with three opponents
  f2    oval with straights        6 m      stretched, few corners; long straights at full speed, then braking
  f3    S-curves                   5 m      alternating left/right corners; changes of direction
  f4    hairpins                   8 m      few very tight corners joined by straights; hard braking and turning
  f5    flowing                    18 m     long, smooth, gentle corners; the longest lap
  f6    technical                  13 m     many tight corners in a row; the hardest layout
  f7    wide and easy              4 m      wide lane (0.23 m), gentle corners; the easiest layout
  f8    narrow and sharp           10 m     narrow lane (0.19 m), the sharpest corners allowed

Every style has acceptance limits on mean |curvature|, sharpest corner and the share of straight track (|curvature|
< 1 1/m); a random layout is drawn until one meets them. The centre-line radius is at least 0.10 m (0.12 m for the
wide lane), so no lane edge folds. The tracks are written in the format of the other tracks (data/fresh/fN_params.mat
+ fN_info.json) and are loaded only when FRESH=1 is set.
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
#        name style                 L     width  r_min  control points  shape          mean|k|      max|k|       straight share
STYLES = [("short and twisty",      2.5,  0.19,  0.10,  (9, 14),        "random",     (2.5, 6.0),  (7.0, 10.0), (0.0, 0.5)),
          ("oval with straights",   6.0,  0.20,  0.10,  (6, 8),         "oval",       (0.8, 2.0),  (2.0, 10.0), (0.35, 1.0)),
          ("S-curves",              5.0,  0.20,  0.10,  (10, 14),       "wavy",       (2.0, 5.0),  (5.0, 10.0), (0.0, 0.6)),
          ("hairpins",              8.0,  0.19,  0.10,  (6, 10),        "hairpin",    (1.2, 3.5),  (8.0, 10.0), (0.3, 1.0)),
          ("flowing",              18.0,  0.20,  0.10,  (12, 20),       "random",     (0.6, 1.6),  (2.0, 6.0),  (0.0, 1.0)),
          ("technical",            13.0,  0.19,  0.10,  (20, 30),       "random",     (1.5, 4.5),  (7.5, 10.0), (0.0, 0.55)),
          ("wide and easy",         4.0,  0.23,  0.12,  (6, 8),         "random",     (1.4, 2.4),  (2.0, 5.0),  (0.0, 1.0)),
          ("narrow and sharp",     10.0,  0.19,  0.10,  (14, 22),       "random",     (1.4, 4.0),  (9.0, 10.0), (0.0, 0.7))]


def genome(rng, L, n, shape):
    if shape == "random":
        return tg.random_genome(rng, length=L, n=n)
    a = (np.arange(n) + rng.uniform(-0.2, 0.2, n)) * 2 * np.pi / n
    if shape == "oval":                                    # stretched ellipse: two long straights
        ar = rng.uniform(2.2, 3.2)
        ctrl = np.stack([ar * np.cos(a), np.sin(a)], 1) + rng.normal(0, 0.05, (n, 2))
    elif shape == "wavy":                                  # circle with a radial wave: alternating corners
        k = int(rng.integers(3, 5)); amp = rng.uniform(0.25, 0.4)
        r = 1 + amp * np.sin(k * a + rng.uniform(0, 2 * np.pi))
        ctrl = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    else:                                                  # hairpins: deep inward notches between straight arms
        r = np.ones(n); idx = rng.choice(n, size=int(rng.integers(2, 4)), replace=False); r[idx] = rng.uniform(0.25, 0.45, len(idx))
        ctrl = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    return tg.Genome(tg._normalise(ctrl), L)


def make(seed, style):
    name, L, w, r_min, nr, shape, mk, xk, st = style
    rng = np.random.default_rng(seed)
    for _ in range(40000):
        g = genome(rng, L, int(rng.integers(nr[0], nr[1] + 1)), shape); g.width = w
        tr = tg.build(g, r_min_center=r_min)
        if tr is None:
            continue
        k = np.abs(tr.kappa)
        if mk[0] <= k.mean() <= mk[1] and xk[0] <= k.max() <= xk[1] and st[0] <= float(np.mean(k < 1.0)) <= st[1]:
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

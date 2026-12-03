"""Procedural closed-loop tracks for the MAD76 car, plus a mutation operator.

Simulator-independent: only numpy and scipy. A track is described by a small *genome*
(periodic-spline control points + target length), so it can be mutated, stored as JSON
and rebuilt exactly.

Physical limits used for validity (from the car and track data of this project):
  car wheelbase 32.5 mm, steering about 0.38 rad  ->  minimum turning radius about 0.083 m
  lane width 0.19 m (test maps 0.19 - 0.23 m)
The default minimum centre-line radius is 0.11 m: larger than the car's turning radius
and larger than half the lane width (0.095 m), so the inner lane edge never folds into a cusp.
The original MAD track has tighter corners (curvature up to about 24 1/m in its curvature
plot), so lower `r_min_center` if you want generated tracks that are as tight as that one.
"""
import json
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

LANE_WIDTH = 0.19
R_MIN_CENTER = 0.11
CLEARANCE = 0.02          # extra gap between lanes that touch each other (m)
DS = 0.01                 # arc-length resolution of the built centre line (m)


# ----------------------------------------------------------------------------- genome
@dataclass
class Genome:
    ctrl: np.ndarray                  # (n, 2) control points, unit-mean-radius shape
    length: float                     # target centre-line length in metres
    width: float = LANE_WIDTH
    meta: dict = field(default_factory=dict)

    def copy(self):
        return Genome(self.ctrl.copy(), float(self.length), float(self.width), dict(self.meta))

    def to_json(self):
        return json.dumps({'ctrl': self.ctrl.tolist(), 'length': self.length, 'width': self.width, 'meta': self.meta})

    @staticmethod
    def from_json(s):
        d = json.loads(s)
        return Genome(np.array(d['ctrl'], float), d['length'], d['width'], d.get('meta', {}))


def _normalise(ctrl):
    c = ctrl - ctrl.mean(0)
    return c / np.sqrt((c ** 2).sum(1)).mean()


# ----------------------------------------------------------------------------- track
@dataclass
class Track:
    center: np.ndarray      # (N, 2) uniformly spaced along arc length
    s: np.ndarray           # (N,) arc length
    kappa: np.ndarray       # (N,) signed curvature (1/m)
    heading: np.ndarray     # (N,) tangent angle (rad)
    left: np.ndarray        # (N, 2) left lane edge
    right: np.ndarray       # (N, 2) right lane edge
    width: float
    length: float
    genome: Genome = None

    def descriptor(self):
        """Small vector used to keep a pool diverse: length, curvature level, corner share, turning."""
        k = np.abs(self.kappa)
        ds = self.length / len(k)
        sg = np.sign(np.where(np.abs(self.kappa) < 1.0, 0.0, self.kappa))
        nz = sg[sg != 0]
        sign_changes = int(np.sum(nz[1:] != nz[:-1])) if len(nz) > 1 else 0
        return np.array([np.log(self.length / 1.84), k.mean() / 5.0, k.max() / 10.0,
                         float(np.mean(k > 4.0)), sign_changes / 6.0])

    def difficulty(self):
        """Scalar geometric difficulty: mean absolute curvature weighted by the tightest corner."""
        k = np.abs(self.kappa)
        return float(0.6 * k.mean() + 0.4 * k.max() / 3.0)

    def save_npz(self, path):
        np.savez(path, center=self.center, s=self.s, kappa=self.kappa, heading=self.heading,
                 left=self.left, right=self.right, width=self.width, length=self.length)


def _spline(ctrl):
    """Periodic cubic spline through the control points, chord-length parametrised
    (uniform-index parametrisation overshoots badly when the points are unevenly spaced)."""
    pts = np.vstack([ctrl, ctrl[:1]])
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(d)])
    return CubicSpline(t, pts, bc_type='periodic'), float(t[-1])


def build(genome, ds=DS, r_min_center=R_MIN_CENTER, clearance=CLEARANCE, check=True):
    """Genome -> Track, or None if the layout is not drivable (too tight, overlapping, degenerate)."""
    ctrl = _normalise(genome.ctrl)
    n = len(ctrl)
    if n < 5:
        return None
    cs, T = _spline(ctrl)
    t = np.linspace(0, T, 4000, endpoint=False)
    p = cs(t)
    seg = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
    L0 = seg.sum()
    if not np.isfinite(L0) or L0 <= 0:
        return None
    scale = genome.length / L0
    cs, T = _spline(ctrl * scale)
    t = np.linspace(0, T, 4000, endpoint=False)
    # uniform arc-length resampling
    p = cs(t)
    seg = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1]
    N = int(round(L / ds))
    s_new = np.linspace(0, L, N, endpoint=False)
    t_dense = np.concatenate([t, [T]])
    t_new = np.interp(s_new, cum, t_dense)
    d1 = cs(t_new, 1)
    d2 = cs(t_new, 2)
    center = cs(t_new)
    sp2 = (d1 ** 2).sum(1)
    kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.power(sp2, 1.5)
    heading = np.arctan2(d1[:, 1], d1[:, 0])
    nrm = np.stack([-np.sin(heading), np.cos(heading)], 1)
    w = genome.width
    left = center + nrm * w / 2
    right = center - nrm * w / 2
    tr = Track(center, s_new, kappa, heading, left, right, w, float(L), genome)
    if check and not is_valid(tr, r_min_center, clearance):
        return None
    return tr


def is_valid(tr, r_min_center=R_MIN_CENTER, clearance=CLEARANCE):
    if not np.all(np.isfinite(tr.kappa)):
        return False
    if np.abs(tr.kappa).max() > 1.0 / r_min_center:
        return False
    # lanes of non-neighbouring parts must not overlap: centre-line distance >= width + clearance
    need = tr.width + clearance
    sep = np.pi * r_min_center                       # arc separation beyond which two points count as different parts
    tree = cKDTree(tr.center)
    pairs = tree.query_pairs(need, output_type='ndarray')
    if len(pairs):
        da = np.abs(tr.s[pairs[:, 0]] - tr.s[pairs[:, 1]])
        da = np.minimum(da, tr.length - da)
        if np.any(da > sep):
            return False
    return True


# ----------------------------------------------------------------------------- random generation
def random_genome(rng, length=None, n=None, length_range=(1.6, 6.0)):
    if length is None:
        length = float(np.exp(rng.uniform(np.log(length_range[0]), np.log(length_range[1]))))
    if n is None:
        n = int(rng.integers(6, 13))
    ang = (np.arange(n) + rng.uniform(-0.3, 0.3, n)) * 2 * np.pi / n
    rad = np.clip(1 + rng.normal(0, rng.uniform(0.1, 0.45), n), 0.3, 1.9)
    ctrl = np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
    ctrl += rng.normal(0, rng.uniform(0.0, 0.1), ctrl.shape)   # breaks star-shape: allows S-curves and hairpins
    return Genome(_normalise(ctrl), length)


def generate(rng, length=None, length_range=(1.6, 6.0), max_tries=300, **kw):
    """Rejection sampling of a valid random track; returns None if nothing valid was found."""
    for _ in range(max_tries):
        tr = build(random_genome(rng, length, length_range=length_range), **kw)
        if tr is not None:
            return tr
    return None


# ----------------------------------------------------------------------------- mutation
OPS = ('move', 'twist', 'add', 'remove', 'stretch', 'length')
OP_P = np.array([0.40, 0.15, 0.10, 0.10, 0.12, 0.13])


def mutate_genome(g, rng, strength=1.0, length_range=(1.6, 6.0), n_range=(6, 16)):
    c = _normalise(g.ctrl).copy()
    L = g.length
    op = rng.choice(OPS, p=OP_P / OP_P.sum())
    n = len(c)
    if op == 'move':                                   # move one or two control points ("move a gate")
        for i in rng.choice(n, size=int(rng.integers(1, 3)), replace=False):
            c[i] += rng.normal(0, 0.16 * strength, 2)
    elif op == 'twist':                                # rotate a contiguous arc of points ("rotate gates")
        k = int(rng.integers(3, min(6, n)))
        i0 = int(rng.integers(0, n))
        idx = [(i0 + j) % n for j in range(k)]
        cen = c[idx].mean(0)
        a = rng.normal(0, 0.45 * strength)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        c[idx] = (c[idx] - cen) @ R.T + cen
    elif op == 'add' and n < n_range[1]:
        i = int(rng.integers(0, n))
        mid = (c[i] + c[(i + 1) % n]) / 2 + rng.normal(0, 0.12 * strength, 2)
        c = np.insert(c, i + 1, mid, axis=0)
    elif op == 'remove' and n > n_range[0]:
        c = np.delete(c, int(rng.integers(0, n)), axis=0)
    elif op == 'stretch':
        a = rng.uniform(0, np.pi)
        f = np.exp(rng.normal(0, 0.2 * strength))
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        c = (c @ R) * np.array([f, 1 / f]) @ R.T
    else:                                              # 'length' (also the fallback for blocked add/remove)
        L = float(np.clip(L * np.exp(rng.normal(0, 0.15 * strength)), *length_range))
    meta = dict(g.meta); meta['last_op'] = str(op)
    return Genome(_normalise(c), L, g.width, meta)


def mutate(g, rng, tries=40, **kw):
    """Valid mutated child of `g` (strength shrinks after failed attempts); None if all attempts fail."""
    for i in range(tries):
        child = mutate_genome(g, rng, strength=1.0 / (1 + 0.08 * i), **kw)
        tr = build(child)
        if tr is not None:
            return tr
    return None

"""track_multi.py - the same track maths as track.py / make_mapN_video.py, but as a class,
so several maps can live in one program (needed for multi-track training)."""
import json
import numpy as np
import scipy.io as sio
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline


def periodic_spline(pts, resample_dx=0.0):
    pts = pts.copy()
    pts[:, -1] = pts[:, 0]
    seg = np.sqrt(np.sum(np.diff(pts, axis=1) ** 2, axis=0))
    seg = np.append(seg, seg[0])
    x = cumulative_trapezoid(seg, initial=0.0)
    pp = CubicSpline(x, pts.T, bc_type="periodic")
    n = len(x) if resample_dx <= 0 else int(np.ceil(x[-1] / resample_dx))
    xn = np.linspace(0, x[-1], n)
    pn = pp(xn)
    pn[-1] = pn[0]
    return CubicSpline(xn, pn, bc_type="periodic")


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Track:
    def __init__(self, params_mat, finish, name="", start=None):
        m = sio.loadmat(params_mat)
        right = np.vstack([m["sr1"], m["sr2"]]).astype(float)
        left = np.vstack([m["sl1"], m["sl2"]]).astype(float)
        self.name = name
        self.start = start
        self.FINISH = np.asarray(finish, dtype=float)
        self.right_pp, self.left_pp = periodic_spline(right), periodic_spline(left)
        self.center_pp = periodic_spline(0.5 * (right + left))
        self.L = float(self.center_pp.x[-1])

        xs = np.arange(0.0, self.L, 1e-3)
        pts = self.center_pp(xs)
        self.x_off = float(xs[np.argmin(np.linalg.norm(pts - self.FINISH, axis=1))])
        s = (xs - self.x_off) % self.L
        order = np.argsort(s)
        self.s_dense, self.pts_dense = s[order], pts[order]

        d1, d2 = self.center_pp(xs, 1), self.center_pp(xs, 2)
        kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (d1[:, 0] ** 2 + d1[:, 1] ** 2) ** 1.5
        self.kappa_dense = kappa[order]
        self.kappa_max = float(np.abs(kappa).max())

        xr = np.linspace(0, self.right_pp.x[-1], 6000, endpoint=False)
        xl = np.linspace(0, self.left_pp.x[-1], 6000, endpoint=False)
        self.poly = np.vstack([self.right_pp(xr), self.left_pp(xl)[::-1]])

    def curvature(self, s5):
        return float(self.kappa_dense[int(round((s5 % self.L) / 1e-3)) % len(self.s_dense)])

    def frenet(self, p, yaw):
        i = np.argmin(np.sum((self.pts_dense - p) ** 2, axis=1))
        x = self.s_dense[i] + self.x_off
        cp = self.center_pp
        for _ in range(3):
            xm = x % self.L
            c, d1, d2 = cp(xm), cp(xm, 1), cp(xm, 2)
            e = p - c
            x -= (e @ d1) / (-(d1 @ d1) + e @ d2)
        xm = x % self.L
        c, d1 = cp(xm), cp(xm, 1)
        t = d1 / np.linalg.norm(d1)
        n = np.array([-t[1], t[0]])
        return (xm - self.x_off) % self.L, float((p - c) @ n), float(wrap(yaw - np.arctan2(t[1], t[0])))

    def inside(self, P):
        px, py = P[:, 0][:, None], P[:, 1][:, None]
        x1, y1 = self.poly[:, 0][None], self.poly[:, 1][None]
        x2, y2 = np.roll(self.poly[:, 0], -1)[None], np.roll(self.poly[:, 1], -1)[None]
        cond = (y1 > py) != (y2 > py)
        xint = (x2 - x1) * (py - y1) / np.where(y2 == y1, 1e-30, y2 - y1) + x1
        return (np.sum(cond & (px < xint), axis=1) % 2) == 1

    def pose_at(self, s, d=0.0):
        xm = (s + self.x_off) % self.L
        c, d1 = self.center_pp(xm), self.center_pp(xm, 1)
        t = d1 / np.linalg.norm(d1)
        n = np.array([-t[1], t[0]])
        p = c + d * n
        return float(p[0]), float(p[1]), float(np.arctan2(t[1], t[0]))


def load_track(params_mat, info_json=None, finish=None, name="", start=None):
    if finish is None:
        finish = json.load(open(info_json))["FINISH"]
    return Track(params_mat, finish, name, start)

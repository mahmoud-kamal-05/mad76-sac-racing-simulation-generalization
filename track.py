import numpy as np, scipy.io as sio
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline


def periodic_spline(pts, resample_dx=0.0):
    """Port of the repo's mbc_trackpi_spline.m (periodic case).
    pts: (2, N) array of x/y waypoints. Returns a spline x -> (px, py)."""
    pts = pts.copy()
    pts[:, -1] = pts[:, 0]                              # force a closed loop
    seg = np.sqrt(np.sum(np.diff(pts, axis=1) ** 2, axis=0))   # segment lengths
    seg = np.append(seg, seg[0])                        # MATLAB: diffx(end+1) = diffx(1)
    x = cumulative_trapezoid(seg, initial=0.0)          # MATLAB: cumtrapz -> parameter
    pp = CubicSpline(x, pts.T, bc_type="periodic")
    n = len(x) if resample_dx <= 0 else int(np.ceil(x[-1] / resample_dx))
    xn = np.linspace(0, x[-1], n)                       # resample uniformly, then refit
    pn = pp(xn)
    pn[-1] = pn[0]
    return CubicSpline(xn, pn, bc_type="periodic")


# ---- load the waypoints --------------------------------------------------------
m = sio.loadmat("data/t71_mad76_params.mat")
right = np.vstack([m["sr1"], m["sr2"]]).astype(float)
left = np.vstack([m["sl1"], m["sl2"]]).astype(float)

# ---- build the splines ----------------------------------------------------------
right_pp = periodic_spline(right)
left_pp = periodic_spline(left)
center_pp = periodic_spline(0.5 * (right + left))       # center = mean of the curbs
L = float(center_pp.x[-1])                              # center-line length [m]


# =============================== Step 3: Frenet frame ===============================
FINISH = np.array([0.466, 0.378])     # finish line used in the repo (driving direction +x)

# dense 1 mm table of the center line, for a fast coarse nearest-point search
_dx = 1e-3
_xs = np.arange(0.0, L, _dx)
_pts = center_pp(_xs)
x_off = _xs[np.argmin(np.linalg.norm(_pts - FINISH, axis=1))]   # spline parameter at the finish line
_s = (_xs - x_off) % L                                          # s5 = arc length from the finish line
_order = np.argsort(_s)
s_dense, pts_dense = _s[_order], _pts[_order]

# curvature of the center line (observation s1)
_d1, _d2 = center_pp(_xs, 1), center_pp(_xs, 2)
_kappa = (_d1[:, 0] * _d2[:, 1] - _d1[:, 1] * _d2[:, 0]) / (_d1[:, 0] ** 2 + _d1[:, 1] ** 2) ** 1.5
kappa_dense = _kappa[_order]
kappa_max = float(np.abs(_kappa).max())


def wrap(a):
    """wrap an angle to (-pi, pi]"""
    return (a + np.pi) % (2 * np.pi) - np.pi


def curvature(s5):
    return float(kappa_dense[int(round((s5 % L) / _dx)) % len(s_dense)])


def center_at(s5):
    """center-line point at longitudinal coordinate s5"""
    return center_pp((s5 + x_off) % L)


def frenet(p, yaw):
    """Project the rear-axle position p (2,) onto the center line.
    returns (s5, s3, s4):
      s5 = distance along the center line from the finish line [m]
      s3 = signed lateral offset [m], positive to the LEFT of the driving direction
      s4 = yaw angle minus center-line tangent angle [rad]"""
    i = np.argmin(np.sum((pts_dense - p) ** 2, axis=1))         # coarse nearest point
    x = s_dense[i] + x_off
    for _ in range(3):                                          # Newton: solve (p - c(x)).c'(x) = 0
        xm = x % L
        c, d1, d2 = center_pp(xm), center_pp(xm, 1), center_pp(xm, 2)
        e = p - c
        x -= (e @ d1) / (-(d1 @ d1) + e @ d2)
    xm = x % L
    c, d1 = center_pp(xm), center_pp(xm, 1)
    t = d1 / np.linalg.norm(d1)                                 # unit tangent
    n = np.array([-t[1], t[0]])                                 # unit LEFT normal
    return (xm - x_off) % L, float((p - c) @ n), float(wrap(yaw - np.arctan2(t[1], t[0])))


# =============================== Step 4: inside-track test ===============================
# Polygon: right curb forward, then left curb backward -> one closed outline of the driving surface
_xr = np.linspace(0, right_pp.x[-1], 1500)
_xl = np.linspace(0, left_pp.x[-1], 1500)
poly = np.vstack([right_pp(_xr), left_pp(_xl)[::-1]])          # (3000, 2)


def inside(P, chunk=500):
    """Ray-casting point-in-polygon test.
    P: (K, 2) points -> bool array (K,), True = on the track (between the curbs)."""
    P = np.atleast_2d(P)
    x1, y1 = poly[:, 0][None, :], poly[:, 1][None, :]
    x2, y2 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    out = []
    for i in range(0, len(P), chunk):                          # chunked to keep memory small
        px, py = P[i:i + chunk, 0][:, None], P[i:i + chunk, 1][:, None]
        crosses = (y1 > py) != (y2 > py)                       # edge straddles the horizontal ray
        xint = (x2 - x1) * (py - y1) / np.where(y2 == y1, 1e-30, y2 - y1) + x1
        out.append((np.sum(crosses & (px < xint), axis=1) % 2) == 1)   # odd crossings = inside
    return np.concatenate(out)

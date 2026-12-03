"""Opponent cars for curriculum stages 2 and 3.

The paper (Sec. V) says the opponents are driven by conventional PI and state-space controllers for speed and
path following and that they use the same vehicle dynamics as the ego car.  Here: same vehicle model (incl. the
100 ms actuation delay), pure-pursuit path following on a lane (reference given as a lateral offset from the
center line) and a P/feed-forward speed controller.  Everything about *how* the opponents move (speeds, lane
changes, start positions) is my assumption - the paper only describes it in words.
"""
import os
import numpy as np
import scipy.io as sio
import track as tk
import dynamics as dy

CAR_W, CAR_LEN, REAR_OH = 22e-3, 49e-3, 6e-3          # outline: from 6 mm behind to 43 mm ahead of the rear axle
LANES = ("ideal", "left", "right")
_DS = 0.002
_S = np.arange(0.0, tk.L, _DS)
_PROF = None


def _build_profiles(cache="data/lane_offsets.npz"):
    """lateral offset s3 of the three reference lines as a function of s5 (cached after the first run)"""
    if os.path.exists(cache):
        d = np.load(cache)
        if abs(float(d["L"]) - tk.L) < 1e-9 and all(k in d for k in LANES):
            return {k: d[k] for k in LANES}
    sopt = sio.loadmat("data/t71_mad76_sopt.mat")["sopt"].astype(float)
    paths = {"ideal": tk.periodic_spline(sopt, resample_dx=0.02),
             "right": tk.periodic_spline(0.75 * tk.right + 0.25 * tk.left),      # lane near the right curb
             "left": tk.periodic_spline(0.25 * tk.right + 0.75 * tk.left)}       # lane near the left curb
    prof = {}
    for name, pp in paths.items():
        P = pp(np.linspace(0, pp.x[-1], 3000, endpoint=False))
        s5 = np.empty(len(P)); s3 = np.empty(len(P))
        for i, p in enumerate(P):
            s5[i], s3[i], _ = tk.frenet(p, 0.0)
        o = np.argsort(s5)
        prof[name] = np.interp(_S, s5[o], s3[o], period=tk.L)
    try:
        np.savez(cache, L=tk.L, **prof)
    except OSError:
        pass
    return prof


def offset(lane, s5):
    """lateral offset [m] of a lane (positive = left of the center line) at longitudinal position s5"""
    global _PROF
    if _PROF is None:
        _PROF = _build_profiles()
    return float(np.interp(np.asarray(s5) % tk.L, _S, _PROF[lane], period=tk.L))


def corners(x):
    yaw = x[3]; t = np.array([np.cos(yaw), np.sin(yaw)]); n = np.array([-t[1], t[0]]); r = x[1:3]; hw = 0.5 * CAR_W
    a, b = -REAR_OH, CAR_LEN - REAR_OH
    return np.array([r + a * t + hw * n, r + b * t + hw * n, r + b * t - hw * n, r + a * t - hw * n])


def collide(xa, xb):
    """exact overlap test of the two car rectangles (separating axis theorem); x = [speed, x2, x3, yaw]"""
    if np.hypot(xa[1] - xb[1], xa[2] - xb[2]) > 0.1:
        return False
    ca, cb = corners(xa), corners(xb)
    for yaw in (xa[3], xb[3]):
        for ang in (yaw, yaw + 0.5 * np.pi):
            ax = np.array([np.cos(ang), np.sin(ang)])
            pa, pb = ca @ ax, cb @ ax
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


class Opponent:
    LD = 0.10          # look-ahead distance of the path-following controller [m]
    T_CHANGE = 1.0     # duration of a lane change [s]

    def __init__(self, rng):
        self.rng = rng

    def reset(self, s5, lane, v_ref, mode="follow", switching=True, yaw=0.0):
        """mode 'follow': drive on a lane at speed v_ref;  mode 'stand': stand still with orientation yaw"""
        self.mode, self.v_ref, self.switching = mode, float(v_ref), switching
        self.lane_from = self.lane_to = lane; self.w = 1.0
        self.t_next = float(self.rng.uniform(1.0, 3.0))
        c = tk.center_at(s5); d1 = tk.center_pp((s5 + tk.x_off) % tk.L, 1); t = d1 / np.linalg.norm(d1); n = np.array([-t[1], t[0]])
        pos = c + offset(lane, s5) * n
        if mode == "stand":
            self.x = np.array([0.0, pos[0], pos[1], yaw]); u = (0.0, 0.0)
        else:
            self.x = np.array([v_ref, pos[0], pos[1], float(np.arctan2(t[1], t[0]))])
            u = (min(v_ref / dy.k1 + dy.kd0, dy.U1), 0.0)            # inputs that keep this speed
        self.hist = [u] * dy.N_DELAY
        self.s5, self.s3, _ = tk.frenet(self.x[1:3], self.x[3])

    def _control(self):
        x = self.x; p = x[1:3]; yaw = x[3]; v = x[0]
        s5, s3, _ = tk.frenet(p, yaw); self.s5, self.s3 = s5, s3
        if self.switching:                                          # random lane changes
            self.t_next -= dy.Ts
            if self.w >= 1.0 and self.t_next <= 0.0:
                self.lane_from = self.lane_to
                self.lane_to = LANES[int(self.rng.integers(len(LANES)))]
                self.w = 0.0; self.t_next = float(self.rng.uniform(1.0, 3.0))
        self.w = min(1.0, self.w + dy.Ts / self.T_CHANGE)
        st = s5 + self.LD
        e = (1.0 - self.w) * offset(self.lane_from, st) + self.w * offset(self.lane_to, st)
        d1 = tk.center_pp((st + tk.x_off) % tk.L, 1); t = d1 / np.linalg.norm(d1); n = np.array([-t[1], t[0]])
        d = tk.center_at(st) + e * n - p
        alpha = tk.wrap(np.arctan2(d[1], d[0]) - yaw)
        delta = np.arctan2(2.0 * dy.l * np.sin(alpha), np.linalg.norm(d))
        u2 = float(np.clip(delta / dy.k2, -dy.U2, dy.U2))
        d0 = dy.kd0 + dy.kd1 * abs(0.15 * u2)
        u1 = float(np.clip(self.v_ref / dy.k1 + d0 + 2.0 * (self.v_ref - v), 0.0, dy.U1))
        return (u1, u2)

    def step(self):
        u = (0.0, 0.0) if self.mode == "stand" else self._control()
        u1d, u2d = self.hist[0]
        self.x = dy.integrate(self.x, u1d, u2d)
        self.hist = self.hist[1:] + [u]

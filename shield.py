"""shield.py - rule-based safety filter on top of the learned policy.
It only limits the throttle (never steers) and only uses what the agent can sense:
opponents 0 < ds < R_SENSE ahead along the track."""
import numpy as np
import dynamics as dy
from env_gen2 import R_SENSE


class Shield:
    def __init__(self, headway=0.5, gap=0.10, lat=0.035, horizon=0.5):
        self.headway, self.gap, self.lat, self.horizon = headway, gap, lat, horizon
        self.a_tab = np.linspace(-1.0, 1.0, 401)
        self.u_tab = np.array([float(dy.scale_action(np.array([g, 0.0], np.float32))[0]) for g in self.a_tab])
        self.n_on = 0

    def _a1_for(self, u1):
        return float(self.a_tab[int(np.argmin(np.abs(self.u_tab - u1)))])

    def filter(self, env, action):
        a = np.array(action, np.float32).reshape(2).copy()
        tk, v = env.tk, float(env.x[0])
        s5e, s3e, s4e = tk.frenet(env.x[1:3], env.x[3])
        vcap = np.inf
        for op in env.opps:
            s5o, s3o, s4o = tk.frenet(op.x[1:3], op.x[3])
            ds = (s5o - s5e + tk.L / 2) % tk.L - tk.L / 2
            if not (0.0 < ds < R_SENSE):
                continue
            lat_now = s3o - s3e
            lat_pred = lat_now + (float(op.x[0]) * np.sin(s4o) - v * np.sin(s4e)) * self.horizon
            crossing = np.sign(lat_now) != np.sign(lat_pred)
            if min(abs(lat_now), abs(lat_pred)) > self.lat and not crossing:
                continue                      # opponent stays in another lane
            vo = max(0.0, float(op.x[0]) * np.cos(s4o))
            vcap = min(vcap, max(0.0, vo + (ds - self.gap) / self.headway))
        if v > vcap:
            a1 = -1.0 if v - vcap > 0.05 else self._a1_for(
                float(np.clip(vcap / dy.k1 + dy.kd0 + 2.0 * (vcap - v), 0.0, dy.U1)))
            if a1 < a[0]:
                a[0] = a1; self.n_on += 1
        return a

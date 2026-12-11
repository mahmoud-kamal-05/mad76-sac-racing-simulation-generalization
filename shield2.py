"""shield2.py - safety filter, version 2: the throttle rule of shield.py plus evasive steering.
It uses only what the agent can sense (opponents 0 < ds < R_SENSE ahead) and never the opponent's intended lane.
When an opponent ahead is in the path and the time to contact drops below t_act, the steering command of the
actor is corrected towards a lateral position at least `clear` away from the opponent, on the side with room."""
import numpy as np
from env_gen2 import R_SENSE
from shield import Shield


class Shield2(Shield):
    def __init__(self, headway=0.3, lat=0.055, k_lat=8.0, t_act=0.8, clear=0.07, s3_max=0.06, k_head=2.5, max_yaw=0.35):
        super().__init__(headway=headway, lat=lat)
        self.k_lat, self.t_act, self.clear, self.s3_max, self.k_head, self.max_yaw = k_lat, t_act, clear, s3_max, k_head, max_yaw
        self.n_steer = 0

    def _target(self, s3o, s3e):
        d = s3e - s3o
        side = np.sign(d) if abs(d) > 0.005 else (-np.sign(s3o) if abs(s3o) > 0.01 else 1.0)
        for sd in (side, -side):
            t = float(np.clip(s3o + sd * self.clear, -self.s3_max, self.s3_max))
            if abs(t - s3o) >= 0.045:
                return t
        return None

    def filter(self, env, action):
        a = super().filter(env, action)                       # throttle part (version 1)
        tk, v = env.tk, float(env.x[0])
        s5e, s3e, s4e = tk.frenet(env.x[1:3], env.x[3])
        ve = v * np.cos(s4e); best = None
        for op in env.opps:
            s5o, s3o, s4o = tk.frenet(op.x[1:3], op.x[3])
            ds = (s5o - s5e + tk.L / 2) % tk.L - tk.L / 2
            if not (0.0 < ds < R_SENSE) or abs(s3o - s3e) >= self.clear:
                continue
            vrel = ve - max(0.0, float(op.x[0]) * np.cos(s4o))
            if vrel <= 1e-6:
                continue
            ttc = max(0.0, ds - 0.05) / vrel
            if ttc < self.t_act and (best is None or ttc < best[0]):
                best = (ttc, s3o)
        if best is not None:
            t = self._target(best[1], s3e)
            if t is not None:
                yaw_des = float(np.clip(self.k_lat * (t - s3e), -self.max_yaw, self.max_yaw))
                a[1] = float(np.clip(a[1] + self.k_head * (yaw_des - s4e), -1.0, 1.0))
                self.n_steer += 1
        return a

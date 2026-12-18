"""shield5.py - safety filter, version 5: filter 2 that does not wait behind a stationary car.
Filter 2 lowers the throttle for an opponent in the path and steers around it only while the ego car is faster than
the opponent. Behind a stationary car this ends in a deadlock: the throttle rule stops the car 0.10 m behind it, the
relative speed becomes zero, so the evasive steering never starts and the drive runs out of time.
Version 5 treats opponents slower than v_stat (stationary ones) separately: they are left out of the throttle rule
and the time-to-contact test; while such a car is in the path ahead, the steering is always corrected towards a
lateral position `clear` away from it (side with room, as in filter 2), and the speed is limited to v_pass, so the
car keeps moving and drives around it. All other opponents are handled exactly as in filter 2.
It uses only what the agent can sense (opponents 0 < ds < R_SENSE ahead)."""
import numpy as np
import dynamics as dy
from env_gen2 import R_SENSE
from shield2 import Shield2


class _View:                                   # the environment as seen by filter 2, without the stationary cars
    def __init__(self, env, opps): self.tk, self.x, self.opps = env.tk, env.x, opps


class Shield5(Shield2):
    def __init__(self, v_stat=0.02, v_pass=0.15, k_pass=6.0, yaw_pass=0.6, side_ok=0.05, **kw):
        super().__init__(**kw)
        self.v_stat, self.v_pass, self.k_pass, self.yaw_pass, self.side_ok = v_stat, v_pass, k_pass, yaw_pass, side_ok
        self.n_pass = 0

    def filter(self, env, action):
        moving = [op for op in env.opps if float(op.x[0]) >= self.v_stat]
        a = super().filter(_View(env, moving), action)          # filter 2 for the moving opponents
        tk, v = env.tk, float(env.x[0])
        s5e, s3e, s4e = tk.frenet(env.x[1:3], env.x[3])
        best = None
        for op in env.opps:
            if float(op.x[0]) >= self.v_stat:
                continue
            s5o, s3o, s4o = tk.frenet(op.x[1:3], op.x[3])
            ds = (s5o - s5e + tk.L / 2) % tk.L - tk.L / 2
            if 0.0 < ds < R_SENSE and abs(s3o - s3e) < self.clear and (best is None or ds < best[0]):
                best = (ds, s3o)
        if best is not None:
            ds, s3o = best
            t = self._target(s3o, s3e)
            if t is not None:                                     # firm steering towards the passing line
                yaw_des = float(np.clip(self.k_lat * (t - s3e), -self.yaw_pass, self.yaw_pass))
                a[1] = float(np.clip(action[1] + self.k_pass * (yaw_des - s4e), -1.0, 1.0))
            # keep moving: v_pass once the car is beside the stationary one, slower while it is still in line with it
            vlim = self.v_pass if abs(s3e - s3o) >= self.side_ok else min(self.v_pass, max(0.05, (ds - 0.10) / 0.6))
            if v > vlim:
                a1 = -1.0 if v - vlim > 0.05 else self._a1_for(float(np.clip(vlim / dy.k1 + dy.kd0, 0.0, dy.U1)))
                a[0] = min(a[0], a1)
            self.n_pass += 1
        return a

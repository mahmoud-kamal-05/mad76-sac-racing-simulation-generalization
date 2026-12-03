import numpy as np
import gymnasium as gym
from gymnasium import spaces

import track as tk
import dynamics as dy

# ---- choices NOT given in the paper (documented assumptions) -------------------------
V_NORM = 0.68              # speed -> +-1 [m/s]; from repo Motion.c (gain 1/0.68)
LAT_NORM = 0.230            # lateral -> +-1 [m]; from repo Motion.c (gain 1/0.23)
YAW_NORM = np.pi          # yaw deviation mapped to +-1 [rad]
MAX_STEPS = 200             # episode length (my hypothesis, not in paper)
START = (0.460, 0.350, 0.0)   # starting grid of car 0 (d71_data.m): x, y, yaw
CAR_W = 22e-3             # car width [m]


class MAD76Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_steps=MAX_STEPS):
        super().__init__()
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(19,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.max_steps = max_steps

    # ---- Table II observation ----------------------------------------------------------
    def _obs(self):
        s5, s3, s4 = tk.frenet(self.x[1:3], self.x[3])
        self.s5, self.s3 = s5, s3
        o = np.empty(19, dtype=np.float32)
        o[0] = tk.curvature(s5) / tk.kappa_max          # s1 curvature at s5
        o[1] = self.x[0] / V_NORM                       # s2 ego speed
        o[2] = s3 / LAT_NORM                            # s3 lateral Frenet coordinate
        o[3] = s4 / YAW_NORM                            # s4 yaw deviation
        o[4] = 2.0 * s5 / tk.L - 1.0                    # s5 longitudinal Frenet coordinate
        o[5:13] = (1, 0, 0, 1, 1, 0, 0, 1)              # s6..s13 opponents: "no opponent" defaults
        o[13:19] = np.concatenate([self.hist[1], self.hist[2], self.hist[3]])  # a(t-3), a(t-2), a(t-1)
        return np.clip(o, -1.0, 1.0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.x = np.array([0.0, START[0], START[1], START[2]])
        self.hist = [dy.IDLE.astype(np.float32).copy() for _ in range(dy.N_DELAY)]  # a(t-4) ... a(t-1)
        self.n = 0
        obs = self._obs()
        self.s5_prev = self.s5
        return obs, {}

    def _car_points(self):
        """rear-axle center + 4 wheels: [rear axle, rear L, rear R, front L, front R]"""
        yaw = self.x[3]
        t = np.array([np.cos(yaw), np.sin(yaw)]); n = np.array([-t[1], t[0]])
        r = self.x[1:3]; hw = 0.5 * CAR_W
        return np.array([r, r + hw * n, r - hw * n, r + dy.l * t + hw * n, r + dy.l * t - hw * n])

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        u1, u2 = dy.scale_action(self.hist[0])          # a(t-4) reaches the car now (100 ms delay)
        self.x = dy.integrate(self.x, u1, u2)
        self.hist = self.hist[1:] + [a]                 # a(t) enters the delay line
        self.n += 1
        obs = self._obs()

        # progress speed ds5/dt, with wrap-around at the finish line
        ds = (self.s5 - self.s5_prev + tk.L / 2) % tk.L - tk.L / 2
        self.s5_prev = self.s5

        ins = tk.inside(self._car_points())
        reward = -2.0 if not ins[0] else ds / dy.Ts     # Eq. (7)
        terminated = not bool(ins[1:].any())            # all four wheels outside
        truncated = self.n >= self.max_steps
        return obs, float(reward), terminated, truncated, {"s5": self.s5, "s3": self.s3, "speed": float(self.x[0])}

"""env_gen.py - env.py (Stage 1, solo) for generalisation experiments.
Differences to env.py: several tracks (random per reset), use_s5=False makes s5 a constant 0,
curvature divided by a FIXED reference kappa_ref, random start position on the track."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import dynamics as dy
from env import V_NORM, LAT_NORM, YAW_NORM, MAX_STEPS, CAR_W


class MAD76GenEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, tracks, kappa_ref, use_s5=False, random_start=True, max_steps=MAX_STEPS):
        super().__init__()
        self.tracks = list(tracks)
        self.kappa_ref = float(kappa_ref)
        self.use_s5 = use_s5
        self.random_start = random_start
        self.max_steps = max_steps
        self.tk = self.tracks[0]
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(19,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def _obs(self):
        tk = self.tk
        s5, s3, s4 = tk.frenet(self.x[1:3], self.x[3])
        self.s5, self.s3 = s5, s3
        o = np.empty(19, dtype=np.float32)
        o[0] = tk.curvature(s5) / self.kappa_ref
        o[1] = self.x[0] / V_NORM
        o[2] = s3 / LAT_NORM
        o[3] = s4 / YAW_NORM
        o[4] = (2.0 * s5 / tk.L - 1.0) if self.use_s5 else 0.0
        o[5:13] = (1, 0, 0, 1, 1, 0, 0, 1)
        o[13:19] = np.concatenate([self.hist[1], self.hist[2], self.hist[3]])
        return np.clip(o, -1.0, 1.0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.tk = options.get("track") or self.tracks[int(self.np_random.integers(len(self.tracks)))]
        s0 = options.get("s0")
        if s0 is None and self.random_start:
            s0 = float(self.np_random.uniform(0.0, self.tk.L))
        if s0 is None:
            x0, y0, yaw0 = self.tk.start if self.tk.start is not None else self.tk.pose_at(0.0)
        else:
            rnd = self.random_start and "s0" not in options
            d = float(self.np_random.uniform(-0.02, 0.02)) if rnd else 0.0
            dyaw = float(self.np_random.uniform(-0.15, 0.15)) if rnd else 0.0
            x0, y0, yaw0 = self.tk.pose_at(s0, d)
            yaw0 += dyaw
        self.x = np.array([0.0, x0, y0, yaw0])
        self.hist = [dy.IDLE.astype(np.float32).copy() for _ in range(dy.N_DELAY)]
        self.n = 0
        obs = self._obs()
        self.s5_prev = self.s5
        return obs, {"track": self.tk.name}

    def _car_points(self):
        yaw = self.x[3]
        t = np.array([np.cos(yaw), np.sin(yaw)])
        n = np.array([-t[1], t[0]])
        r = self.x[1:3]
        hw = 0.5 * CAR_W
        return np.array([r, r + hw * n, r - hw * n, r + dy.l * t + hw * n, r + dy.l * t - hw * n])

    def step(self, action):
        tk = self.tk
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        u1, u2 = dy.scale_action(self.hist[0])
        self.x = dy.integrate(self.x, u1, u2)
        self.hist = self.hist[1:] + [a]
        self.n += 1
        obs = self._obs()
        ds = (self.s5 - self.s5_prev + tk.L / 2) % tk.L - tk.L / 2
        self.s5_prev = self.s5
        ins = tk.inside(self._car_points())
        reward = -2.0 if not ins[0] else ds / dy.Ts
        terminated = not bool(ins[1:].any())
        truncated = self.n >= self.max_steps
        return obs, float(reward), terminated, truncated, {
            "s5": self.s5, "s3": self.s3, "speed": float(self.x[0]), "track": tk.name,
            "rear_outside": not bool(ins[0])}

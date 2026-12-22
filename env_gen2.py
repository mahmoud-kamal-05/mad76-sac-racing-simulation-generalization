"""env_gen2.py - Stage-2 (one opponent) on several maps. env_gen.py + opponents of env2.py/opponents.py, track-independent.
Lanes are fixed lateral offsets from the CENTRE line (the other maps have no optimal-line file)."""
import numpy as np
from gymnasium import spaces
import dynamics as dy
from env_gen import MAD76GenEnv
from env import V_NORM, LAT_NORM, YAW_NORM
from track_multi import wrap
from opponents import collide

R_SENSE, BEHIND = 0.30, 0.05
FREE_BEHIND = 0.60   # Stage 3: free distance kept behind the ego car at the start [m]
# attempt 6 (wide=True): 10 extra inputs appended to the 19 above, the original 19 stay unchanged
R_WIDE, BEHIND_WIDE, VLAT_NORM = 0.50, 0.15, 0.20
OBS_DIM, OBS_DIM_WIDE = 19, 29
OFF = {"ideal": 0.0, "left": 0.045, "right": -0.045}
# history of observations (recipe step 3): the observation is the current one followed by the HISTORY-1 previous ones.
# Set by agent_io.load_agent from the input size of the actor, or by train_gen2 --history. 1 = unchanged.
HISTORY = 1
LANES = tuple(OFF)


class OppG:
    LD, T_CHANGE = 0.10, 1.0

    def __init__(self, rng):
        self.rng = rng

    def reset(self, tk, s5, lane, v_ref, mode="follow", switching=True, yaw=0.0):
        self.tk, self.mode, self.v_ref, self.switching = tk, mode, float(v_ref), switching
        self.lane_from = self.lane_to = lane; self.w = 1.0
        self.t_next = float(self.rng.uniform(*getattr(self, "tch", (1.0, 3.0))))
        x0, y0, yaw0 = tk.pose_at(s5, OFF[lane])
        if mode == "stand":
            self.x = np.array([0.0, x0, y0, yaw]); u = (0.0, 0.0)
        else:
            self.x = np.array([v_ref, x0, y0, yaw0]); u = (min(v_ref / dy.k1 + dy.kd0, dy.U1), 0.0)
        self.hist = [u] * dy.N_DELAY

    def _control(self):
        tk = self.tk; x = self.x; p = x[1:3]; yaw = x[3]; v = x[0]
        s5, _, _ = tk.frenet(p, yaw)
        if self.switching:
            self.t_next -= dy.Ts
            if self.w >= 1.0 and self.t_next <= 0.0:
                self.lane_from = self.lane_to
                self.lane_to = LANES[int(self.rng.integers(len(LANES)))]
                self.w = 0.0; self.t_next = float(self.rng.uniform(*getattr(self, "tch", (1.0, 3.0))))
        self.w = min(1.0, self.w + dy.Ts / self.T_CHANGE)
        vt = self.v_ref
        pb = getattr(self, "brake", 0.0)                  # final recipe (training only): sudden braking of an opponent
        if pb > 0:
            if getattr(self, "t_brake", 0.0) > 0.0:
                self.t_brake -= dy.Ts; vt = self.v_ref * self.f_brake
            elif self.rng.random() < pb * dy.Ts:          # pb braking events per second on average
                self.t_brake = float(self.rng.uniform(0.5, 1.0)); self.f_brake = float(self.rng.uniform(0.0, 0.5))
        e = (1.0 - self.w) * OFF[self.lane_from] + self.w * OFF[self.lane_to]
        tx, ty, _ = tk.pose_at(s5 + self.LD, e)
        d = np.array([tx, ty]) - p
        alpha = wrap(np.arctan2(d[1], d[0]) - yaw)
        delta = np.arctan2(2.0 * dy.l * np.sin(alpha), np.linalg.norm(d))
        u2 = float(np.clip(delta / dy.k2, -dy.U2, dy.U2))
        d0 = dy.kd0 + dy.kd1 * abs(0.15 * u2)
        u1 = float(np.clip(vt / dy.k1 + d0 + 2.0 * (vt - v), 0.0, dy.U1))
        return (u1, u2)

    def step(self):
        u = (0.0, 0.0) if self.mode == "stand" else self._control()
        u1d, u2d = self.hist[0]
        self.x = dy.integrate(self.x, u1d, u2d)
        self.hist = self.hist[1:] + [u]


class MAD76GenEnvOpp(MAD76GenEnv):
    def __init__(self, tracks, kappa_ref, use_s5=False, random_start=True, max_steps=200,
                 n_opp=1, p_hard=0.3, v_range=(0.15, 0.40), near_prob=0.0,
                 stand_frac=0.5, close_pen=0.0, close_T=0.6, close_lat=0.035, close_d0=0.10, wide=False,
                 history=None, coll_grade=0.0, lane_change=(1.0, 3.0), scen=0.0,
                 fault_pen=0.0, pass_bonus=0.0, opp_brake=0.0):
        super().__init__(tracks, kappa_ref, use_s5=use_s5, random_start=random_start, max_steps=max_steps)
        self.wide = wide
        # recipe steps 2-4 (training only; the defaults keep the earlier behaviour and random draws unchanged):
        # coll_grade: collision penalty 0.5 + coll_grade * (ego speed / 0.45 m/s, at most 1) instead of 1.0
        # lane_change: range of the time between two lane changes of an opponent [s]
        # scen: probability that the first opponent is placed in the ego car's lane, close ahead, stationary or slow
        self.history = int(HISTORY if history is None else history)
        self.coll_grade, self.lane_change, self.scen = float(coll_grade), tuple(lane_change), float(scen)
        # final recipe (training only; 0 = unchanged): collision penalty in the manner of GT Sophy - a small one for
        # every collision (0.3) and an extra one of up to fault_pen (times ego speed / 0.45 m/s) when the ego car is
        # at fault (the opponent's reference point is ahead of the ego car's: rear-ending or side contact while
        # overtaking); a bonus pass_bonus for every opponent passed; opponents brake suddenly opp_brake times per second
        self.fault_pen, self.pass_bonus, self.opp_brake = float(fault_pen), float(pass_bonus), float(opp_brake)
        base = OBS_DIM_WIDE if wide else OBS_DIM
        if wide or self.history > 1:
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(base * self.history,), dtype=np.float32)
        self.n_opp, self.p_hard, self.v_range = n_opp, p_hard, v_range
        self.near_prob = near_prob
        # share of standing opponents among the hard ones (0.5 = original behaviour, same random draws)
        self.stand_frac = stand_frac
        # optional training-only penalty for closing in on an opponent in the own lane (0 = off)
        self.close_pen, self.close_T, self.close_lat, self.close_d0 = close_pen, close_T, close_lat, close_d0
        self.opps = []

    def _place(self, o, s5):
        rng, tk = self.np_random, self.tk
        lane = LANES[int(rng.integers(len(LANES)))]
        if rng.random() < self.p_hard:
            if rng.random() < self.stand_frac:
                o.reset(tk, s5, lane, 0.0, mode="stand", switching=False, yaw=float(rng.uniform(-np.pi, np.pi)))
            else:
                o.reset(tk, s5, lane, float(rng.uniform(0.03, 0.12)), mode="follow", switching=True)
        else:
            o.reset(tk, s5, lane, float(rng.uniform(*self.v_range)), mode="follow", switching=True)

    def reset(self, seed=None, options=None):
        self.opps = []
        obs, info = super().reset(seed=seed, options=options)
        rng, L = self.np_random, self.tk.L
        hi = min(1.2, 0.5 * L)
        ahead = float(rng.uniform(0.25, min(0.6, hi))) if (self.near_prob > 0 and rng.random() < self.near_prob) else float(rng.uniform(0.25, hi))
        if self.n_opp <= 1:                     # one opponent: unchanged (same random draws as in Stage 2)
            for _ in range(self.n_opp):
                o = OppG(rng); o.tch = self.lane_change; self._place(o, (self.s5 + ahead) % L); self.opps.append(o)
                ahead += float(rng.uniform(0.3, 0.5))
            self._scenario(); self._init_rel()
            return self._stack0(self._obs()), info
        # several opponents (Stage 3): gaps of 0.3-0.5 m between them; on a short track the positions are compressed
        # so that the last opponent stays at least FREE_BEHIND ahead of the ego car's start (no car on top of the ego car)
        pos = [ahead]
        for _ in range(self.n_opp - 1):
            pos.append(pos[-1] + float(rng.uniform(0.3, 0.5)))
        top = L - FREE_BEHIND
        if pos[-1] > top:
            pos = [0.25 + (p - pos[0]) * (top - 0.25) / max(pos[-1] - pos[0], 1e-9) for p in pos]
        for p in pos:
            o = OppG(rng); o.tch = self.lane_change; self._place(o, (self.s5 + p) % L); self.opps.append(o)
        self._scenario(); self._init_rel()
        return self._stack0(self._obs()), info

    def _rel(self):
        tk = self.tk
        return [((tk.frenet(op.x[1:3], op.x[3])[0] - self.s5 + tk.L / 2) % tk.L - tk.L / 2) for op in self.opps]

    def _init_rel(self):
        for o in self.opps:
            o.brake = self.opp_brake
        self._ds_prev = self._rel() if self.pass_bonus > 0 else None

    def _scenario(self):
        """recipe step 2: with probability scen, the first opponent stands or crawls in the ego car's lane 0.25-0.6 m ahead"""
        if self.scen <= 0 or not self.opps or self.np_random.random() >= self.scen:
            return
        rng, tk = self.np_random, self.tk
        lane = min(OFF, key=lambda k: abs(OFF[k] - self.s3)); s5 = (self.s5 + float(rng.uniform(0.25, 0.6))) % tk.L
        o = self.opps[0]
        if rng.random() < 0.6:
            o.reset(tk, s5, lane, 0.0, mode="stand", switching=False, yaw=float(tk.pose_at(s5, OFF[lane])[2]))
        else:
            o.reset(tk, s5, lane, float(rng.uniform(0.03, 0.12)), mode="follow", switching=True)

    def _stack0(self, o):
        if self.history <= 1:
            return o
        self._hq = [o] * self.history
        return np.concatenate(self._hq)

    def _stack(self, o):
        if self.history <= 1:
            return o
        self._hq = [o] + self._hq[:-1]
        return np.concatenate(self._hq)

    def _obs(self):
        o = super()._obs()
        if self.wide:
            return np.concatenate([self._obs_opp(o), self._obs_wide(o)])
        return self._obs_opp(o)

    def _obs_wide(self, o):
        """10 extra inputs: the two opponents closest to the ego car (by |ds|) between 0.15 m behind and 0.50 m ahead,
        each (ds, lateral offset, relative heading, speed, relative lateral speed). Empty slot: (1, 0, 0, 1, 0)."""
        ex = np.array([1, 0, 0, 1, 0] * 2, np.float32)
        if not self.opps:
            return ex
        tk, s4e = self.tk, float(o[3]) * YAW_NORM; vle = float(self.x[0]) * np.sin(s4e); rel = []
        for op in self.opps:
            s5o, s3o, s4o = tk.frenet(op.x[1:3], op.x[3])
            ds = (s5o - self.s5 + tk.L / 2) % tk.L - tk.L / 2
            if -BEHIND_WIDE <= ds < R_WIDE:
                rel.append((ds, (s3o - self.s3) / LAT_NORM, wrap(s4o - s4e) / YAW_NORM, op.x[0] / V_NORM,
                            (float(op.x[0]) * np.sin(s4o) - vle) / VLAT_NORM))
        rel.sort(key=lambda r: abs(r[0]))
        for i, r in enumerate(rel[:2]):
            ex[5 * i:5 * i + 5] = (r[0] / R_WIDE,) + r[1:]
        return np.clip(ex, -1.0, 1.0)

    def _obs_opp(self, o):
        if not self.opps:
            return o
        tk, s4e = self.tk, float(o[3]) * YAW_NORM
        rel = []
        for op in self.opps:
            s5o, s3o, s4o = tk.frenet(op.x[1:3], op.x[3])
            ds = (s5o - self.s5 + tk.L / 2) % tk.L - tk.L / 2
            if -BEHIND <= ds < R_SENSE:
                rel.append((ds, (s3o - self.s3) / LAT_NORM, wrap(s4o - s4e) / YAW_NORM, op.x[0] / V_NORM))
        rel.sort(key=lambda r: r[0])
        slots = np.array([1, 0, 0, 1, 1, 0, 0, 1], np.float32)
        for i, r in enumerate(rel[:2]):
            slots[4 * i:4 * i + 4] = (r[0] / R_SENSE, r[1], r[2], r[3])
        o[5:13] = np.clip(slots, -1.0, 1.0)
        return o

    def _closing_penalty(self):
        """0 .. close_pen: grows as the time to contact with an opponent ahead in the own lane drops below close_T."""
        tk = self.tk; s5e, s3e, s4e = tk.frenet(self.x[1:3], self.x[3]); ve = float(self.x[0]) * np.cos(s4e); pen = 0.0
        for op in self.opps:
            s5o, s3o, s4o = tk.frenet(op.x[1:3], op.x[3])
            ds = (s5o - s5e + tk.L / 2) % tk.L - tk.L / 2
            if not (0.0 < ds < R_SENSE) or abs(s3o - s3e) > self.close_lat:
                continue
            vrel = ve - max(0.0, float(op.x[0]) * np.cos(s4o))
            if vrel <= 1e-6:
                continue
            ttc = max(0.0, ds - self.close_d0) / vrel
            if ttc < self.close_T:
                pen = max(pen, self.close_pen * (1.0 - ttc / self.close_T))
        return pen

    def step(self, action):
        tk = self.tk
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        import dynamics as _dy
        u1, u2 = _dy.scale_action(self.hist[0])
        self.x = _dy.integrate(self.x, u1, u2)
        self.hist = self.hist[1:] + [a]
        self.n += 1
        for op in self.opps:
            op.step()
        obs = self._stack(self._obs())
        ds = (self.s5 - self.s5_prev + tk.L / 2) % tk.L - tk.L / 2
        self.s5_prev = self.s5
        ins = tk.inside(self._car_points())
        col = any(collide(self.x, op.x) for op in self.opps)
        if col and self.fault_pen > 0:
            fault = False
            for op in self.opps:
                if collide(self.x, op.x):
                    dso = (tk.frenet(op.x[1:3], op.x[3])[0] - self.s5 + tk.L / 2) % tk.L - tk.L / 2
                    fault |= dso > 0.0
            reward, term = -(0.3 + (self.fault_pen * min(1.0, float(self.x[0]) / 0.45) if fault else 0.0)), True
        elif col:
            reward, term = (-1.0 if self.coll_grade <= 0 else -(0.5 + self.coll_grade * min(1.0, float(self.x[0]) / 0.45))), True
        else:
            reward = -2.0 if not ins[0] else ds / _dy.Ts
            term = not bool(ins[1:].any())
        pen = self._closing_penalty() if (self.close_pen > 0 and not col) else 0.0
        reward -= pen
        if self.pass_bonus > 0 and self._ds_prev is not None:
            d_now = self._rel()
            if not col:   # an opponent that was ahead (within 0.30 m) is now behind (within 0.30 m): passed
                reward += self.pass_bonus * sum(1 for d0, d1 in zip(self._ds_prev, d_now) if 0.0 <= d0 < 0.3 and -0.3 < d1 < 0.0)
            self._ds_prev = d_now
        trunc = self.n >= self.max_steps
        return obs, float(reward), term, trunc, {"s5": self.s5, "s3": self.s3, "speed": float(self.x[0]),
                                                  "track": tk.name, "collision": bool(col), "rear_outside": not bool(ins[0]), "close_pen": float(pen)}

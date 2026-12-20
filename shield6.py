"""shield6.py - safety filter, version 6: predictive safety filter (filter 5 + a backup check).

Filter 6 first applies filter 5 (filter 2 for moving opponents, driving around stationary ones). The resulting action
is then accepted only if a safe way out still exists after it: in the vehicle model (with the actuation delay, i.e.
the actions already sent act first), the car drives `horizon` steps with the action and then `backup` steps with the
backup manoeuvre (motor off, steering held). If during this whole prediction the rear and the front axle stay on the
road and the car does not touch any predicted opponent, the action is applied. Otherwise the filter tries corrected
actions (more or less steering, less motor) in order of increasing change and applies the first one that passes; if
none passes, it applies the one whose prediction stays safe longest. This follows the idea of predictive safety
filters [Wabersich and Zeilinger; Tearle et al. for racing]: an input is only accepted if a safe backup remains.

Opponent prediction (only from what the car can sense: opponents within R_SENSE ahead or BEHIND behind, as for the
observation): an opponent keeps its speed and follows the road at its current lateral offset. With lanes="all" the
filter also considers that it may change to each of the three lanes (lateral offsets 0, +-0.045 m, part of the map)
within 1.0 s, the duration of an opponent lane change, and requires the action to be safe for every one of them.
Stationary opponents (speed < v_stat) stay where they are."""
import numpy as np
import dynamics as dy
from opponents import collide
from env_gen2 import R_SENSE, BEHIND, OFF
from shield5 import Shield5
from shield3 import STEER, MOTOR

BACKUP_MOTOR = -1.0      # lowest motor command: motor off, the car rolls out (about 0.05 m from 0.45 m/s)


class Shield6(Shield5):
    def __init__(self, horizon=4, backup=12, lanes="own", check_every=2, sense_wide=False, **kw):
        super().__init__(**kw)
        # step 1b: the filter (not the actor) watches the opponents 0.50 m ahead and 0.15 m behind (range of attempt 6)
        # (opponents up to 0.10 m beyond the range are included, as in filter 6)
        self.ahead, self.behind = ((0.50, 0.15) if sense_wide else (R_SENSE, BEHIND))
        self.ahead, self.behind = self.ahead + 0.10, self.behind + 0.10
        self.horizon, self.backup, self.lanes, self.check_every = int(horizon), int(backup), lanes, int(check_every)
        self.cands = sorted(((ds, dm) for ds in STEER for dm in MOTOR if (ds, dm) != (0.0, 0.0)),
                            key=lambda c: abs(c[0]) + 0.5 * abs(c[1]))
        self.n_pred = 0                                  # steps in which the predictive check changed the action

    @staticmethod
    def _points(x):
        t = np.array([np.cos(x[3]), np.sin(x[3])]); r = x[1:3]
        return np.array([r, r + dy.l * t])

    def _predict_opps(self, env, n_steps):
        """per sensed opponent: list of hypotheses, each a list of states [v, x, y, yaw] for k = 1..n_steps"""
        tk = env.tk
        s5e, _, _ = tk.frenet(env.x[1:3], env.x[3])
        out = []
        for op in env.opps:
            v = max(0.0, float(op.x[0]))
            s5o, s3o, _ = tk.frenet(op.x[1:3], op.x[3])
            ds = (s5o - s5e + tk.L / 2) % tk.L - tk.L / 2
            if not (-self.behind < ds < self.ahead):             # only opponents near the sensing range of the filter
                continue
            if v < self.v_stat:
                out.append([[op.x.copy()] * n_steps]); continue
            targets = [s3o] + ([OFF[k] for k in OFF] if self.lanes == "all" else [])
            hyps = []
            for e1 in targets:
                traj = []
                for k in range(1, n_steps + 1):
                    t = k * dy.Ts; w = min(1.0, t / 1.0)
                    px, py, yaw = tk.pose_at(s5o + v * t, (1 - w) * s3o + w * e1)
                    traj.append(np.array([v, px, py, yaw]))
                hyps.append(traj)
            out.append(hyps)
        return out

    def _steps_safe(self, env, a, opp_pred):
        x, h = env.x.copy(), [np.asarray(q, np.float32) for q in env.hist]
        ab = np.array([BACKUP_MOTOR, a[1]], np.float32)
        n = self.horizon + self.backup
        for k in range(1, n + 1):
            u1, u2 = dy.scale_action(h[0]); x = dy.integrate(x, u1, u2)
            h = h[1:] + [a if k <= self.horizon else ab]
            if k % self.check_every == 0 or k == n:
                if not env.tk.inside(self._points(x)).all():
                    return k
                for hyps in opp_pred:
                    for traj in hyps:
                        if collide(x, traj[k - 1]):
                            return k
        return n + 1

    def filter(self, env, action):
        a = np.clip(np.asarray(super().filter(env, action), np.float32).reshape(2), -1.0, 1.0)
        n = self.horizon + self.backup
        opp_pred = self._predict_opps(env, n)
        if self._steps_safe(env, a, opp_pred) > n:
            return a
        best, best_k = a, -1
        for ds, dm in self.cands:
            c = np.array([np.clip(a[0] + dm, -1.0, 1.0), np.clip(a[1] + ds, -1.0, 1.0)], np.float32)
            k = self._steps_safe(env, c, opp_pred)
            if k > n:
                best = c; break
            if k > best_k:
                best, best_k = c, k
        self.n_pred += 1
        return best

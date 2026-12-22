"""shield7.py - safety filter, version 7: predictive safety filter with less early braking and a more robust check.

Filter 6 (filter 5 + backup check) lowered the collisions but made the laps 21-41 % longer, mainly through the
throttle rule of filter 5, which brakes for every opponent in the path whose time gap falls below 0.3 s. Filter 7
is meant to be used during training as well as at run time, which calls for a filter that intervenes as late as
safely possible [Tearle et al.; Oh et al.]. Changes against filter 6:
 * time gap of the throttle rule halved (headway 0.15 s instead of 0.3 s, set by the caller): less early braking;
 * since the check now has to catch more situations, it is made more robust: every moving opponent is also
   predicted to brake as hard as the ego car can (motor off, B_OPP) from now on; the predicted cars are enlarged by
   MARGIN on every side; the prediction is checked in every step instead of every second one;
 * the backup manoeuvres themselves are among the corrected actions, so starting a way out is always possible.
A version with additional lane-change backups (lane_backups=True: an action is accepted if a full stop OR steering
to a free lane keeps it safe) was tried in the check with a simple controller; it took about twice as long to
compute and the check could not be finished in time, so it is off.
Opponent prediction otherwise and the sensing range are those of filter 6."""
import numpy as np
import dynamics as dy
from opponents import CAR_W, CAR_LEN, REAR_OH
from env_gen2 import OFF
from shield5 import Shield5, _View
from shield6 import Shield6, BACKUP_MOTOR

K_LANE, K_HEAD, MAX_YAW = 8.0, 2.5, 0.35      # lane-keeping of the lane backups (gains of the evasive steering of filter 2)
B_OPP = 1.5                                    # deceleration of a braking opponent (motor off, about as the ego car) [m/s^2]
MARGIN = 0.012                                 # the predicted cars are enlarged by this on every side [m]


def _corners(x, m):
    yaw = x[3]; t = np.array([np.cos(yaw), np.sin(yaw)]); n = np.array([-t[1], t[0]]); r = x[1:3]; hw = 0.5 * CAR_W + m
    a, b = -REAR_OH - m, CAR_LEN - REAR_OH + m
    return np.array([r + a * t + hw * n, r + b * t + hw * n, r + b * t - hw * n, r + a * t - hw * n])


def collide_m(xa, xb, m=MARGIN):
    """overlap test of the two car rectangles, each enlarged by m (separating axis theorem)"""
    if np.hypot(xa[1] - xb[1], xa[2] - xb[2]) > 0.1 + 4 * m:
        return False
    ca, cb = _corners(xa, m), _corners(xb, m)
    for yaw in (xa[3], xb[3]):
        for ang in (yaw, yaw + 0.5 * np.pi):
            ax = np.array([np.cos(ang), np.sin(ang)])
            pa, pb = ca @ ax, cb @ ax
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


class Shield7(Shield6):
    def __init__(self, lane_backups=False, check_every=1, **kw):
        super().__init__(check_every=check_every, **kw)
        self.lane_backups = lane_backups
        self.n_pass7 = 0

    def _predict_opps(self, env, n_steps):
        """filter 6 prediction plus, for every moving opponent, the hypothesis that it brakes as hard as the ego car can
        (motor off) from now on, on its present lateral offset"""
        out = Shield6._predict_opps(self, env, n_steps)
        tk = env.tk; s5e, _, _ = tk.frenet(env.x[1:3], env.x[3]); j = 0
        for op in env.opps:
            v = max(0.0, float(op.x[0]))
            s5o, s3o, _ = tk.frenet(op.x[1:3], op.x[3])
            ds = (s5o - s5e + tk.L / 2) % tk.L - tk.L / 2
            if not (-self.behind < ds < self.ahead):
                continue
            if v >= self.v_stat:
                traj = []
                for k in range(1, n_steps + 1):
                    t = k * dy.Ts; tb = min(t, v / B_OPP)
                    px, py, yaw = tk.pose_at(s5o + v * tb - 0.5 * B_OPP * tb * tb, s3o)
                    traj.append(np.array([max(0.0, v - B_OPP * t), px, py, yaw]))
                out[j].append(traj)
            j += 1
        return out

    def _steps_safe_b(self, env, a, opp_pred, lane):
        """steps the prediction stays safe with action a for `horizon` steps and then backup `lane`
        (None: motor off, steering held; else motor off, steering towards that lateral offset)"""
        x, h = env.x.copy(), [np.asarray(q, np.float32) for q in env.hist]
        n = self.horizon + self.backup; tk = env.tk
        for k in range(1, n + 1):
            u1, u2 = dy.scale_action(h[0]); x = dy.integrate(x, u1, u2)
            if k < self.horizon:
                nxt = a
            elif lane is None:
                nxt = np.array([BACKUP_MOTOR, a[1]], np.float32)
            else:
                _, s3, s4 = tk.frenet(x[1:3], x[3])
                yaw_des = float(np.clip(K_LANE * (lane - s3), -MAX_YAW, MAX_YAW))
                nxt = np.array([BACKUP_MOTOR, np.clip(a[1] + K_HEAD * (yaw_des - s4), -1.0, 1.0)], np.float32)
            h = h[1:] + [nxt]
            if k % self.check_every == 0 or k == n:
                if not tk.inside(self._points(x)).all():
                    return k
                for hyps in opp_pred:
                    for traj in hyps:
                        if collide_m(x, traj[k - 1]):
                            return k
        return n + 1

    def _steps_safe(self, env, a, opp_pred):
        n = self.horizon + self.backup
        k0 = self._steps_safe_b(env, a, opp_pred, None)
        if k0 > n or not self.lane_backups or not opp_pred:
            return k0
        best = k0
        for e in OFF.values():
            k = self._steps_safe_b(env, a, opp_pred, e)
            if k > n:
                return k
            best = max(best, k)
        return best

    def _backup_action(self, env, a, lane):
        """first step of a backup manoeuvre at the present state"""
        if lane is None:
            return np.array([BACKUP_MOTOR, a[1]], np.float32)
        _, s3, s4 = env.tk.frenet(env.x[1:3], env.x[3])
        yaw_des = float(np.clip(K_LANE * (lane - s3), -MAX_YAW, MAX_YAW))
        return np.array([BACKUP_MOTOR, np.clip(a[1] + K_HEAD * (yaw_des - s4), -1.0, 1.0)], np.float32)

    def filter(self, env, action):
        a = np.asarray(Shield5.filter(self, env, action), np.float32).reshape(2)   # filter 5 with the shorter time gap
        a = np.clip(a, -1.0, 1.0)
        n = self.horizon + self.backup
        opp_pred = self._predict_opps(env, n)
        if self._steps_safe(env, a, opp_pred) > n:
            return a
        best, best_k = a, -1
        cands = [np.array([np.clip(a[0] + dm, -1.0, 1.0), np.clip(a[1] + ds, -1.0, 1.0)], np.float32) for ds, dm in self.cands]
        # the backup manoeuvres themselves come last: starting a way out now is always among the candidates
        cands += [self._backup_action(env, a, e) for e in ([None] + (list(OFF.values()) if self.lane_backups else []))]
        for c in cands:
            k = self._steps_safe(env, c, opp_pred)
            if k > n:
                best = c; break
            if k > best_k:
                best, best_k = c, k
        self.n_pred += 1
        return best

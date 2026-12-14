"""shield3.py - safety filters 3 and 4 on top of the learned policy (Stage 3 on several tracks).

Filter 3, track-boundary filter: before an action is applied, the car is driven ahead in the vehicle model for
`horizon` agent steps (with the actuation delay, i.e. the actions already sent still act first). If the rear axle or the
front axle would leave the road (optionally with an extra margin `edge` on both sides), the filter tries corrected
actions - more or less steering, less motor - in order of increasing change, and applies the first one that stays on
the road for the whole horizon. If none does, it applies the one that stays on the road longest.
It uses only the vehicle model and the map, both of which the car already has, and never the opponents.

Filter 4, throttle, steering and track-boundary safety filter: the throttle-and-steering filter (shield2) acts first; its action is then checked by the
track-boundary filter. In filter 4 a corrected action is also rejected if, with the opponents moving straight on at
their current speed, it would bring the ego car into contact with an opponent within the horizon."""
import numpy as np
import dynamics as dy
from opponents import collide
from shield2 import Shield2

STEER = (0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0)      # steering corrections tried (added to the actor's command)
MOTOR = (0.0, -0.5, -2.0)                              # motor corrections tried (-2.0 -> lowest motor command)


class BoundaryFilter:
    def __init__(self, horizon=12, edge=0.0, check_every=2):
        self.horizon, self.edge, self.check_every = int(horizon), float(edge), int(check_every)
        self.n_on = 0                                    # steps in which the action was changed
        self.cands = sorted(((ds, dm) for ds in STEER for dm in MOTOR if (ds, dm) != (0.0, 0.0)),
                            key=lambda c: abs(c[0]) + 0.5 * abs(c[1]))

    def _points(self, x):
        t = np.array([np.cos(x[3]), np.sin(x[3])]); n = np.array([-t[1], t[0]])
        r = x[1:3]; f = r + dy.l * t
        if self.edge <= 0:
            return np.array([r, f])
        e = self.edge
        return np.array([r, f, r + e * n, r - e * n, f + e * n, f - e * n])

    def _opp_pred(self, env, k):
        out = []
        for op in env.opps:
            v, yaw = max(0.0, float(op.x[0])), float(op.x[3])
            out.append(np.array([v, op.x[1] + v * np.cos(yaw) * k * dy.Ts, op.x[2] + v * np.sin(yaw) * k * dy.Ts, yaw]))
        return out

    def _steps_safe(self, env, a, opponents=False):
        """number of steps the car stays on the road (and, if opponents=True, free of contact); horizon+1 = safe"""
        x, h = env.x.copy(), [np.asarray(q, np.float32) for q in env.hist]
        for k in range(1, self.horizon + 1):
            u1, u2 = dy.scale_action(h[0]); x = dy.integrate(x, u1, u2); h = h[1:] + [a]
            if k % self.check_every == 0 or k == self.horizon:
                if not env.tk.inside(self._points(x)).all():
                    return k
                if opponents and any(collide(x, p) for p in self._opp_pred(env, k)):
                    return k
        return self.horizon + 1

    def filter(self, env, action, opponents=False):
        a = np.clip(np.array(action, np.float32).reshape(2), -1.0, 1.0)
        if self._steps_safe(env, a) > self.horizon:
            return a
        best, best_k = a, -1
        for ds, dm in self.cands:
            c = np.array([np.clip(a[0] + dm, -1.0, 1.0), np.clip(a[1] + ds, -1.0, 1.0)], np.float32)
            k = self._steps_safe(env, c, opponents)
            if k > self.horizon:
                best = c; break
            if k > best_k:
                best, best_k = c, k
        self.n_on += 1
        return best


class CombinedFilter(Shield2):
    """filter 4, throttle, steering and track-boundary safety filter: throttle-and-steering filter, then the track-boundary check (which also avoids the opponents)"""
    def __init__(self, headway=0.3, lat=0.055, t_act=0.8, clear=0.09, horizon=12, edge=0.0):
        super().__init__(headway=headway, lat=lat, t_act=t_act, clear=clear)
        self.bf = BoundaryFilter(horizon=horizon, edge=edge)

    def filter(self, env, action):
        return self.bf.filter(env, super().filter(env, action), opponents=True)

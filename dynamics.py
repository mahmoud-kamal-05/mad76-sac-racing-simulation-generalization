import numpy as np

# ---- Table I (paper) ------------------------------------------------------------
T, Tt = 0.120, 0.100          # time constant, actuation delay [s]
k1 = 3.4                      # motor signal gain [m/s]
l = 32.5e-3                   # wheelbase [m]
EG = 0.02                     # understeering gradient [s^2/m]
k2 = 0.413                    # steering signal gain [rad]
kd0, kd1 = 0.04, 0.15         # rolling resistance, cornering resistance
U1, U2 = 0.2, 0.93            # max motor / steering signal
Ts = 25e-3                    # agent sampling time [s]
h = 2.5e-3                    # integration step [s]
N_DELAY = round(Tt / Ts)      # = 4 agent steps


def deriv(x, u1, u2):
    """Eqs. (1)-(6).  x = [speed, x2, x3, yaw];  u1, u2 are the DELAYED inputs u(t-Tt)."""
    d0 = kd0 + kd1 * abs(u1 * u2)                              # (6) friction level
    d = d0 if u1 > d0 else (-d0 if u1 < -d0 else u1)           # (5) dead zone
    v, yaw = x[0], x[3]
    return np.array([
        -v / T + k1 / T * (u1 - d),                            # (1) speed
        v * np.cos(yaw),                                       # (2) x2
        v * np.sin(yaw),                                       # (3) x3
        v / (l + EG * v * v * np.sign(v)) * np.tan(k2 * u2),   # (4) yaw
    ])


def integrate(x, u1, u2):
    """advance one agent step (25 ms) with RK4 in 2.5 ms sub-steps, input held constant"""
    for _ in range(int(round(Ts / h))):
        a = deriv(x, u1, u2)
        b = deriv(x + 0.5 * h * a, u1, u2)
        c = deriv(x + 0.5 * h * b, u1, u2)
        d = deriv(x + h * c, u1, u2)
        x = x + h / 6 * (a + 2 * b + 2 * c + d)
    return x


def scale_action(a):
    """a in [-1,1]^2 (tanh output) -> control signals (paper Sec. V-B)
    motor -> [0, 1.1], steering -> [-1.1, 1.1], times u_hat, then saturated"""
    a1 = 0.55 * (a[0] + 1.0)
    a2 = 1.1 * a[1]
    return float(np.clip(U1 * a1, -U1, U1)), float(np.clip(U2 * a2, -U2, U2))


def raw_from_u(u1, u2):
    """inverse of scale_action (handy for tests): control signals -> action in [-1,1]"""
    return np.array([(u1 / U1) / 0.55 - 1.0, u2 / (U2 * 1.1)])


IDLE = np.array([-1.0, 0.0])    # motor 0, steering 0


def simulate(action, n_steps, x0=None):
    """apply a constant action for n_steps; returns array (n_steps+1, 4) of states"""
    x = np.zeros(4) if x0 is None else np.array(x0, float)
    hist = [IDLE.copy() for _ in range(N_DELAY)]
    out = [x.copy()]
    for _ in range(n_steps):
        u1, u2 = scale_action(hist[0])          # oldest action reaches the car NOW
        x = integrate(x, u1, u2)
        hist = hist[1:] + [np.array(action, float)]
        out.append(x.copy())
    return np.array(out)

# Runs the TRAINED, UNCHANGED actor in the UNCHANGED environment code; only the track data is the new map.
# Usage (from ~/mad76_rl, venv active):  python run_newmap_standalone.py runs/solo/actor_best.pt [steps]
#   put newmap_params.mat and newmap_info.json in ~/mad76_rl/data/ ; use --dummy instead of the actor to test the script.
import sys, json, numpy as np, scipy.io as sio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

# ---------------- track (Steps 1-4, identical code, new data) ----------------
m = sio.loadmat("data/newmap_params.mat"); info = json.load(open("data/newmap_info.json"))
right = np.vstack([m["sr1"], m["sr2"]]); left = np.vstack([m["sl1"], m["sl2"]])
def periodic_spline(pts, resample_dx=0.0):
    pts = pts.copy(); pts[:, -1] = pts[:, 0]
    seg = np.sqrt(np.sum(np.diff(pts, axis=1)**2, axis=0)); seg = np.append(seg, seg[0])
    x = cumulative_trapezoid(seg, initial=0.0); pp = CubicSpline(x, pts.T, bc_type="periodic")
    n = len(x) if resample_dx <= 0 else int(np.ceil(x[-1] / resample_dx))
    xn = np.linspace(0, x[-1], n); pn = pp(xn); pn[-1] = pn[0]
    return CubicSpline(xn, pn, bc_type="periodic")
right_pp, left_pp, center_pp = periodic_spline(right), periodic_spline(left), periodic_spline(0.5*(right+left))
FINISH = np.array(info["FINISH"]); L = center_pp.x[-1]
xs = np.arange(0, L, 1e-3); pts = center_pp(xs)
x_off = xs[np.argmin(np.linalg.norm(pts - FINISH, axis=1))]
s_dense = (xs - x_off) % L; order = np.argsort(s_dense); s_dense, pts_dense = s_dense[order], pts[order]
def wrap(a): return (a + np.pi) % (2*np.pi) - np.pi
def frenet(p, yaw):
    i = np.argmin(np.sum((pts_dense - p)**2, axis=1)); x = s_dense[i] + x_off
    for _ in range(3):
        xm = x % L; c, d1, d2 = center_pp(xm), center_pp(xm, 1), center_pp(xm, 2); e = p - c
        x -= (e @ d1) / (-(d1 @ d1) + e @ d2)
    xm = x % L; c, d1 = center_pp(xm), center_pp(xm, 1)
    t = d1/np.linalg.norm(d1); n = np.array([-t[1], t[0]])
    return (xm - x_off) % L, (p - c) @ n, wrap(yaw - np.arctan2(t[1], t[0]))
d1, d2 = center_pp(xs, 1), center_pp(xs, 2)
kappa = (d1[:,0]*d2[:,1] - d1[:,1]*d2[:,0]) / (d1[:,0]**2 + d1[:,1]**2)**1.5
kappa_dense = kappa[order]; kappa_max = np.abs(kappa).max()
def curvature(s5): return kappa_dense[int(round((s5 % L) / 1e-3)) % len(s_dense)]
xr = np.linspace(0, right_pp.x[-1], 6000, endpoint=False); xl = np.linspace(0, left_pp.x[-1], 6000, endpoint=False)
poly = np.vstack([right_pp(xr), left_pp(xl)[::-1]])
def inside(P):
    px, py = P[:,0][:,None], P[:,1][:,None]; x1, y1 = poly[:,0][None], poly[:,1][None]
    x2, y2 = np.roll(poly[:,0],-1)[None], np.roll(poly[:,1],-1)[None]
    cond = (y1 > py) != (y2 > py); xint = (x2-x1)*(py-y1)/np.where(y2==y1, 1e-30, y2-y1) + x1
    return (np.sum(cond & (px < xint), axis=1) % 2) == 1

# ---------------- vehicle + env (Steps 5-6, identical) ----------------
T, k1, l, EG, k2 = 0.120, 3.4, 32.5e-3, 0.02, 0.413
kd0, kd1, U1, U2 = 0.04, 0.15, 0.2, 0.93
def deriv(x, u1, u2):
    d0 = kd0 + kd1*abs(u1*u2); d = d0 if u1 > d0 else (-d0 if u1 < -d0 else u1); v, yaw = x[0], x[3]
    return np.array([-v/T + k1/T*(u1 - d), v*np.cos(yaw), v*np.sin(yaw), v/(l + EG*v*v*np.sign(v))*np.tan(k2*u2)])
def integrate(x, u1, u2, Ts=25e-3, h=2.5e-3):
    for _ in range(int(round(Ts/h))):
        a = deriv(x,u1,u2); b = deriv(x+.5*h*a,u1,u2); c = deriv(x+.5*h*b,u1,u2); d = deriv(x+h*c,u1,u2)
        x = x + h/6*(a + 2*b + 2*c + d)
    return x
def scale_action(a):
    a1, a2 = 0.55*(a[0]+1), 1.1*a[1]; return np.clip(U1*a1, -U1, U1), np.clip(U2*a2, -U2, U2)
def obs(x, hist):
    s5, s3, s4 = frenet(x[1:3], x[3]); o = np.empty(19, np.float32)
    o[0] = curvature(s5)/kappa_max; o[1] = x[0]/0.6; o[2] = s3/0.115; o[3] = s4/np.pi; o[4] = 2*s5/L - 1
    o[5:13] = (1,0,0,1,1,0,0,1); o[13:19] = np.concatenate([hist[1], hist[2], hist[3]]); return np.clip(o, -1, 1), s5

# ---------------- run ----------------
arg = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
if arg == "--dummy": policy = lambda o: np.array([0.3, 0.0], np.float32)
else:
    import torch; actor = torch.load(arg, weights_only=False); actor.eval()
    def policy(o):
        with torch.no_grad(): out = actor(torch.as_tensor(o)[None].float())
        out = out[0] if isinstance(out, (tuple, list)) else out      # (mean, std) style actors -> take mean
        return np.tanh(out.numpy().reshape(-1)[:2]).astype(np.float32)
x = np.array([0., info["START_X"], info["START_Y"], info["START_YAW"]])
hist = [np.array([-1., 0.], np.float32)]*4; o, s5 = obs(x, hist); xy, sp, prog = [], [], 0.0; s_prev = s5; left_track = False
for k in range(steps):
    a = np.clip(policy(o), -1, 1).astype(np.float32); u1, u2 = scale_action(hist[0])
    x = integrate(x, u1, u2); hist = hist[1:] + [a]; o, s5 = obs(x, hist)
    prog += (s5 - s_prev + L/2) % L - L/2; s_prev = s5
    t = np.array([np.cos(x[3]), np.sin(x[3])]); n = np.array([-t[1], t[0]]); r0 = x[1:3]; hw = 11e-3
    ins = inside(np.array([r0, r0+hw*n, r0-hw*n, r0+l*t+hw*n, r0+l*t-hw*n]))
    xy.append(r0.copy()); sp.append(x[0])
    if not ins[1:].any(): left_track = True; break
xy = np.array(xy)
print(f"survived {k+1} steps = {(k+1)*0.025:.1f} s | progress {prog:.2f} m of {L:.2f} m ({100*prog/L:.0f}% of a lap) | left track: {left_track}")
fig, ax = plt.subplots(figsize=(12, 5)); ax.fill(*poly.T, color="#ddd")
sc = ax.scatter(xy[:,0], xy[:,1], c=sp, s=5, cmap="viridis"); plt.colorbar(sc, label="speed [m/s]")
ax.plot(*xy[-1], "rx", ms=14, mew=3); ax.axis("equal"); ax.set_title("Trained policy on the NEW map, nothing changed")
fig.savefig("newmap_result.png", dpi=120); print("saved newmap_result.png")

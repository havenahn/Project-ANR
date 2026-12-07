"""ANR / MPC on the bilinear AND the linear Koopman model, closed loop on the ORIGINAL planar-pusher simulator.

Controllers (the ones you give files for):
    zero      no control (baseline)
    anr_bil   ANR trained on the bilinear model                    --anr
    mpc_bil   MPC with the bilinear model (no network)             always
    anr_lin   ANR trained on the linear (CCK) model                --koopman_linear and --anr_linear
    mpc_lin   MPC with the linear model                            --koopman_linear

Reports: prediction accuracy of the plan, final errors, control input statistics, computation time per step.

Put mpc_lib.py next to this file.
    python run_compare3.py --koopman ... --norm ... --anr ... --data ... --sim_dir ... [--koopman_linear cck_free.pt --anr_linear anr_linear_N15....pth]
"""
import argparse
import json
import os
import sys
import time

os.environ["MPLBACKEND"] = "Agg"
import numpy as np
import scipy.integrate as spi

from mpc_lib import BilinearKoopman, LinearKoopman, MPC, load_state, relu, rollout

ap = argparse.ArgumentParser()
ap.add_argument("--koopman", required=True, help="bilinear Koopman checkpoint (Koopman/models/model.pt)")
ap.add_argument("--norm", required=True, help="norm.npz that belongs to it")
ap.add_argument("--anr", required=True, help="ANR checkpoint trained on the bilinear model")
ap.add_argument("--koopman_linear", default=None, help="linear Koopman checkpoint (cck_free.pt)")
ap.add_argument("--anr_linear", default=None, help="ANR checkpoint trained on the linear model (optional)")
ap.add_argument("--data", required=True, help="start states are taken from rows 0-4 of this file (use data neither model was trained on)")
ap.add_argument("--n_states", type=int, default=100)
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--mpc_n", type=int, default=15)
ap.add_argument("--u_limit", type=float, default=1.0)
ap.add_argument("--out", default="compare3_result")
ap.add_argument("--sim_dir", required=True, help="folder that contains planar_pusher.py (Koopman/simulation)")
args = ap.parse_args()
np.set_printoptions(precision=4, suppress=True, linewidth=170)

# ---- numpy 2 compatibility for the simulator (np.cross on 2-D vectors); harmless on numpy 1.x
_cross = np.cross
def _cross2(a, b, *x, **k):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape[-1] == 2 and b.shape[-1] == 2:
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return _cross(a, b, *x, **k)
np.cross = _cross2
sys.path.insert(0, args.sim_dir)
from planar_pusher import Pusher
pusher = Pusher(0.16, 0.827, 0.35, 0.3, 1000, np.zeros(6))
DT = 0.125

def sim_step(x4, u_phys):
    s0 = np.array([0., 0., x4[0], x4[1], x4[2], x4[3]])
    sol = spi.solve_ivp(lambda t, s: pusher.dynamics_bodyu(t, s, u_phys), (0, DT), s0, method="LSODA", t_eval=[DT])
    return sol.y[2:6, 0]

nz = np.load(args.norm); xm, xs, us = nz["x_mean"].astype(float), nz["x_std"].astype(float), nz["u_scale"].astype(float)
tn = lambda X: (X - xm) / xs
UL = args.u_limit


class ANR:
    """ANR deployment in numpy: only the first costate is needed, u = -0.5 R^-1 G(xi)^T lambda_1, clipped."""
    def __init__(self, K, path):
        ck = load_state(path)
        self.K, self.W = K, {k: np.asarray(v, dtype=np.float64) for k, v in ck["model_dict"].items()}
        self.N = int(ck["prediction_horizon"])
        self.q, self.r, self.h = np.array(ck["q"], float), np.array(ck["r"], float), float(ck["h"])
        self.xref = np.array(ck["x_ref_n"], float)

    def conn(self, e):
        W = self.W
        a = relu(e @ W["fc1.weight"].T + W["fc1.bias"]); a = relu(a @ W["fc2.weight"].T + W["fc2.bias"])
        a = relu(a @ W["fc3.weight"].T + W["fc3.bias"])
        return (a @ W["fc4.weight"].T + W["fc4.bias"]).reshape(-1, self.N, self.K.D)

    def control(self, xn, state=None):
        xi = self.K.lift(xn); lam1 = self.conn(xn - self.xref)[0, 0]
        return np.clip(-0.5 * (self.K.G(xi).T @ lam1) / self.r, -UL, UL)

    def plan(self, xn):
        xi = self.K.lift(xn); lam = self.conn(xn - self.xref)[0]; U = []
        for i in range(self.N):
            u = np.clip(-0.5 * (self.K.G(xi).T @ lam[i]) / self.r, -UL, UL); U.append(u); xi = self.K.step(xi, u)
        return np.array(U)

    def new_state(self):
        return None


class MPCCtl:
    def __init__(self, K, ref):
        self.K, self.ref = K, ref
        self.mk = lambda: MPC(K, ref.xref, N=args.mpc_n, q=ref.q, r=ref.r, h=ref.h, u_limit=UL)

    def new_state(self):
        return self.mk()

    def control(self, xn, state):
        u, _, info = state.solve(xn); self.last_iters = info["iters"]; return u

    def plan(self, xn):
        m = self.mk(); return m.solve(xn)[1]


class Zero:
    K = None
    def new_state(self): return None
    def control(self, xn, state): return np.zeros(2)


K_bil = BilinearKoopman(args.koopman)
anr_bil = ANR(K_bil, args.anr)
ref = anr_bil
ctl = {"zero": Zero(), "anr_bil": anr_bil, "mpc_bil": MPCCtl(K_bil, ref)}
if args.koopman_linear:
    K_lin = LinearKoopman(args.koopman_linear)
    if K_lin.norm and not all(np.allclose(K_lin.norm[k], v) for k, v in zip(("x_mean", "x_std", "u_scale"), (xm, xs, us))):
        sys.exit("the linear model was trained with a different norm.npz than --norm")
    if args.anr_linear:
        ctl["anr_lin"] = ANR(K_lin, args.anr_linear)
    ctl["mpc_lin"] = MPCCtl(K_lin, ref)
names = list(ctl)
models = {"anr_bil": K_bil, "mpc_bil": K_bil, "anr_lin": ctl["anr_lin"].K if "anr_lin" in ctl else None,
          "mpc_lin": ctl["mpc_lin"].K if "mpc_lin" in ctl else None}
xref = ref.xref
print("controllers:", names)

# ---- start states: rows 0-4 of the data file
d = np.load(args.data)[:, :5, 2:6]; sp = d.reshape(-1, 4)
rng = np.random.default_rng(5); x0p = sp[rng.permutation(len(sp))[:args.n_states]].astype(float)
n, T = len(x0p), args.steps

# ---- 1) prediction accuracy of the plan at t=0
def plan_vs_sim(name):
    K = models[name]; errs = []
    for x in x0p:
        xn = tn(x); U = ctl[name].plan(xn)
        Xp = rollout(K, K.lift(xn), U) * xs + xm
        xr = x.copy(); Xs = [xr]
        for u in U:
            xr = sim_step(xr, u * us); Xs.append(xr)
        errs.append(Xp - np.array(Xs))
    e = np.array(errs); return np.sqrt((e ** 2).mean(0))
print(f"== prediction check: planned trajectory vs original simulator, same controls, {n} start states")
pred = {}
for name in names[1:]:
    P = plan_vs_sim(name); pred[name] = P
    kk = [k for k in (1, 5, 10, 15) if k < len(P)]
    print(f"  {name:8s} RMSE [p1(m) p2(rad) xdot(m/s) ydot(m/s)]: " + "  ".join(f"k={k}: {P[k]}" for k in kk))

# ---- 2) closed loop
def closed_loop(name):
    c = ctl[name]; x = x0p.copy(); X = [x.copy()]; Us = []; times = []; iters = []
    states = [c.new_state() for _ in range(n)]
    for k in range(T):
        un = np.zeros((n, 2)); tk = np.zeros(n)
        for i in range(n):
            xn = tn(x[i]); t0 = time.perf_counter()
            un[i] = c.control(xn, states[i])
            tk[i] = time.perf_counter() - t0
            if isinstance(c, MPCCtl): iters.append(c.last_iters)
        x = np.array([sim_step(x[i], un[i] * us) for i in range(n)])
        X.append(x.copy()); Us.append(un); times.append(tk)
    return np.stack(X, 1), np.stack(Us, 1), np.array(times), iters

res = {}
for name in names:
    t0 = time.time(); res[name] = closed_loop(name); print(f"  closed loop '{name}' done in {time.time() - t0:.0f}s")

goal = xref * xs + xm
print(f"\n== closed loop on the ORIGINAL simulator, {n} start states, {T} steps (u_n clipped to +-{UL})")
print("  final PHYSICAL errors (mean over states):    p1(m)    p2(rad)  speed(m/s)  in-contact  mean|e_n|(t=end)")
summary = {}
for name in names:
    P = res[name][0]
    row = dict(p1=float(np.abs(P[:, -1, 0] - goal[0]).mean()), p2=float(np.abs(P[:, -1, 1] - goal[1]).mean()),
               speed=float(np.linalg.norm(P[:, -1, 2:], axis=1).mean()), contact=float(100 * (P[:, -1, 0] < 0.08).mean()),
               en=float(np.linalg.norm(tn(P[:, -1]) - xref, axis=1).mean()))
    summary[name] = row
    print(f"   {name:8s}                              {row['p1']:.4f}   {row['p2']:.3f}    {row['speed']:.3f}     {row['contact']:3.0f}%       {row['en']:.3f}")
tt = [t for t in (0, 5, 10, 15, 20, 30) if t <= T]
print("  mean |e_n| over time  t=" + str(tt))
for name in names:
    print(f"   {name:8s}", np.linalg.norm(tn(res[name][0]) - xref, axis=2).mean(0)[tt])
print("  p2 error over time (rad)")
for name in names[1:]:
    print(f"   {name:8s}", np.abs(res[name][0][:, :, 1] - goal[1]).mean(0)[tt])

print("\n== control input (normalized |u_n| <= 1 is the data / actuator range)")
print("              mean|u1|  mean|u2|  mean sum(u^2)/step  at-limit  mean|du|/step   max|u|")
for name in names[1:]:
    U = res[name][1]; du = np.abs(np.diff(U, axis=1)).mean()
    print(f"   {name:8s}   {np.abs(U[..., 0]).mean():.3f}     {np.abs(U[..., 1]).mean():.3f}      {(U ** 2).sum(-1).mean():.3f}"
          f"             {100 * (np.abs(U) >= UL - 1e-6).mean():4.1f}%     {du:.3f}        {np.abs(U).max():.2f}")
    summary[name].update(u1=float(np.abs(U[..., 0]).mean()), u2=float(np.abs(U[..., 1]).mean()), energy=float((U ** 2).sum(-1).mean()),
                         atlimit=float(100 * (np.abs(U) >= UL - 1e-6).mean()), du=float(du))

print("\n== computation time per control step (single sample, numpy, THIS machine)")
for name in names[1:]:
    tms = res[name][2].reshape(-1) * 1e3
    print(f"   {name:8s}  mean {tms.mean():8.2f} ms   median {np.median(tms):8.2f} ms   95% {np.quantile(tms, .95):8.2f} ms   max {tms.max():8.2f} ms")
    summary[name].update(t_mean=float(tms.mean()), t_med=float(np.median(tms)), t_p95=float(np.quantile(tms, .95)), t_max=float(tms.max()))
for name in ("mpc_bil", "mpc_lin"):
    if name in res:
        it = np.array(res[name][3]); print(f"   {name}: L-BFGS-B iterations per solve: mean {it.mean():.1f}  max {it.max()}  (warm-started)")

np.savez(args.out + ".npz", x0p=x0p, **{f"X_{m}": res[m][0] for m in res}, **{f"U_{m}": res[m][1] for m in res},
         **{f"t_{m}": res[m][2] for m in res}, **{f"pred_{m}": pred[m] for m in pred})
json.dump(summary, open(args.out + ".json", "w"), indent=1)

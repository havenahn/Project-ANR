"""Bilinear-Koopman MPC (numpy + scipy). Same cost as the ANR training:

    J(U) = sum_{k=0}^{N-1} [ (x_k - x_ref)^T Q (x_k - x_ref) + u_k^T R u_k ]  +  h (x_N - x_ref)^T Q (x_N - x_ref)

with xi_{k+1} = A xi_k + G(xi_k) u_k, x_k = xi_k[:4], and box constraints |u_n| <= u_limit.
Everything is in NORMALIZED coordinates (x_n = (x - x_mean)/x_std, u_n = u/u_scale).
The gradient of J w.r.t. the whole control sequence is computed analytically (adjoint / backprop through the
rollout), so one L-BFGS-B iteration costs about as much as one rollout.
"""
import collections
import io
import pickle
import time
import zipfile

import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------- loading
def load_state(path):
    """Returns the checkpoint dict with numpy arrays. Uses torch if it is installed,
    otherwise reads the .pt/.pth zip directly (no torch needed)."""
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)

        def to_np(o):
            if hasattr(o, "detach"):
                return o.detach().cpu().numpy()
            if isinstance(o, dict):
                return {k: to_np(v) for k, v in o.items()}
            return o
        return to_np(ck)
    except ImportError:
        pass
    z = zipfile.ZipFile(path)
    pre = z.namelist()[0].split("/")[0]

    def rebuild(storage, off, size, stride, *rest):
        a = np.frombuffer(z.read(f"{pre}/data/{storage[2]}"), dtype=np.float32)
        return a[off:off + int(np.prod(size))].reshape(size).copy()

    class U(pickle.Unpickler):
        def find_class(self, m, n):
            if n == "_rebuild_tensor_v2":
                return rebuild
            if n == "OrderedDict":
                return collections.OrderedDict
            if m == "torch" and n.endswith("Storage"):
                return n
            return lambda *a, **k: None

        def persistent_load(self, p):
            return p
    return U(io.BytesIO(z.read(f"{pre}/data.pkl"))).load()


relu = lambda v: np.maximum(v, 0.0)


class BilinearKoopman:
    """xi_{k+1} = A xi_k + G(xi_k) u_k   (G = MLP, 104 -> 32 -> 208, reshaped to [104, 2])."""

    def __init__(self, path):
        ck = load_state(path)
        self.W = {k: np.asarray(v, dtype=np.float64) for k, v in ck["model_dict"].items()}
        W = self.W
        self.A = W["A.weight"]
        self.W1, self.b1 = W["B_bilinear.0.weight"], W["B_bilinear.0.bias"]
        self.W2, self.b2 = W["B_bilinear.2.weight"], W["B_bilinear.2.bias"]
        self.D = self.A.shape[0]
        self.H = self.W1.shape[0]
        self.W2r = self.W2.reshape(self.D, 2, self.H)       # [i, j, h]
        self.b2r = self.b2.reshape(self.D, 2)
        self.P = 4

    def enc(self, x):
        h = x
        for i in (0, 2, 4, 6, 8, 10):
            h = relu(h @ self.W[f"enc.{i}.weight"].T + self.W[f"enc.{i}.bias"])
        return h @ self.W["enc.12.weight"].T + self.W["enc.12.bias"]

    def lift(self, x):
        x = np.asarray(x, dtype=np.float64)
        return np.concatenate([x, self.enc(x)], axis=-1)

    def G(self, xi):
        a = relu(xi @ self.W1.T + self.b1)
        return (a @ self.W2.T + self.b2).reshape(*xi.shape[:-1], self.D, 2)

    def step(self, xi, u):
        return xi @ self.A.T + np.einsum("...ij,...j->...i", self.G(xi), u)


class LinearKoopman:
    """CCK linear model  xi_{k+1} = A xi_k + B u_k  (checkpoint written by cck_linear.py).  G(xi) = B does not depend on xi."""
    linear = True

    def __init__(self, path):
        if str(path).endswith(".npz"):                   # written by linear_from_encoder.py (quick check models)
            z = np.load(path, allow_pickle=True)
            ck = {"model_dict": {k: z[k] for k in z.files if k != "bg_mode"}}
        else:
            ck = load_state(path)
        self.W = {k: np.asarray(v, dtype=np.float64) for k, v in ck["model_dict"].items()}
        W = self.W
        self.A = W["A.weight"]
        self.D = self.A.shape[0]
        mode = ck.get("bg_mode")
        if "B_full" in W:
            Bp = None
            self.B = W["B_full"]
        else:
            Bp = np.diag(W["Bp"])
        if Bp is None:
            pass
        elif mode == "free":
            Bg = W["Bg"]
        elif mode == "analytic":
            Bg = self.A[2:, :2] @ np.linalg.inv(self.A[:2, :2]) @ Bp
        else:
            Bg = np.zeros((self.D - 2, 2))
        if Bp is not None:
            self.B = np.concatenate([Bp, Bg], axis=0)
        self.H = 0
        self.P = 4
        self.norm = {k: np.asarray(ck[k], dtype=np.float64) for k in ("x_mean", "x_std", "u_scale") if k in ck}

    enc = BilinearKoopman.enc
    lift = BilinearKoopman.lift

    def G(self, xi):
        return np.broadcast_to(self.B, (*xi.shape[:-1], self.D, 2))

    def step(self, xi, u):
        return xi @ self.A.T + u @ self.B.T


# ---------------------------------------------------------------- cost + analytic gradient
def cost_and_grad(U_flat, model, xi0, xref, q, r, h, N):
    """J(U) and dJ/dU for a single start xi0 [D]. U_flat has shape [N*2]."""
    U = U_flat.reshape(N, 2)
    D, P = model.D, model.P
    if getattr(model, "linear", False):                         # constant B: adjoint is just A^T
        xis = np.empty((N + 1, D)); xis[0] = xi0; J = 0.0
        for k in range(N):
            e = xis[k, :P] - xref
            J += float(q @ (e * e) + r @ (U[k] * U[k]))
            xis[k + 1] = model.A @ xis[k] + model.B @ U[k]
        eN = xis[N, :P] - xref
        J += float(h * (q @ (eN * eN)))
        mu = np.zeros(D); mu[:P] = 2.0 * h * q * eN
        gU = np.empty((N, 2))
        for k in range(N - 1, -1, -1):
            gU[k] = 2.0 * r * U[k] + model.B.T @ mu
            mu = model.A.T @ mu
            mu[:P] += 2.0 * q * (xis[k, :P] - xref)
        return J, gU.reshape(-1)
    xis = np.empty((N + 1, D))
    pre = np.empty((N, model.H))
    xis[0] = xi0
    J = 0.0
    for k in range(N):
        e = xis[k, :P] - xref
        J += float(q @ (e * e) + r @ (U[k] * U[k]))
        pre[k] = model.W1 @ xis[k] + model.b1
        a = np.maximum(pre[k], 0.0)
        Gk = (model.W2 @ a + model.b2).reshape(D, 2)
        xis[k + 1] = model.A @ xis[k] + Gk @ U[k]
    eN = xis[N, :P] - xref
    J += float(h * (q @ (eN * eN)))

    # adjoint
    mu = np.zeros(D)
    mu[:P] = 2.0 * h * q * eN
    gU = np.empty((N, 2))
    for k in range(N - 1, -1, -1):
        a = np.maximum(pre[k], 0.0)
        Gk = (model.W2 @ a + model.b2).reshape(D, 2)
        gU[k] = 2.0 * r * U[k] + Gk.T @ mu
        e = xis[k, :P] - xref
        # d(G u)/d xi^T mu :  W1^T ( relu' * (M_u^T mu) ),  M_u = sum_j u_j W2[:, j, :]
        Mu = np.tensordot(model.W2r, U[k], axes=([1], [0]))          # [D, H]
        back = model.W1.T @ ((pre[k] > 0.0) * (Mu.T @ mu))
        mu_new = model.A.T @ mu + back
        mu_new[:P] += 2.0 * q * e
        mu = mu_new
    return J, gU.reshape(-1)


def rollout(model, xi0, U):
    """Predicted physical-normalized states [N+1, 4] for controls U [N, 2]."""
    xi = np.asarray(xi0, dtype=np.float64)
    X = [xi[:model.P].copy()]
    for u in U:
        xi = model.step(xi, u)
        X.append(xi[:model.P].copy())
    return np.array(X)


class MPC:
    def __init__(self, model, xref, N=15, q=(10, 10, 10, 10), r=(1, 1), h=50.0, u_limit=1.0,
                 maxiter=100, ftol=1e-9, gtol=1e-6):
        self.m = model
        self.xref = np.asarray(xref, dtype=np.float64)
        self.N, self.h, self.u_limit = N, float(h), u_limit
        self.q = np.asarray(q, dtype=np.float64)
        self.r = np.asarray(r, dtype=np.float64)
        self.maxiter, self.ftol, self.gtol = maxiter, ftol, gtol
        self.warm = None

    def reset(self):
        self.warm = None

    def solve(self, x_n):
        """x_n: normalized 4-vector. Returns (u0, U, info). Re-lifts xi = [x, enc(x)] each call."""
        xi0 = self.m.lift(x_n)
        N = self.N
        if self.warm is None:
            U0 = np.zeros((N, 2))
        else:                                   # shift the previous solution by one step
            U0 = np.vstack([self.warm[1:], self.warm[-1:]])
        b = None if self.u_limit is None else [(-self.u_limit, self.u_limit)] * (2 * N)
        t0 = time.perf_counter()
        res = minimize(cost_and_grad, U0.reshape(-1), args=(self.m, xi0, self.xref, self.q, self.r, self.h, N),
                       jac=True, method="L-BFGS-B", bounds=b,
                       options=dict(maxiter=self.maxiter, ftol=self.ftol, gtol=self.gtol))
        dt = time.perf_counter() - t0
        U = res.x.reshape(N, 2)
        self.warm = U
        return U[0], U, dict(time=dt, iters=res.nit, nfev=res.nfev, cost=res.fun, success=res.success)

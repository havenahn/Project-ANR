"""Compare Koopman models (linear / bilinear) on open-loop multi-step PREDICTION accuracy.  numpy only.

python compare_models.py --norm norm.npz --data ../Fx_31_xxx_file0.npy  bilinear=model.pt  linear=model_linear.pt

For every model: encode x_0, roll the model forward with the recorded controls u_0..u_{K-1} (no re-lifting),
and compare x_k with the recorded trajectory.  Errors are in PHYSICAL units, plus the 'do nothing' baseline x_k = x_0.
Use a data file the models were NOT trained on (e.g. a new seed) for an honest number.
"""
import argparse
import collections
import io
import pickle
import time
import zipfile

import numpy as np

relu = lambda v: np.maximum(v, 0.0)


def load_pt(path):
    if path.endswith(".npz"):                      # written by linear_from_encoder.py
        z = np.load(path, allow_pickle=True)
        return {"model_dict": {k: z[k] for k in z.files if k != "bg_mode"}, "bg_mode": str(z["bg_mode"]) if "bg_mode" in z.files else None}
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return {k: ({kk: vv.detach().cpu().numpy() for kk, vv in v.items()} if isinstance(v, dict) else
                    (v.detach().cpu().numpy() if hasattr(v, "detach") else v)) for k, v in ck.items()}
    except ImportError:
        pass
    z = zipfile.ZipFile(path); pre = z.namelist()[0].split("/")[0]

    def rebuild(storage, off, size, stride, *rest):
        a = np.frombuffer(z.read(f"{pre}/data/{storage[2]}"), dtype=np.float32)
        return a[off:off + int(np.prod(size))].reshape(size).copy()

    class U(pickle.Unpickler):
        def find_class(self, m, n):
            if n == "_rebuild_tensor_v2": return rebuild
            if n == "OrderedDict": return collections.OrderedDict
            if m == "torch" and n.endswith("Storage"): return n
            return lambda *a, **k: None
        def persistent_load(self, p): return p
    return U(io.BytesIO(z.read(f"{pre}/data.pkl"))).load()


class Koopman:
    """Either kind of checkpoint:  bilinear (B_bilinear.0/2 MLP)  or  linear (constant B)."""

    def __init__(self, W, bg_mode=None):
        self.W = {k: np.asarray(v, dtype=np.float64) for k, v in W.items()}
        self.A = self.W["A.weight"]; self.D = self.A.shape[0]
        self.bilinear = "B_bilinear.0.weight" in self.W
        self.B_bias = None
        self.kind = "bilinear" if self.bilinear else "linear"
        if "B_full" in self.W:                  # fixed matrix from linear_from_encoder.py
            self.B = self.W["B_full"]; self.kind = f"linear, {bg_mode}"
        elif "Bp" in self.W:                    # CCK model from cck_linear.py:  B = [B_p ; B_g]
            Bp = np.diag(self.W["Bp"])
            if bg_mode == "free":
                Bg = self.W["Bg"]
            elif bg_mode == "analytic":         # B_g = A_gp A_pp^-1 B_p   (paper Eq. 18)
                Bg = self.A[2:, :2] @ np.linalg.inv(self.A[:2, :2]) @ Bp
            else:
                Bg = np.zeros((self.D - 2, 2))
            self.B = np.concatenate([Bp, Bg], axis=0); self.kind = f"linear CCK, B_g={bg_mode}"
        elif self.bilinear:
            self.W1, self.b1 = self.W["B_bilinear.0.weight"], self.W["B_bilinear.0.bias"]
            self.W2, self.b2 = self.W["B_bilinear.2.weight"], self.W["B_bilinear.2.bias"]
        elif "B_bilinear.B" in self.W:          # ConstantB from this patch
            self.B = self.W["B_bilinear.B"] * self.W["B_bilinear.free_mask"] + self.W["B_bilinear.fixed"]
        elif "B.weight" in self.W:              # the authors' original linear model: nn.Linear(2, D_xi)
            self.B = self.W["B.weight"]
            self.B_bias = self.W.get("B.bias")
        else:
            raise KeyError("no recognizable control matrix in the checkpoint (expected B_bilinear.* or B.weight)")
        skip = ("B_bilinear.fixed", "B_bilinear.free_mask", "Bp", "B_full")
        self.n_params = int(sum(v.size for k, v in self.W.items() if v.dtype.kind == "f" and k not in skip))

    def enc(self, x):
        h = x
        for i in (0, 2, 4, 6, 8, 10):
            h = relu(h @ self.W[f"enc.{i}.weight"].T + self.W[f"enc.{i}.bias"])
        return h @ self.W["enc.12.weight"].T + self.W["enc.12.bias"]

    def lift(self, x):
        return np.concatenate([x, self.enc(x)], axis=-1)

    def step(self, xi, u):
        if self.bilinear:
            a = relu(xi @ self.W1.T + self.b1)
            G = (a @ self.W2.T + self.b2).reshape(*xi.shape[:-1], self.D, 2)
            return xi @ self.A.T + np.einsum("...ij,...j->...i", G, u)
        out = xi @ self.A.T + u @ self.B.T
        return out if self.B_bias is None else out + self.B_bias

    def spectral_radius(self):
        return float(np.abs(np.linalg.eigvals(self.A)).max())


def evaluate(model, d, norm, ks):
    """Open-loop RMSE per dim in PHYSICAL units for steps ks.  d [n, T, 6] = (p1, p2, xdot, ydot, u1, u2), physical units.
    The model sees the data in ITS OWN coordinates (norm = (x_mean, x_std, u_scale))."""
    xm, xs, us = norm
    x_n = (d[:, :, :4] - xm) / xs; u_n = d[:, :, 4:] / us
    xi = model.lift(x_n[:, 0]); out = {}
    for k in range(1, max(ks) + 1):
        xi = model.step(xi, u_n[:, k - 1])
        if k in ks:
            err = (xi[:, :4] - x_n[:, k]) * xs
            out[k] = np.sqrt((err ** 2).mean(0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", required=True, help="norm.npz used by the models that do not carry their own normalization")
    ap.add_argument("--data", required=True, help="trajectories [n, T, 8] (x, y, p1, p2, xdot, ydot, u1, u2), T >= 31")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N trajectories (e.g. the ones linear_from_encoder.py fitted on)")
    ap.add_argument("--dt", type=float, default=0.125, help="sample time (only used to build B_p of the authors' autonomous models)")
    ap.add_argument("models", nargs="+", help="name=path/to/checkpoint.pt[,raw][,analytic]   "
                    "raw = the model works in physical units without normalization (the authors' training.py);  "
                    "analytic = B_g = A_gp A_pp^-1 B_p for an autonomous model (default: B_g = 0 like the authors' MPC script)")
    args = ap.parse_args()
    np.set_printoptions(precision=4, suppress=True, linewidth=170)

    nz = np.load(args.norm); g_norm = tuple(nz[k].astype(float) for k in ("x_mean", "x_std", "u_scale"))
    d = np.load(args.data)[args.skip:args.skip + args.n, :, 2:].astype(float)
    T = d.shape[1]; ks = [k for k in (1, 2, 5, 10, 15, 20, 30) if k < T]
    vmax = np.abs(d[:, :, 2:4]).max(2).max(1)
    subsets = [("ALL trajectories", np.ones(len(d), bool)), ("slow (max|v| <= 1 m/s)", vmax <= 1.0),
               ("fast (max|v| > 5 m/s)", vmax > 5.0)]

    models, norms = {}, {}
    for spec in args.models:
        name, rest = spec.split("=", 1)
        path, *opts = rest.split(",")
        ck = load_pt(path)
        W = dict(ck["model_dict"])
        norm = (np.zeros(4), np.ones(4), np.ones(2)) if "raw" in opts else (
            tuple(np.asarray(ck[k], float) for k in ("x_mean", "x_std", "u_scale")) if "x_std" in ck else g_norm)
        bg = "analytic" if "analytic" in opts else ck.get("bg_mode")
        has_B = any(k.startswith(("B_bilinear", "B.")) or k in ("Bp", "B_full") for k in W)
        if not has_B:                           # the authors' autonomous DKN: only enc + A.  B_p is built by hand
            W["Bp"] = norm[2] * args.dt / norm[1][:2]
            bg = bg if bg in ("analytic", "zero") else "zero"
        models[name] = Koopman(W, bg); norms[name] = norm
    print(f"data {d.shape}; models: " + ", ".join(f"{n} ({m.kind}, {m.n_params} params, rho(A)={m.spectral_radius():.4f})" for n, m in models.items()))

    for title, mask in subsets:
        print(f"\n=== {title}: {mask.sum()} trajectories ({100 * mask.mean():.0f}%)   open-loop RMSE, physical units [p1(m) p2(rad) xdot(m/s) ydot(m/s)]")
        base = {k: np.sqrt(((d[mask][:, 0, :4] - d[mask][:, k, :4]) ** 2).mean(0)) for k in ks}
        res = {n: evaluate(m, d[mask], norms[n], ks) for n, m in models.items()}
        for k in ks:
            print(f"  k={k:2d}  do-nothing {base[k]}")
            for n in models:
                print(f"        {n:10s} {res[n][k]}")

    print("\n=== speed of one model step (batch of 1, numpy, this machine)")
    for n, m in models.items():
        xm_, xs_, us_ = norms[n]
        xi = m.lift((d[0, 0, :4] - xm_) / xs_); u = d[0, 0, 4:] / us_; t0 = time.perf_counter()
        for _ in range(2000): m.step(xi, u)
        print(f"  {n:10s} {(time.perf_counter() - t0) / 2000 * 1e6:.1f} us")


if __name__ == "__main__":
    main()

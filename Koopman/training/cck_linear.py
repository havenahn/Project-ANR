#!/usr/bin/env python
"""Control-Coherent Koopman (CCK) LINEAR model for the planar pusher  (O'Neill et al., Nat. Commun. 2026).

    z_{k+1} = A z_k + B u_k ,      z = [ p ; g ] = [ p1, p2 | xdot, ydot, enc(x) ]   (xi in networkarch.py)

  * A   : Koopman matrix of the AUTONOMOUS system (pusher not driven).  Learned together with the encoder (DKN).
  * B_p : predetermined.  The pusher coordinates p1, p2 are integrators of the inputs, so
          p(k+1) = p(k) + dt * u     ->  in normalized coordinates  B_p = diag(u_scale * dt / x_std[:2]).
  * B_g : "embedding compensation" (paper Eq. 14-18).  Three options (--bg_mode):
          zero      B_g = 0                                (what the authors' released MPC script does)
          analytic  B_g = A_gp A_pp^-1 B_p                 (paper Eq. 18, computed from A, nothing extra to learn)
          free      B_g learned from data                  (paper Eq. 19: B_p fixed, B_g fitted)

Loss (paper Eq. 31): alpha_obs * L_obs + alpha_state * L_state, no reconstruction loss, state is part of the lift.
Multi-step, same stabilisers as training.py (relative eta loss, eta_reg, curriculum, clipping, best-val checkpoint).

Data: [N, T, 8] files from GenerateData_*.py (x, y, p1, p2, xdot, ydot, u1, u2).  Zero-control files (u = 0) are
the paper's autonomous system S_A;  controlled files also work (B u is then part of the prediction).
Use the SAME norm.npz as the bilinear model so the two models are compared in the same coordinates.

    python cck_linear.py --norm norm.npz --data ../data/zero/Fx_31_*_zero*.npy --bg_mode analytic --tag cck_zero
    python cck_linear.py --norm norm.npz --data ../data/zero/*.npy ../data/Fx_31_50001_0_file0.npy --bg_mode analytic --tag cck_mix
"""
import argparse
import copy
import glob
import time
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


class CCKNet(nn.Module):
    """enc: 4 -> 32 x6 -> 100 (same as networkarch.NeuralNetwork), A: 104 x 104 (no bias).  Same parameter names
    (enc.*, A.weight) as the authors' networks, so checkpoints are interchangeable."""

    def __init__(self, N_x=4, N_h=32, N_e=100, bg_mode="analytic", Bp=(0.15, 0.07)):
        super().__init__()
        assert bg_mode in ("zero", "analytic", "free")
        self.D_x, self.D_e, self.bg_mode = N_x, N_e, bg_mode
        D_xi = N_x + N_e
        layers = [nn.Linear(N_x, N_h), nn.ReLU()]
        for _ in range(5):
            layers += [nn.Linear(N_h, N_h), nn.ReLU()]
        layers += [nn.Linear(N_h, N_e)]
        self.enc = nn.Sequential(*layers)
        self.A = nn.Linear(D_xi, D_xi, bias=False)
        with torch.no_grad():                    # pusher stays where it is without input: A_pp = I (also keeps A_pp invertible for B_g)
            self.A.weight[:2, :2] = torch.eye(2)
            self.A.weight[:2, 2:] = 0.0
        self.register_buffer("Bp", torch.tensor(list(Bp), dtype=torch.float32))      # diagonal of B_p (2,)
        if bg_mode == "free":
            self.Bg = nn.Parameter(torch.zeros(D_xi - 2, 2))

    def B_matrix(self):
        """Full control matrix, (D_xi, 2).  Rows 0-1 are the pusher p1, p2."""
        Bp = torch.diag(self.Bp)
        if self.bg_mode == "zero":
            Bg = torch.zeros(self.D_x + self.D_e - 2, 2, device=Bp.device)
        elif self.bg_mode == "free":
            Bg = self.Bg
        else:   # analytic: G = A_gp A_pp^-1 ,  B_g = G B_p      (X A_pp = A_gp  ->  X = solve(A_pp^T, A_gp^T)^T)
            W = self.A.weight
            App, Agp = W[:2, :2], W[2:, :2]
            G = torch.linalg.solve(App.T, Agp.T).T
            Bg = G @ Bp
        return torch.cat([Bp, Bg], dim=0)

    def forward(self, x, ctrl):
        xi = torch.cat((x, self.enc(x)), 1)
        return self.ldm(xi, ctrl)

    def ldm(self, xi, ctrl):
        xi_tp1 = self.A(xi) + ctrl @ self.B_matrix().T
        return xi_tp1[:, :self.D_x], xi_tp1[:, self.D_x:]


def reset_p_rows(model):
    """Autonomous system S_A: the pusher does not move without input -> p(k+1) = p(k): A_pp = I, A_pg = 0."""
    with torch.no_grad():
        model.A.weight[:2, :2] = torch.eye(2, device=model.A.weight.device)
        model.A.weight[:2, 2:] = 0.0


def rel_eta_loss(target, pred, loss_fn):
    return loss_fn(target, pred) / (target.pow(2).mean() + 1.0)


def step(model, batch, loss_fn, n_x, alpha_state, alpha_obs, time_weight, eta_reg, rows=None, training=False):
    data = batch[0].to(device)
    if rows is not None:
        data = data[:, :rows]
    x, u = data[:, :, :n_x], data[:, :, n_x:]
    T = x.shape[1]

    def enc_t(v):
        with torch.no_grad():
            return model.enc(v)

    x_hat, eta_hat = model(x[:, 0], u[:, 0])
    ls = loss_fn(x[:, 1], x_hat)
    lo = rel_eta_loss(enc_t(x[:, 1]), eta_hat, loss_fn)
    xi = torch.cat((x_hat, eta_hat), 1)
    wsum = 1.0
    for k in range(T - 2):
        x_hat, eta_hat = model.ldm(xi, u[:, k + 1])
        xi = torch.cat((x_hat, eta_hat), 1)
        w = time_weight ** (k + 1)
        wsum += w
        ls = ls + w * loss_fn(x[:, k + 2], x_hat)
        lo = lo + w * rel_eta_loss(enc_t(x[:, k + 2]), eta_hat, loss_fn)
    ls, lo = ls / wsum, lo / wsum
    total = alpha_state * ls + alpha_obs * lo
    if training and eta_reg > 0:
        total = total + eta_reg * model.enc(x[:, 0]).pow(2).mean()
    return total, ls


@torch.no_grad()
def rollout_report(model, loader, n_x, ks=(1, 2, 5, 10, 15, 20, 30)):
    model.eval()
    se_m = se_p = None
    n = 0
    for batch in loader:
        d = batch[0].to(device)
        x, u = d[:, :, :n_x], d[:, :, n_x:]
        T = x.shape[1]
        if se_m is None:
            se_m = torch.zeros(T - 1, n_x, device=device)
            se_p = torch.zeros(T - 1, n_x, device=device)
        xh, eh = model(x[:, 0], u[:, 0])
        xi = torch.cat((xh, eh), 1)
        se_m[0] += ((xh - x[:, 1]) ** 2).sum(0)
        se_p[0] += ((x[:, 0] - x[:, 1]) ** 2).sum(0)
        for k in range(1, T - 1):
            xh, eh = model.ldm(xi, u[:, k])
            xi = torch.cat((xh, eh), 1)
            se_m[k] += ((xh - x[:, k + 1]) ** 2).sum(0)
            se_p[k] += ((x[:, 0] - x[:, k + 1]) ** 2).sum(0)
        n += d.shape[0]
    rm, rp = (se_m / n).sqrt().cpu().numpy(), (se_p / n).sqrt().cpu().numpy()
    print("    open-loop k-step RMSE [p1 p2 xdot ydot] (normalized)   model | do-nothing")
    for k in ks:
        if k <= rm.shape[0]:
            print(f"      k={k:2d}: {rm[k - 1]} | {rp[k - 1]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--norm", required=True, help="norm.npz of the bilinear model (x_mean, x_std, u_scale)")
    ap.add_argument("--data", nargs="+", required=True, help="file names or globs; all are concatenated")
    ap.add_argument("--n_per_file", type=int, default=0, help="use only the first N trajectories of each file (0 = all)")
    ap.add_argument("--bg_mode", choices=["zero", "analytic", "free"], default="analytic")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--curriculum", type=int, default=None, help="epochs over which the loss horizon grows 5 -> all rows (default epochs//2)")
    ap.add_argument("--start_rows", type=int, default=5)
    ap.add_argument("--alpha_state", type=float, default=3.0, help="weight of the state loss (authors' code: 3)")
    ap.add_argument("--alpha_obs", type=float, default=1.0, help="weight of the observable loss (authors' code: 1)")
    ap.add_argument("--time_weight", type=float, default=0.97)
    ap.add_argument("--eta_reg", type=float, default=1e-3)
    ap.add_argument("--dt", type=float, default=0.125)
    ap.add_argument("--free_p_rows", action="store_true", help="do NOT force the pusher rows of A to [I, 0] (default: forced, as S_A requires)")
    ap.add_argument("--tag", default="model_cck")
    args = ap.parse_args()
    np.set_printoptions(precision=4, suppress=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    nz = np.load(args.norm)
    x_mean, x_std, u_scale = (nz[k].astype(np.float32) for k in ("x_mean", "x_std", "u_scale"))
    files = sorted({f for pat in args.data for f in glob.glob(pat)})
    assert files, f"no files match {args.data}"
    parts = []
    for f in files:
        d = np.load(f)
        if args.n_per_file > 0:
            d = d[:args.n_per_file]
        d = d[:, :, 2:].astype(np.float32)               # [p1, p2, xdot, ydot, u1, u2]
        print(f"  {f}: {d.shape[0]} trajectories x {d.shape[1]} rows, mean|u| = {np.abs(d[:, :, 4:]).mean():.4g}")
        parts.append(d)
    T = min(p.shape[1] for p in parts)
    data = np.concatenate([p[:, :T] for p in parts], axis=0)
    n_x = 4
    norm_data = np.concatenate([(data[:, :, :n_x] - x_mean) / x_std, data[:, :, n_x:] / u_scale], axis=2).astype(np.float32)
    print("normalized data:", norm_data.shape, " max|x_n| =", np.abs(norm_data[:, :, :n_x]).max(), " (velocity rows are tiny in zero-control data)")

    Bp = (u_scale * args.dt / x_std[:2]).tolist()
    print("B_p (normalized) =", Bp)
    model = CCKNet(N_x=n_x, N_h=32, N_e=100, bg_mode=args.bg_mode, Bp=Bp).to(device)

    ds = torch.utils.data.TensorDataset(torch.from_numpy(norm_data))
    n_tr = int(0.6 * len(ds))
    gen = torch.Generator().manual_seed(SEED)
    tr, va = torch.utils.data.random_split(ds, [n_tr, len(ds) - n_tr], generator=gen)
    tl = torch.utils.data.DataLoader(tr, batch_size=args.batch_size, shuffle=True)
    vl = torch.utils.data.DataLoader(va, batch_size=args.batch_size, shuffle=False)

    loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1.0 / max(args.epochs, 1)))
    curriculum = args.curriculum if args.curriculum is not None else args.epochs // 2
    best, best_state = float("inf"), copy.deepcopy(model.state_dict())
    hist = {"tr": [], "va": []}

    def save(path):
        torch.save({"model_dict": model.state_dict(), "bg_mode": args.bg_mode,
                    "x_mean": torch.tensor(x_mean), "x_std": torch.tensor(x_std), "u_scale": torch.tensor(u_scale)}, path)

    t0 = time.time()
    try:
        for t in range(args.epochs):
            rows = T if curriculum <= 0 else int(round(args.start_rows + (T - args.start_rows) * min(1.0, t / curriculum)))
            model.eval()
            with torch.no_grad():
                v = np.mean([step(model, b, loss_fn, n_x, args.alpha_state, args.alpha_obs, args.time_weight, 0.0)[1].item() for b in vl])
            model.train()
            tot = []
            for b in tl:
                loss, _ = step(model, b, loss_fn, n_x, args.alpha_state, args.alpha_obs, args.time_weight, args.eta_reg, rows=rows, training=True)
                if not torch.isfinite(loss):
                    opt.zero_grad()
                    continue
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                if not args.free_p_rows:
                    reset_p_rows(model)
                tot.append(loss.item())
            sched.step()
            hist["tr"].append(np.mean(tot) if tot else np.nan)
            hist["va"].append(v)
            if v < best:
                best, best_state = v, copy.deepcopy(model.state_dict())
            with torch.no_grad():
                rho = torch.linalg.eigvals(model.A.weight).abs().max().item()
            print(f"[{t + 1}] rows={rows} rho(A)={rho:.4f} train {hist['tr'][-1]:.4f}  val state loss {v:.6f}  ({time.time() - t0:.0f}s)")
            if t % 5 == 0 or t == args.epochs - 1:
                rollout_report(model, vl, n_x)
            if t > 0 and t % 50 == 0:
                save(f"{args.tag}_{t}.pt")
    except KeyboardInterrupt:
        print("stopped by keyboard interrupt; saving what we have")

    save(f"{args.tag}_last.pt")
    model.load_state_dict(best_state)
    save(f"{args.tag}.pt")
    print(f"saved {args.tag}.pt (best val state loss {best:.6f}) and {args.tag}_last.pt")
    print("B_p:\n", model.B_matrix()[:2].detach().cpu().numpy())
    print("|B_g| max:", model.B_matrix()[2:].abs().max().item())
    rollout_report(model, vl, n_x)
    fig, ax = plt.subplots()
    ax.semilogy(hist["tr"], label="train")
    ax.semilogy(hist["va"], label="validation (state, full horizon)")
    ax.legend()
    ax.set_xlabel("epoch")
    fig.savefig(f"{args.tag}_losses.png")


if __name__ == "__main__":
    main()

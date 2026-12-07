"""ANR (adjoint-based neural regulator) on top of a frozen, NORMALIZED bilinear
Koopman model.

Everything here lives in normalized coordinates:
    x_n = (x - x_mean) / x_std          (state: p1, p2, xdot, ydot)
    u_n = u / u_scale                   (control: |u_n| <= 1 is the range the
                                         Koopman model was trained on)
Costates:  CoNN(x_n - x_ref_n) -> lambda_1 ... lambda_N      [B, N, D_xi]
Control:   u_i = clamp( -1/2 R^-1 G(xi_i)^T lambda_{i+1} , -u_limit, u_limit )
           (clamp = Hamiltonian minimisation over the box |u_n| <= u_limit)
Dynamics:  xi_{i+1} = A xi_i + G(xi_i) u_i          (xi is CARRIED FORWARD)
"""
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from config import beta
from koopman_dynamics import KOOPMAN_REPO
from linear_koopman import load_linear_koopman          # CHANGED: linear model instead of the bilinear one

LINEAR_CHECKPOINT = KOOPMAN_REPO.parent / "training" / "cck_free.pt"   # CHANGED

BASE_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# Koopman model
# ----------------------------------------------------------------------------
def load_frozen_koopman():
    model, device, norm = load_linear_koopman(LINEAR_CHECKPOINT)   # CHANGED
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, device, norm


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def check_finite(name, x):
    if not torch.isfinite(x).all():
        raise RuntimeError(
            f"Non-finite value in {name}: NaN={torch.isnan(x).sum().item()}, "
            f"Inf={torch.isinf(x).sum().item()}"
        )


# ----------------------------------------------------------------------------
# Data / network
# ----------------------------------------------------------------------------
class InitialStateDataset(Dataset):
    def __init__(self, initial_states):
        self.initial_states = torch.tensor(initial_states, dtype=torch.float32)

    def __len__(self):
        return len(self.initial_states)

    def __getitem__(self, idx):
        return self.initial_states[idx]


class CoNN(nn.Module):
    """Maps the (normalized) state error to lambda_1 ... lambda_N."""

    def __init__(self, prediction_horizon, state_dim=4, lifted_dim=104):
        super().__init__()
        self.prediction_horizon = prediction_horizon
        self.state_dim = state_dim
        self.lifted_dim = lifted_dim

        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 512)
        self.fc3 = nn.Linear(512, 128)
        self.fc4 = nn.Linear(128, prediction_horizon * lifted_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        # costates[:, i] is lambda_{i+1}, the one used for u_i
        return x.view(-1, self.prediction_horizon, self.lifted_dim)


# ----------------------------------------------------------------------------
# Core: control from costate + planning rollout (used by training AND deployment)
# ----------------------------------------------------------------------------
def control_from_costate(G, lam, r_diag, u_limit):
    """u = -1/2 R^-1 G^T lambda, clamped to the box (constrained Hamiltonian min.)."""
    Gt_lam = torch.bmm(G.transpose(1, 2), lam.unsqueeze(-1)).squeeze(-1)
    u = -0.5 * Gt_lam / r_diag
    if u_limit is not None:
        u = u.clamp(-u_limit, u_limit)
    return u


def rollout_plan(koopman_model, xi0, costates, x_ref, q_diag, r_diag, u_limit, n_steps):
    """Roll the Koopman model forward n_steps from xi0.

    costates=None  -> zero control (baseline).
    Returns dict with stage cost [B], terminal error [B,P], x_traj [B,n+1,P],
    u_traj [B,n,2], xi_first (xi after the first step) and xi_last.
    """
    P = koopman_model.D_x
    D = xi0.shape[1]
    xi = xi0
    stage = xi0.new_zeros(xi0.shape[0])
    xs = [xi[:, :P]]
    us = []
    xi_first = None

    for i in range(n_steps):
        G = koopman_model.B_bilinear(xi).reshape(-1, D, 2)
        if costates is None:
            u = xi.new_zeros(xi.shape[0], 2)
        else:
            u = control_from_costate(G, costates[:, i, :], r_diag, u_limit)

        err = xi[:, :P] - x_ref
        stage = stage + (q_diag * err ** 2).sum(1) + (r_diag * u ** 2).sum(1)

        xi = koopman_model.A(xi) + torch.bmm(G, u.unsqueeze(-1)).squeeze(-1)
        if i == 0:
            xi_first = xi
        xs.append(xi[:, :P])
        us.append(u)

    return {
        "stage": stage,
        "terminal_err": xi[:, :P] - x_ref,
        "x_traj": torch.stack(xs, dim=1),
        "u_traj": torch.stack(us, dim=1),
        "xi_first": xi_first,
        "xi_last": xi,
    }


def lift(koopman_model, x_n):
    return torch.cat((x_n, koopman_model.enc(x_n)), dim=1)


@torch.no_grad()
def plan_cost(anr_model, koopman_model, states_n, x_ref, q_diag, r_diag, h, u_limit,
              zero_control=False):
    """Open-loop N-step plan cost from each state (ANR vs zero control)."""
    xi0 = lift(koopman_model, states_n)
    costates = None if zero_control else anr_model(states_n - x_ref)
    out = rollout_plan(koopman_model, xi0, costates, x_ref, q_diag, r_diag, u_limit,
                       anr_model.prediction_horizon)
    total = out["stage"] + (h * q_diag * out["terminal_err"] ** 2).sum(1)
    sat = 0.0
    if u_limit is not None and not zero_control:
        sat = (out["u_traj"].abs() >= u_limit - 1e-6).float().mean().item()
    return total.mean().item(), out["terminal_err"].norm(dim=1).mean().item(), sat


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train_network(
    train_states_n,
    eval_states_n,
    koopman_model,
    device,
    x_ref_n,
    n,
    h,
    q,
    r,
    model_save_path,
    u_limit=1.0,
    batch_size=128,
    epochs=50,
    lr=1e-3,
    grad_clip=10.0,
    eval_every=5,
):
    P = koopman_model.D_x
    D = koopman_model.D_x + koopman_model.D_e
    if P != 4:
        raise ValueError(f"Expected 4 physical states, got D_x={P}.")

    dataset = InitialStateDataset(train_states_n)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    eval_states = torch.as_tensor(eval_states_n, dtype=torch.float32, device=device)

    model = CoNN(n, state_dim=P, lifted_dim=D).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    q_diag = torch.tensor(q, dtype=torch.float32, device=device)
    r_diag = torch.tensor(r, dtype=torch.float32, device=device)
    x_ref = torch.as_tensor(x_ref_n, dtype=torch.float32, device=device)

    for epoch in range(epochs):
        model.train()
        sums = {"loss": 0.0, "stage": 0.0, "term": 0.0, "lam": 0.0}

        for x0 in dataloader:
            optimizer.zero_grad()
            x0 = x0.to(device)

            with torch.no_grad():
                xi0 = lift(koopman_model, x0)

            costates = model(x0 - x_ref)           # [B, N, D]
            check_finite("costates", costates)

            out = rollout_plan(koopman_model, xi0, costates, x_ref, q_diag, r_diag,
                               u_limit, n)

            L_stage = out["stage"].mean()
            L_terminal = (h * q_diag * out["terminal_err"] ** 2).sum(1).mean()
            L_lambda = costates.abs().sum(dim=(1, 2)).mean()      # ||Lambda||_{1,1}

            loss = L_stage + L_terminal + beta * L_lambda
            check_finite("loss", loss)

            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            sums["loss"] += loss.item()
            sums["stage"] += L_stage.item()
            sums["term"] += L_terminal.item()
            sums["lam"] += L_lambda.item()

        k = len(dataloader)
        msg = (f"Epoch [{epoch + 1}/{epochs}] loss {sums['loss'] / k:.4f} | "
               f"stage {sums['stage'] / k:.4f} terminal {sums['term'] / k:.4f} "
               f"lambda_L1 {sums['lam'] / k:.4f}")

        if epoch % eval_every == 0 or epoch == epochs - 1:
            model.eval()
            c_anr, e_anr, sat = plan_cost(model, koopman_model, eval_states, x_ref,
                                          q_diag, r_diag, h, u_limit)
            c_zero, e_zero, _ = plan_cost(model, koopman_model, eval_states, x_ref,
                                          q_diag, r_diag, h, u_limit, zero_control=True)
            msg += (f"\n    held-out plan cost: ANR {c_anr:.3f} vs zero-control {c_zero:.3f} | "
                    f"terminal |e|: ANR {e_anr:.3f} vs zero {e_zero:.3f} | "
                    f"saturated controls {100 * sat:.1f}%")
        print(msg)

    model_save_path = Path(model_save_path)
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_dict": model.state_dict(),
            "prediction_horizon": n,
            "x_ref_n": x_ref.cpu(),
            "q": list(q), "r": list(r), "h": h, "u_limit": u_limit,
        },
        model_save_path,
    )
    print(f"Model saved to {model_save_path.resolve()}")

    model.eval()
    return model


# ----------------------------------------------------------------------------
# Closed-loop simulation, Koopman model as the plant (xi is carried forward)
# ----------------------------------------------------------------------------
@torch.no_grad()
def receding_horizon_rollout(
    anr_model, koopman_model, initial_states_n, x_ref, q_diag, r_diag, u_limit,
    control_steps, device, plan=True, relift=False, zero_control=False,
    return_plan=False,
):
    """Every control step: CoNN(x_k - x_ref) -> N-step plan (as in training)
    -> apply ONLY the first control -> xi_{k+1} from the Koopman model.

    relift=False (default): carry xi forward (Koopman model is the plant).
    relift=True : re-encode xi = [x, enc(x)] each step (use for a real plant).
    plan=False  : skip the planning loop beyond the first step (same u_0).
    All quantities are normalized.
    """
    P = koopman_model.D_x
    N = anr_model.prediction_horizon
    x0 = torch.as_tensor(initial_states_n, dtype=torch.float32, device=device)
    if x0.ndim == 1:
        x0 = x0.unsqueeze(0)
    xi = lift(koopman_model, x0)

    states = [xi[:, :P].clone()]
    controls, plan_x, plan_u = [], [], []

    for _ in range(control_steps):
        if relift:
            xi = lift(koopman_model, xi[:, :P])
        costates = None if zero_control else anr_model(xi[:, :P] - x_ref)
        out = rollout_plan(koopman_model, xi, costates, x_ref, q_diag, r_diag, u_limit,
                           N if plan else 1)
        controls.append(out["u_traj"][:, 0].clone())
        xi = out["xi_first"]
        if not torch.isfinite(xi).all():
            raise RuntimeError("Non-finite state in closed-loop rollout.")
        states.append(xi[:, :P].clone())
        if return_plan and plan:
            plan_x.append(out["x_traj"])
            plan_u.append(out["u_traj"])

    states = torch.stack(states, dim=1)
    controls = torch.stack(controls, dim=1)
    if return_plan and plan:
        return states, controls, torch.stack(plan_x, dim=1), torch.stack(plan_u, dim=1)
    return states, controls


# ----------------------------------------------------------------------------
# Validation on the TRUE physics (closed form of planar_pusher.dynamics_bodyu)
# The plant only returns x, so here the state is re-lifted every step.
# Constants from GenerateData_main.py; sample time is 0.125 s (linspace spacing).
# ----------------------------------------------------------------------------
DT, MASS, TABLE_FRIC, K_CONTACT, R_BLOCK = 0.125, 0.827, 0.35, 1000.0, 0.08


def physics_step(x, u):
    """x = [p1, p2, xdot, ydot], u = [u1, u2] in PHYSICAL units."""
    p1, p2, vx, vy = x.unbind(1)
    u1, u2 = u.unbind(1)
    a = TABLE_FRIC / MASS
    e = math.exp(-a * DT)
    pen = torch.clamp(R_BLOCK - (p1 + 0.5 * u1 * DT), min=0.0)
    ph = p2 + 0.5 * u2 * DT
    fx = K_CONTACT * pen * torch.cos(ph) / MASS
    fy = K_CONTACT * pen * torch.sin(ph) / MASS
    return torch.stack(
        [p1 + u1 * DT, p2 + u2 * DT,
         vx * e + fx / a * (1 - e), vy * e + fy / a * (1 - e)], dim=1)


@torch.no_grad()
def physics_closed_loop(anr_model, koopman_model, norm, x0_phys, x_ref, q_diag, r_diag,
                        u_limit, control_steps, zero_control=False):
    x = x0_phys.clone()
    xs, us = [x], []
    for _ in range(control_steps):
        x_n = (x - norm["x_mean"]) / norm["x_std"]
        xi = lift(koopman_model, x_n)                       # re-lift: plant gives only x
        costates = None if zero_control else anr_model(x_n - x_ref)
        out = rollout_plan(koopman_model, xi, costates, x_ref, q_diag, r_diag, u_limit, 1)
        u_n = out["u_traj"][:, 0]
        x = physics_step(x, u_n * norm["u_scale"])
        xs.append(x)
        us.append(u_n)
    return torch.stack(xs, dim=1), torch.stack(us, dim=1)


def print_error_curve(name, states_n, x_ref, steps=(0, 5, 10, 20, 30)):
    e = (states_n - x_ref).norm(dim=2).mean(0)              # [T+1]
    vals = "  ".join(f"t={s}: {e[min(s, len(e) - 1)].item():.3f}" for s in steps)
    print(f"  {name:28s} mean |x_n - x_ref|  {vals}")


# ----------------------------------------------------------------------------
if __name__ == '__main__':
    seed = 0
    set_seed(seed)

    n = 15                      # prediction horizon (Koopman model is reliable for ~4-10 steps)
    h = 50                      # terminal cost coefficient
    q = [10.0, 10.0, 10.0, 10.0]
    r = [1.0, 1.0]
    u_limit = None               # |u_n| <= 1  <=>  u1 in +-0.01, u2 in +-0.5 (data range)
    epochs = 100
    control_steps = 30          # closed-loop test length

    # Goal in PHYSICAL units: pusher just out of contact (p1 >= 0.08), p2 = 0, block at rest.
    # (p1 = 0 is outside the data and physically impossible.)  <-- change if your goal differs
    X_REF_PHYS = [0.085, 0.0, 0.0, 0.0]

    koopman_model, device, norm = load_frozen_koopman()
    x_mean, x_std = norm["x_mean"].cpu().numpy(), norm["x_std"].cpu().numpy()
    x_ref_n = (np.array(X_REF_PHYS, dtype=np.float32) - x_mean) / x_std
    print("x_ref (normalized):", x_ref_n)

    # Sample ANR start states from the first ANR_ROWS rows of the data the Koopman model was trained on.
    # (30-step data: later rows contain big velocities / strongly pushed pusher positions that a
    #  start state would not normally have, so only the early rows are used.)
    DATA_PATH = KOOPMAN_REPO.parent / "data" / "Fx_31_50001_0_file0.npy"   # <- the NEW long data file
    ANR_ROWS = 5
    data = np.load(DATA_PATH)
    states_phys = data[:, :ANR_ROWS, 2:6].reshape(-1, 4)       # p1, p2, xdot, ydot
    states_n = ((states_phys - x_mean) / x_std).astype(np.float32)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(states_n))
    train_states = states_n[perm[:20000]]
    eval_states = states_n[perm[20000:20500]]
    print("train states:", train_states.shape, " eval states:", eval_states.shape)
    print("normalized min:", train_states.min(0), " max:", train_states.max(0))

    model_dir = BASE_DIR / "model_linear"          # CHANGED: separate folder, the bilinear ANR files stay untouched
    model_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = model_dir / f"anr_linear_N{n}_h{h}_seed_{seed}_e{epochs}.pth"   # CHANGED name

    anr_model = train_network(
        train_states, eval_states, koopman_model, device, x_ref_n,
        n, h, q, r, model_save_path,
        u_limit=u_limit, epochs=epochs, lr=1e-3,
    )

    # ---------------- closed-loop tests ----------------
    q_diag = torch.tensor(q, dtype=torch.float32, device=device)
    r_diag = torch.tensor(r, dtype=torch.float32, device=device)
    x_ref = torch.as_tensor(x_ref_n, dtype=torch.float32, device=device)
    test_n = torch.as_tensor(eval_states[:200], device=device)

    print("\n=== Closed loop, Koopman model as plant (xi carried forward) ===")
    s_anr, c_anr = receding_horizon_rollout(
        anr_model, koopman_model, test_n, x_ref, q_diag, r_diag, u_limit,
        control_steps, device)
    s_zero, _ = receding_horizon_rollout(
        anr_model, koopman_model, test_n, x_ref, q_diag, r_diag, u_limit,
        control_steps, device, zero_control=True)
    print_error_curve("ANR", s_anr, x_ref)
    print_error_curve("zero control", s_zero, x_ref)

    print("\n=== Closed loop on the TRUE physics plant (validation) ===")
    x0_phys = test_n * norm["x_std"] + norm["x_mean"]
    p_anr, pu_anr = physics_closed_loop(
        anr_model, koopman_model, norm, x0_phys, x_ref, q_diag, r_diag, u_limit,
        control_steps)
    p_zero, _ = physics_closed_loop(
        anr_model, koopman_model, norm, x0_phys, x_ref, q_diag, r_diag, u_limit,
        control_steps, zero_control=True)
    to_n = lambda s: (s - norm["x_mean"]) / norm["x_std"]
    print_error_curve("ANR", to_n(p_anr), x_ref)
    print_error_curve("zero control", to_n(p_zero), x_ref)

    # save physical-unit results for the first 8 test states
    rollout_path = model_dir / f"rhc_linear_N{n}_seed_{seed}.npz"
    np.savez_compressed(
        rollout_path,
        initial_states_phys=x0_phys[:8].cpu().numpy(),
        koopman_states_phys=(s_anr[:8] * norm["x_std"] + norm["x_mean"]).cpu().numpy(),
        koopman_controls_phys=(c_anr[:8] * norm["u_scale"]).cpu().numpy(),
        physics_states_phys=p_anr[:8].cpu().numpy(),
        physics_controls_phys=(pu_anr[:8] * norm["u_scale"]).cpu().numpy(),
        x_ref_phys=np.array(X_REF_PHYS, dtype=np.float32),
    )
    print(f"Saved {rollout_path.resolve()}")

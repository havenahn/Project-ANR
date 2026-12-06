#!/usr/bin/env python
import sys
sys.path.append('../')
from collections.abc import Callable
import copy
import numpy as np
import torch
import matplotlib.pyplot as plt
from networkarch import NeuralNetwork

np.set_printoptions(precision=4, suppress=True)

dtype = torch.FloatTensor
device = 'cuda' if torch.cuda.is_available() else 'cpu'
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)


class L3():
    """Bilinear Koopman trainer.

    Expects data of shape [N, T, n_x + n_u] that is ALREADY NORMALIZED
    (see training.py). Row k holds (x_k, u_k); u_k drives x_k -> x_{k+1}.
    """

    def __init__(self, N_x=1, N_z=16, N_e=10, epochs=50, batch_size=256,
                 lr=1e-3, lr_final_ratio=0.01, eta_weight=1.0, time_weight=0.97,
                 retrain: bool = True, log_every=5,
                 curriculum_epochs=0, start_rows=5,
                 rho_weight=10.0, rho_target=1.0, grad_clip=5.0, eta_reg=1e-3, eta_loss='relative'):
        self.n_x = N_x
        self.n_z = N_z
        self.n_e = N_e
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.lr_final_ratio = lr_final_ratio      # lr decays exponentially to lr * ratio
        self.eta_weight = eta_weight              # was 100 before
        self.time_weight = time_weight
        self.retrain = retrain
        self.log_every = log_every
        # --- long-horizon training
        self.curriculum_epochs = curriculum_epochs   # epochs over which the loss horizon grows start_rows -> all rows (0 = full horizon from the start)
        self.start_rows = start_rows
        self.rho_weight = rho_weight                 # penalty on the spectral radius of A (kills the spurious unstable mode)
        self.rho_target = rho_target                 # rho(A) above this is penalized
        self.grad_clip = grad_clip
        self.eta_loss_mode = eta_loss                # 'relative' (scale-free) or 'absolute' (plain MSE, the original)
        self.eta_reg = eta_reg                       # soft cap on the size of the latent eta = enc(x) (it exploded to |eta|~100 in the first 30-step run)
        self.optimizer = None
        self.model_fn = 'model'
        self.model = None
        self.norm = None                          # dict of tensors: x_mean, x_std, u_scale

    # ------------------------------------------------------------------ loss
    @staticmethod
    def _enc_target(model, x):
        # Target for the eta loss: no gradient through the target encoder.
        with torch.no_grad():
            return model.enc(x)

    def _eta_loss(self, target, pred, loss_fn):
        """'relative': MSE / (mean(target^2) + 1). Close to the plain MSE while |eta| ~ 1,
        but cannot swamp the state loss if |eta| grows.  'absolute': plain MSE (original)."""
        if self.eta_loss_mode == 'absolute':
            return loss_fn(target, pred)
        return loss_fn(target, pred) / (target.pow(2).mean() + 1.0)

    def step(self, batch, model: torch.nn.Module, loss_fn: Callable, rows=None):
        data = batch[0].to(device)                # [B, T, n_x + n_u]
        if rows is not None:
            data = data[:, :rows]                 # use only the first `rows` rows (curriculum)
        x = data[:, :, :self.n_x]
        u = data[:, :, self.n_x:]
        T = x.shape[1]

        # 1-step prediction
        x_hat, eta_hat = model(x[:, 0, :], u[:, 0, :])
        loss_state = loss_fn(x[:, 1, :], x_hat)
        loss_eta = self._eta_loss(self._enc_target(model, x[:, 1, :]), eta_hat, loss_fn)
        xi_hat = torch.cat((x_hat, eta_hat), 1)
        wsum = 1.0

        # multi-step prediction (uses every row of the trajectory)
        for k in range(T - 2):
            x_hat, eta_hat = model.ldm(xi_hat, u[:, k + 1, :])
            xi_hat = torch.cat((x_hat, eta_hat), 1)
            w = self.time_weight ** (k + 1)
            wsum += w
            loss_state = loss_state + w * loss_fn(x[:, k + 2, :], x_hat)
            loss_eta = loss_eta + w * self._eta_loss(self._enc_target(model, x[:, k + 2, :]), eta_hat, loss_fn)

        # divide by the sum of weights so the loss scale does not depend on the horizon
        loss_state = loss_state / wsum
        loss_eta = loss_eta / wsum
        total = loss_state + self.eta_weight * loss_eta
        if model.training and self.eta_reg > 0:
            total = total + self.eta_reg * model.enc(x[:, 0, :]).pow(2).mean()
        return total, loss_state

    @staticmethod
    def spectral_radius(model):
        """Largest |eigenvalue| of A (differentiable)."""
        return torch.linalg.eigvals(model.A.weight).abs().max()

    def rows_for_epoch(self, t, T_full):
        if self.curriculum_epochs <= 0:
            return T_full
        frac = min(1.0, t / float(self.curriculum_epochs))
        return int(round(self.start_rows + (T_full - self.start_rows) * frac))

    @torch.no_grad()
    def evaluate_rollout(self, model, loader, ks=(1, 2, 4, 6, 10, 15, 20, 30)):
        """Open-loop k-step RMSE per dimension (normalized units) from row 0,
        vs. the do-nothing baseline x_k = x_0."""
        model.eval()
        se_m = None
        se_p = None
        n = 0
        for batch in loader:
            data = batch[0].to(device)
            x = data[:, :, :self.n_x]
            u = data[:, :, self.n_x:]
            T = x.shape[1]
            if se_m is None:
                se_m = torch.zeros(T - 1, self.n_x, device=device)
                se_p = torch.zeros(T - 1, self.n_x, device=device)
            x_hat, eta_hat = model(x[:, 0, :], u[:, 0, :])
            xi = torch.cat((x_hat, eta_hat), 1)
            se_m[0] += ((x_hat - x[:, 1]) ** 2).sum(0)
            se_p[0] += ((x[:, 0] - x[:, 1]) ** 2).sum(0)
            for k in range(1, T - 1):
                x_hat, eta_hat = model.ldm(xi, u[:, k, :])
                xi = torch.cat((x_hat, eta_hat), 1)
                se_m[k] += ((x_hat - x[:, k + 1]) ** 2).sum(0)
                se_p[k] += ((x[:, 0] - x[:, k + 1]) ** 2).sum(0)
            n += data.shape[0]
        rm = (se_m / n).sqrt().cpu().numpy()
        rp = (se_p / n).sqrt().cpu().numpy()
        print('    open-loop k-step RMSE [p1 p2 xdot ydot] (normalized)   model | do-nothing')
        for k in ks:
            if k <= rm.shape[0]:
                print(f'      k={k:2d}: {rm[k - 1]} | {rp[k - 1]}')
        return rm, rp

    @torch.no_grad()
    def evaluate(self, model, loader):
        """Per-dimension 1-step RMSE (normalized units) of the model vs. the
        'do nothing' baseline x_{k+1} = x_k."""
        model.eval()
        se_model = torch.zeros(self.n_x, device=device)
        se_pers = torch.zeros(self.n_x, device=device)
        n = 0
        for batch in loader:
            data = batch[0].to(device)
            x0 = data[:, 0, :self.n_x]
            x1 = data[:, 1, :self.n_x]
            u0 = data[:, 0, self.n_x:]
            x_hat, _ = model(x0, u0)
            se_model += ((x_hat - x1) ** 2).sum(0)
            se_pers += ((x0 - x1) ** 2).sum(0)
            n += data.shape[0]
        return (se_model / n).sqrt().cpu().numpy(), (se_pers / n).sqrt().cpu().numpy()

    # -------------------------------------------------------------- training
    def _checkpoint(self, model):
        ckpt = {'model_dict': model.state_dict()}
        if self.norm is not None:
            ckpt.update(self.norm)                # x_mean, x_std, u_scale (tensors)
        return ckpt

    def train_model(self, model: torch.nn.Module, Fx_arr: torch.Tensor, title: str = None):
        model.to(device)
        N_train = int(3 * Fx_arr.shape[0] / 5)
        dataset = torch.utils.data.TensorDataset(Fx_arr)
        gen = torch.Generator().manual_seed(seed)
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [N_train, Fx_arr.shape[0] - N_train], generator=gen)

        train_loader = torch.utils.data.DataLoader(
            dataset=train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(
            dataset=val_dataset, batch_size=self.batch_size, shuffle=False)

        loss_fn = torch.nn.MSELoss(reduction='mean')
        n_epochs = self.epochs
        print('learning_rate:', self.lr, ' batch_size:', self.batch_size,
              ' updates/epoch:', len(train_loader), ' total updates:', n_epochs * len(train_loader))
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        optimizer = self.optimizer
        gamma = self.lr_final_ratio ** (1.0 / max(n_epochs, 1))
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

        T_full = Fx_arr.shape[1]
        print('trajectory rows:', T_full, ' curriculum epochs:', self.curriculum_epochs,
              ' rho weight:', self.rho_weight)
        training_losses, training_state_losses = [], []
        validation_losses, validation_state_losses = [], []
        best_val = float('inf')
        best_state = copy.deepcopy(model.state_dict())

        try:
            for t in range(n_epochs):
                # validation
                model.eval()
                with torch.no_grad():
                    losses, state_losses = [], []
                    for data_slice in val_loader:
                        loss, state_loss = self.step(data_slice, model, loss_fn)      # validation: ALWAYS the full horizon
                        losses.append(loss.item())
                        state_losses.append(state_loss.item())
                validation_losses.append(np.mean(losses))
                validation_state_losses.append(np.mean(state_losses))

                # training
                model.train()
                rows = self.rows_for_epoch(t, T_full)
                losses, state_losses = [], []
                for data_slice in train_loader:
                    loss, state_loss = self.step(data_slice, model, loss_fn, rows=rows)
                    losses.append(loss.item())
                    state_losses.append(state_loss.item())
                    total = loss
                    if self.rho_weight > 0:
                        rho = self.spectral_radius(model)
                        total = total + self.rho_weight * torch.relu(rho - self.rho_target) ** 2
                    if not torch.isfinite(total):
                        print('    non-finite loss, batch skipped')
                        optimizer.zero_grad()
                        continue
                    optimizer.zero_grad()
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip)
                    optimizer.step()
                training_losses.append(np.mean(losses))
                training_state_losses.append(np.mean(state_losses))
                scheduler.step()

                # validation is ALWAYS the full horizon, so it is comparable across epochs
                if validation_state_losses[-1] < best_val:
                    best_val = validation_state_losses[-1]
                    best_state = copy.deepcopy(model.state_dict())

                with torch.no_grad():
                    rho_now = self.spectral_radius(model).item()
                    eta_rms = model.enc(next(iter(val_loader))[0][:, 0, :self.n_x].to(device)).pow(2).mean().sqrt().item()
                print(f"[{t + 1}] rows={rows} rho(A)={rho_now:.4f} eta_rms={eta_rms:.2f}  Training loss: {training_losses[-1]:.4f}\t "
                      f"Validation loss: {validation_losses[-1]:.6f}\t "
                      f"Validation state loss: {validation_state_losses[-1]:.6f}")

                if t % self.log_every == 0 or t == n_epochs - 1:
                    self.evaluate_rollout(model, val_loader)

                if t % 50 == 0 and t > 0:
                    torch.save(self._checkpoint(model), f'model_{t}.pt')

        except KeyboardInterrupt:
            print('Stopped by keyboard interrupt; saving what we have.')

        # save last + best
        torch.save(self._checkpoint(model), f'{self.model_fn}_last.pt')
        model.load_state_dict(best_state)
        torch.save(self._checkpoint(model), f'{self.model_fn}.pt')   # best validation
        print(f'Saved {self.model_fn}.pt (best val state loss {best_val:.6f}) '
              f'and {self.model_fn}_last.pt')
        with torch.no_grad():
            print('final rho(A) of model.pt:', self.spectral_radius(model).item())
        self.evaluate_rollout(model, val_loader)

        self.plot_losses(training_losses, validation_losses, title='Full Losses')
        self.plot_losses(training_state_losses, validation_state_losses, title='State Losses')

        model.eval()
        return model

    def plot_losses(self, training_losses, validation_losses, title=None):
        fig, axs = plt.subplots(1, 1)
        axs.semilogy(range(len(training_losses)), training_losses, label='Training Loss')
        axs.semilogy(range(len(validation_losses)), validation_losses, label='Validation Loss')
        axs.set_xlabel('Epoch')
        axs.set_ylabel('Loss')
        axs.legend()
        if title is not None:
            axs.set_title(title)
            plt.savefig(title + '.png')
        plt.close(fig)

    def learn(self, data: np.array, norm: dict = None):
        """data: [N, T, n_x + n_u] normalized array. norm: dict of torch tensors
        (x_mean, x_std, u_scale) stored inside the checkpoint for later use."""
        data = copy.deepcopy(data)
        data = torch.from_numpy(data).type(dtype)
        self.norm = norm

        if self.model is None:
            self.model = NeuralNetwork(N_x=self.n_x, N_e=self.n_e, N_h=self.n_z)

        if self.retrain:
            self.model = self.train_model(self.model, data).to(device)
        else:
            ckpt = torch.load(f'{self.model_fn}.pt', map_location=device, weights_only=True)
            self.model.load_state_dict(ckpt.get('model_dict', ckpt))
            self.model.to(device).eval()

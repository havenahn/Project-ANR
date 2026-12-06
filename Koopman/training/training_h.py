#!/usr/bin/env python
import argparse
import glob
import time
import numpy as np
import torch
import learn_modules_h as lm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='../data/Fx_31_*_file*.npy', help='glob; several files are concatenated')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--rows', type=int, default=0, help='use only the first N rows of each trajectory (0 = all)')
    ap.add_argument('--curriculum', type=int, default=None,
                    help='epochs over which the loss horizon grows 5 -> all rows (default: half of --epochs)')
    ap.add_argument('--eta_reg', type=float, default=1e-3, help='penalty on mean(eta^2) (keeps the latent from blowing up)')
    ap.add_argument('--rho_weight', type=float, default=0.0, help='spectral-radius penalty weight (0 = off, default)')
    ap.add_argument('--eta_loss', choices=['relative', 'absolute'], default='relative', help='latent loss: scale-free (default) or plain MSE')
    args = ap.parse_args()

    N_states = 4
    num_obs = 100

    files = sorted(glob.glob(args.data))
    assert files, f'no files match {args.data}'
    print('data files:', files)
    data = np.concatenate([np.load(f) for f in files], axis=0)
    print("Data shape:", data.shape)

    # columns after dropping block x, y:  [p1, p2, xdot, ydot, u1, u2]
    rows = args.rows if args.rows > 0 else data.shape[1]
    controlled_data = data[:, :rows, 2:].astype(np.float32)
    print("Controlled data shape:", controlled_data.shape)

    # ---- normalization
    x = controlled_data[:, :, :N_states]
    u = controlled_data[:, :, N_states:]
    x_mean = x.reshape(-1, N_states).mean(0)
    x_std = x.reshape(-1, N_states).std(0)
    u_scale = np.abs(u).reshape(-1, u.shape[-1]).max(0)      # ~[0.01, 0.5] -> u in [-1, 1]
    print("x_mean:", x_mean)
    print("x_std :", x_std)
    print("u_scale:", u_scale)

    normalized = np.concatenate(
        [(x - x_mean) / x_std, u / u_scale], axis=2
    ).astype(np.float32)

    # keep the statistics: the ANR code needs them to work in the same coordinates
    np.savez('norm.npz', x_mean=x_mean, x_std=x_std, u_scale=u_scale)
    norm = {
        'x_mean': torch.tensor(x_mean, dtype=torch.float32),
        'x_std': torch.tensor(x_std, dtype=torch.float32),
        'u_scale': torch.tensor(u_scale, dtype=torch.float32),
    }

    curriculum = args.curriculum if args.curriculum is not None else args.epochs // 2
    lrn = lm.L3(
        N_x=N_states, N_z=32, N_e=num_obs,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        eta_weight=1.0, time_weight=0.97,
        curriculum_epochs=curriculum, start_rows=5,
        rho_weight=args.rho_weight, rho_target=1.0, grad_clip=5.0, eta_reg=args.eta_reg, eta_loss=args.eta_loss,
    )
    t0 = time.time()
    lrn.learn(normalized, norm=norm)
    print("Time elapsed:")
    print(time.time() - t0)

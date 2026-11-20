#!/usr/bin/env python
import time
import numpy as np
import torch
import learn_modules as lm


if __name__ == "__main__":
    N_states = 4
    num_obs = 100
    N_STEPS = 5        # rows of each trajectory to use (5 = all -> 4 one-step transitions)

    data = np.load('../data/Fx_5_50001_0_file0.npy')
    print("Data shape:", data.shape)

    # columns after dropping block x, y:  [p1, p2, xdot, ydot, u1, u2]
    controlled_data = data[:, :N_STEPS, 2:].astype(np.float32)
    print("Controlled data shape:", controlled_data.shape)

    # ---- normalization (the key fix: p1 has std ~0.008 but strongly drives the velocities)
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

    lrn = lm.L3(
        N_x=N_states, N_z=32, N_e=num_obs,
        epochs=300, batch_size=256, lr=1e-3,
        eta_weight=1.0,
    )
    t0 = time.time()
    lrn.learn(normalized, norm=norm)
    print("Time elapsed:")
    print(time.time() - t0)

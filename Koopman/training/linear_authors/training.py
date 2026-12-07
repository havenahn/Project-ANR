#!/usr/bin/env python
"""The AUTHORS' linear-Koopman training (circle_slider/nn_multistep_loss_1_copy/training.py), run on our data.

What is theirs and unchanged: helpers/networkarch.py (autonomous DKN: z_{k+1} = A z_k, enc 4 -> 32x6 -> 100, A 104x104),
helpers/learn_modules.py (loss = state + 100*eta, time weight 0.95, Adam lr 2e-4, exponential + step lr decay, 60/40 split),
no normalization (physical units), N_x = 4 = [p1, p2, xdot, ydot].

What is changed (only data handling, plus GPU-only calls in learn_modules.py, marked "CHANGED"):
  * data: the authors use 1.9 million zero-control trajectories of 5 rows and train on the first 3 rows.
          We use the zero-control trajectories we already have (data/short_horizon/Fx_31_2000_123_zero_control.npy, 2000 x 31 rows)
          and cut them into windows of --rows rows (default 3 = the authors' choice) starting at every --stride-th row.
  * --batch_size default 1024 instead of 8192: we have ~60k windows instead of ~1.9M, so a big batch would give very few updates.

Zero control = the paper's autonomous system S_A (the pusher is not driven), which is what the authors' DKN models.
The control matrix is NOT learned: B = [B_p ; 0], B_p = dt * I (p integrates u); compare_models.py builds it.

    cd linear_authors
    python training.py --data ../../data/short_horizon/Fx_31_2000_123_zero_control.npy
    # -> linear_out/model.pt  (+ model_0/100/200.pt, optimizer*.pt, loss plots)
"""
import argparse
import glob
import os
import time
import numpy as np


def make_windows(trajs, rows=3, stride=1):
    """trajs: list of [N, T, >=6] arrays with columns (x, y, p1, p2, xdot, ydot, ...). Returns [M, rows, 4] float32
    with columns (p1, p2, xdot, ydot) in physical units (the authors' data[:, :3, 2:])."""
    out = []
    for tr in trajs:
        tr = np.asarray(tr)[:, :, 2:6]
        for s in range(0, tr.shape[1] - rows + 1, stride):
            out.append(tr[:, s:s + rows])
    return np.concatenate(out, axis=0).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="zero-control file(s) [N, T, 8]; globs allowed")
    ap.add_argument("--rows", type=int, default=3, help="rows per training window (authors: 3 = two prediction steps)")
    ap.add_argument("--stride", type=int, default=1, help="distance between window start rows")
    ap.add_argument("--epochs", type=int, default=300, help="authors: 300")
    ap.add_argument("--batch_size", type=int, default=1024, help="authors: 8192 (with 1.9M samples)")
    ap.add_argument("--out_dir", default="linear_out", help="checkpoints and plots are written here (so model.pt of the bilinear model is not overwritten)")
    args = ap.parse_args()

    files = sorted({f for pat in args.data for f in glob.glob(pat)})
    assert files, f"no files match {args.data}"
    trajs = []
    for f in files:
        d = np.load(f)
        print(f"{f}: {d.shape}, max|u| = {np.abs(d[:, :, 6:]).max():.3g}")
        if np.abs(d[:, :, 6:]).max() > 0:
            print("  WARNING: this file contains non-zero controls; the authors' autonomous model assumes u = 0")
        trajs.append(d)
    data = make_windows(trajs, rows=args.rows, stride=args.stride)
    print("training windows:", data.shape, "(samples, rows, [p1 p2 xdot ydot])")

    os.makedirs(args.out_dir, exist_ok=True)
    os.chdir(args.out_dir)
    import helpers.learn_modules as lm      # imported late so that make_windows can be tested without torch

    N_states = 4
    num_obs = 100
    lrn = lm.L3(N_x=N_states, N_z=32, N_e=num_obs, epochs=args.epochs, batch_size=args.batch_size)
    t0 = time.time()
    lrn.learn(data)
    print("Time elapsed:")
    print(time.time() - t0)

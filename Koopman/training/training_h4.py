#!/usr/bin/env python
"""Train the existing bilinear Koopman model with a 4-transition loss.

This is intentionally a separate experiment. It preserves the existing
architecture, optimizer settings, number of epochs, and loss implementation,
while using all 5 samples in each original trajectory (x_0 through x_4).
Outputs are written to Koopman/training/experiments/H4 by default so the
current H=2 checkpoints are not overwritten.
"""

from pathlib import Path
import argparse
import os
import time

import numpy as np
import learn_modules as lm


TRAINING_DIR = Path(__file__).resolve().parent
KOOPMAN_DIR = TRAINING_DIR.parent
DEFAULT_DATA = KOOPMAN_DIR / "data" / "Fx_5_50001_0_file0.npy"
DEFAULT_OUTPUT = TRAINING_DIR / "experiments" / "H4"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the bilinear Koopman model with H=4 transitions."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"Training .npy file (default: {DEFAULT_DATA})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Dedicated output directory (default: {DEFAULT_OUTPUT})",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    data_path = args.data.expanduser()
    if not data_path.is_absolute():
        data_path = (Path.cwd() / data_path).resolve()

    output_dir = args.output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()

    if not data_path.is_file():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    # Load before changing directories. The model class saves checkpoints and
    # plots relative to the current working directory, so we use a new folder.
    data = np.load(data_path)
    print("Data shape:", data.shape)

    if data.ndim != 3 or data.shape[1] < 5 or data.shape[2] < 8:
        raise ValueError(
            "Expected data shaped like (trajectories, >=5 timesteps, >=8 columns); "
            f"received {data.shape}."
        )

    # Five samples x_0,...,x_4 provide four consecutive transitions.
    # Columns 2:8 contain [4 physical states, 2 controls].
    controlled_data = data[:, :5, 2:]
    if controlled_data.shape[1] != 5 or controlled_data.shape[2] != 6:
        raise RuntimeError(
            f"Unexpected controlled-data shape: {controlled_data.shape}"
        )
    if not np.isfinite(controlled_data).all():
        raise ValueError("Training data contains NaN or Inf values.")

    print("Controlled data shape:", controlled_data.shape)
    print("Training horizon: H=4 transitions (5 time samples: x0 through x4)")
    print("Architecture: N_x=4, N_h=32, N_e=100")
    print("Training settings: epochs=300, batch_size=8192, lr=0.0002 (from L3)")
    print("Data:", data_path)
    print("Output:", output_dir)

    final_checkpoint = output_dir / "model_h4.pt"
    if final_checkpoint.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing checkpoint: {final_checkpoint}\n"
            "Choose a new --output-dir to preserve the previous experiment."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(output_dir)

    lrn = lm.L3(
        N_x=4,
        N_z=32,
        N_e=100,
        epochs=300,
        batch_size=8192,
    )
    # L3 writes the final model as <model_fn>.pt. Keep it distinct from H=2.
    lrn.model_fn = "model_h4"

    start_time = time.time()
    lrn.learn(controlled_data)
    elapsed = time.time() - start_time

    print(f"\nH=4 training finished in {elapsed:.2f} seconds.")
    print("Final checkpoint:", final_checkpoint)
    print("All periodic checkpoints, optimizer states, and loss plots are in:", output_dir)


if __name__ == "__main__":
    main()

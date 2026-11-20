from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path.home() / "Project_ANR"

KOOPMAN_REPO = (
    PROJECT_ROOT
    / "Koopman"
    / "models"
)

# Retrained NORMALIZED Koopman checkpoint. It contains:
#   model_dict, x_mean, x_std, u_scale
# (put the new model.pt here; the old model_h4.pt is not compatible with
#  the normalized coordinates used by train.py)
CHECKPOINT = (
    KOOPMAN_REPO
    / "model.pt"
)

sys.path.insert(0, str(PROJECT_ROOT))
from Koopman.training.networkarch import NeuralNetwork


def load_koopman_model(checkpoint_path=CHECKPOINT, with_norm=False):
    """Returns (model, device), or (model, device, norm) if with_norm=True.

    norm = {'x_mean', 'x_std', 'u_scale'} as float32 tensors on `device`.
    The Koopman model lives in normalized coordinates:
        x_n = (x - x_mean) / x_std        u_n = u / u_scale
    """
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Use the same architecture as training
    model = NeuralNetwork(
        N_x=4,
        N_h=32,
        N_e=100,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    # L3.learn() saves a dictionary containing model_dict (+ normalization)
    state_dict = checkpoint.get("model_dict", checkpoint)
    model.load_state_dict(state_dict)

    model.eval()
    if not with_norm:
        return model, device

    keys = ("x_mean", "x_std", "u_scale")
    missing = [k for k in keys if k not in checkpoint]
    if missing:
        raise KeyError(
            f"{checkpoint_path} has no {missing}. Use the checkpoint produced "
            f"by the normalized training.py (it stores x_mean, x_std, u_scale)."
        )
    norm = {
        k: torch.as_tensor(checkpoint[k], dtype=torch.float32, device=device)
        for k in keys
    }
    return model, device, norm

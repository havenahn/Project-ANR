"""Lets the ANR code use the LINEAR (CCK) Koopman model.

ANR only needs three things from the Koopman model: A, the encoder, and G(xi) = d f / d u.
For the linear model G(xi) is the constant matrix B = [B_p; B_g], so ANR works unchanged.

Put this file in ANR/training/ (next to train_h.py).  cck_linear.py must be in Koopman/training/.
"""
import sys
from pathlib import Path
import torch
from torch import nn

PROJECT_ROOT = Path.home() / "Project_ANR"
sys.path.insert(0, str(PROJECT_ROOT))
from Koopman.training.cck_linear import CCKNet


class LinearKoopmanForANR(nn.Module):
    def __init__(self, cck):
        super().__init__()
        self.cck = cck
        self.D_x, self.D_e = cck.D_x, cck.D_e
        self.enc, self.A = cck.enc, cck.A

    def B_bilinear(self, xi):
        """Same call as in the bilinear model, but G does not depend on xi: returns B as [batch, D*2]."""
        return self.cck.B_matrix().reshape(1, -1).expand(xi.shape[0], -1)


def load_linear_koopman(checkpoint_path):
    """Returns (model, device, norm) like koopman_dynamics.load_koopman_model(..., with_norm=True)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cck = CCKNet(N_x=4, N_h=32, N_e=100, bg_mode=ck["bg_mode"]).to(device)
    cck.load_state_dict(ck["model_dict"])         # also restores the B_p buffer
    model = LinearKoopmanForANR(cck).to(device).eval()
    norm = {k: torch.as_tensor(ck[k], dtype=torch.float32, device=device) for k in ("x_mean", "x_std", "u_scale")}
    return model, device, norm

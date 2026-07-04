"""Fixed differentiable flow-geometry stem.

Turns a dense optical-flow field into a seven-channel description of the local
motion structure, with no learnable parameters:

    flow (B, 2, H, W) with channels (u, v)  ->  (B, 7, H, W) with channels
    [u, v, mag, div, curl, e1, e2]

where

    mag   = sqrt(u^2 + v^2)                              (motion amplitude)
    div   = du/dx + dv/dy                                (local expansion)
    curl  = dv/dx - du/dy                                (local rotation)
    e1,e2 = eigenvalues of the symmetric strain-rate tensor
            E = 1/2 (grad f + grad f^T), i.e. the principal stretch/compression.

All spatial derivatives use fixed central-difference kernels with replicate
padding, so the stem adds no parameters and the trunk learns on top of it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FlowGeometryStem(nn.Module):
    """Map raw optical flow to a seven-channel flow-geometry field."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        # Central difference d/dx along width (last axis) and d/dy along height.
        kx = torch.tensor([[[[-0.5, 0.0, 0.5]]]], dtype=torch.float32)      # (1, 1, 1, 3)
        ky = torch.tensor([[[[-0.5], [0.0], [0.5]]]], dtype=torch.float32)  # (1, 1, 3, 1)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _dx(self, f: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(f, (1, 1, 0, 0), mode="replicate"), self.kx)

    def _dy(self, f: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(f, (0, 0, 1, 1), mode="replicate"), self.ky)

    def forward(self, flow: torch.Tensor) -> torch.Tensor:
        if flow.dim() != 4 or flow.shape[1] != 2:
            raise ValueError(f"flow must be (B, 2, H, W), got {tuple(flow.shape)}")
        u, v = flow[:, 0:1], flow[:, 1:2]
        gx_u, gy_u = self._dx(u), self._dy(u)
        gx_v, gy_v = self._dx(v), self._dy(v)

        mag = torch.sqrt(u * u + v * v + self.eps)
        div = gx_u + gy_v
        curl = gx_v - gy_u

        # Symmetric strain-rate tensor and its eigenvalues (principal strain rates).
        exx, eyy, exy = gx_u, gy_v, 0.5 * (gy_u + gx_v)
        half = 0.5 * (exx + eyy)
        disc = torch.sqrt(torch.square(0.5 * (exx - eyy)) + torch.square(exy) + self.eps)
        e1, e2 = half + disc, half - disc

        return torch.cat([u, v, mag, div, curl, e1, e2], dim=1)

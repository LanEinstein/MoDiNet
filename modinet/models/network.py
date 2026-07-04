"""MoDiNet: a compact, motion-only micro-expression recognition network.

The model reads only onset-to-apex motion through three late-fused branches:

  * Learning branch: dense optical flow -> fixed flow-geometry stem (seven
    channels) -> a small convolutional trunk -> spatial pooling.
  * Anchor branch: frozen handcrafted motion descriptors passed through batch
    normalization and kept in the penultimate vector. Because the linear head
    can reproduce a linear classifier over these descriptors by zeroing the
    other branches, they act as a linear motion floor and the trunk only has to
    learn the nonlinear residual above it.
  * Auxiliary branch: a small nonlinear projection of the action-unit change.

The three features are concatenated and read by a single linear head. The model
outputs plain logits; the class-prior adjustment lives in the training loss only.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .stem import FlowGeometryStem

Pooling = str  # one of {"gap", "spp", "mag_spp"}


def _conv_block(c_in: int, c_out: int, p_drop: float) -> nn.Sequential:
    """3x3 stride-2 convolution, batch norm, GELU and spatial dropout."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.GELU(),
        nn.Dropout2d(p_drop),
    )


class MoDiNet(nn.Module):
    """Motion-only micro-expression recognizer.

    Args:
        n_classes: number of expression classes.
        motion_dim: dimension of the frozen descriptor stack fed to the anchor
            branch (for example action units + MDMO + pooled divergence/curl).
        au_dim: dimension of the action-unit change fed to the auxiliary branch.
        widths: channel widths of the three trunk blocks, e.g. (w, 2w, 4w).
        pooling: spatial pooling of the trunk feature map.
        p_drop: dropout rate used in the trunk, the auxiliary branch and the head.
        aux_dim: width of the auxiliary nonlinear projection.
        learnable_deriv: if True, add a parallel learnable depthwise residual on
            the stem output (an ablation of the fixed stem).
    """

    _POOLINGS = ("gap", "spp", "mag_spp")
    _SPP_GRIDS = (2, 4)

    def __init__(
        self,
        n_classes: int,
        motion_dim: int,
        au_dim: int,
        widths: tuple[int, ...] = (32, 64, 128),
        pooling: Pooling = "mag_spp",
        p_drop: float = 0.3,
        aux_dim: int = 32,
        learnable_deriv: bool = False,
    ) -> None:
        super().__init__()
        if pooling not in self._POOLINGS:
            raise ValueError(f"unknown pooling {pooling!r}, expected one of {self._POOLINGS}")
        self.pooling = pooling

        self.stem = FlowGeometryStem()
        self.in_bn = nn.BatchNorm2d(7)
        self.learnable_deriv = nn.Conv2d(7, 7, kernel_size=3, padding=1) if learnable_deriv else None

        channels = [7, *widths]
        self.trunk = nn.Sequential(
            *[_conv_block(channels[i], channels[i + 1], p_drop) for i in range(len(widths))]
        )

        trunk_out = widths[-1]
        if pooling == "gap":
            pooled_dim = trunk_out
        else:
            pooled_dim = trunk_out * sum(g * g for g in self._SPP_GRIDS)

        self.aux_mlp = nn.Sequential(nn.Linear(au_dim, aux_dim), nn.GELU(), nn.Dropout(p_drop))
        self.anchor_bn = nn.BatchNorm1d(motion_dim)
        self.head_drop = nn.Dropout(p_drop)
        self.head = nn.Linear(pooled_dim + motion_dim + aux_dim, n_classes)

    def _pool(self, fmap: torch.Tensor) -> torch.Tensor:
        if self.pooling == "gap":
            return fmap.mean(dim=(2, 3))

        # Saliency weight: mean absolute activation across feature channels.
        weight = fmap.abs().mean(dim=1, keepdim=True) + 1e-6 if self.pooling == "mag_spp" else None

        parts = []
        for grid in self._SPP_GRIDS:
            if weight is None:
                parts.append(F.adaptive_avg_pool2d(fmap, grid).flatten(1))
            else:
                num = F.adaptive_avg_pool2d(fmap * weight, grid)
                den = F.adaptive_avg_pool2d(weight, grid) + 1e-6
                parts.append((num / den).flatten(1))
        return torch.cat(parts, dim=1)

    def forward(
        self,
        flow: torch.Tensor,
        motion_feats: torch.Tensor,
        au_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Return plain class logits for a batch of clips."""
        x = self.in_bn(self.stem(flow))
        if self.learnable_deriv is not None:
            x = x + self.learnable_deriv(x)
        pooled = self._pool(self.trunk(x))
        penult = torch.cat([pooled, self.anchor_bn(motion_feats), self.aux_mlp(au_feats)], dim=1)
        return self.head(self.head_drop(penult))

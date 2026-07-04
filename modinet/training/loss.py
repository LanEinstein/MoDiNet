"""Balanced-softmax cross-entropy loss."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class BalancedSoftmaxLoss(nn.Module):
    """Cross-entropy on prior-adjusted logits for class-imbalanced training.

    The log class-prior estimated on the training fold is added to the logits so
    that gradients are balanced across frequent and rare classes. Inference
    should score clips with the plain logits; adding the prior at test time would
    bias predictions toward the frequent classes.
    """

    def __init__(self, class_counts: Sequence[int], eps: float = 1e-9) -> None:
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        log_prior = torch.log(counts / counts.sum() + eps)
        self.register_buffer("log_prior", log_prior)
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.ce(logits + self.log_prior, target)

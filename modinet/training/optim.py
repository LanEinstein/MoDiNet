"""Optimizer factory, including Sharpness-Aware Minimization (SAM).

SAM (Foret et al., 2021) wraps a base optimizer and takes two forward-backward
passes per step: the first perturbs the weights toward the worst-case local
neighbourhood, the second descends from there, which favours flatter minima and
tends to generalize better in the small-data regime.
"""

from __future__ import annotations

from typing import Iterable

import torch

_STANDARD = {"adamw", "sgd"}


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization with an AdamW base optimizer."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        rho: float = 0.05,
        lr: float = 1e-3,
        weight_decay: float = 5e-2,
    ) -> None:
        super().__init__(params, dict(rho=rho))
        self.base = torch.optim.AdamW(self.param_groups, lr=lr, weight_decay=weight_decay)
        self.param_groups = self.base.param_groups
        for group in self.param_groups:
            group.setdefault("rho", rho)

    @torch.no_grad()
    def _grad_norm(self) -> torch.Tensor:
        device = self.param_groups[0]["params"][0].device
        return torch.norm(
            torch.stack(
                [
                    p.grad.norm(2).to(device)
                    for group in self.param_groups
                    for p in group["params"]
                    if p.grad is not None
                ]
            ),
            2,
        )

    @torch.no_grad()
    def first_step(self) -> None:
        """Perturb the weights toward the worst-case neighbourhood."""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                step = p.grad * scale.to(p)
                p.add_(step)
                self.state[p]["e"] = step
        self.zero_grad()

    @torch.no_grad()
    def second_step(self) -> None:
        """Undo the perturbation and take the base optimizer step."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or "e" not in self.state[p]:
                    continue
                p.sub_(self.state[p]["e"])
        self.base.step()
        self.zero_grad()


def build_optimizer(
    name: str,
    params: Iterable[torch.nn.Parameter],
    lr: float,
    weight_decay: float,
) -> tuple[torch.optim.Optimizer, bool]:
    """Create an optimizer by name.

    Returns:
        A tuple ``(optimizer, is_sam)``; ``is_sam`` marks the two-pass SAM
        optimizer so the training loop can call ``first_step``/``second_step``.
    """
    name = name.lower()
    if name == "sam":
        return SAM(params, rho=0.05, lr=lr, weight_decay=weight_decay), True
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay), False
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay), False
    raise ValueError(f"unknown optimizer {name!r}, expected one of adamw, sgd, sam")

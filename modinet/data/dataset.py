"""Dataset, feature standardization and subject-disjoint fold utilities.

The dataset serves, per clip, the raw optical-flow field, the standardized motion
descriptor stack (anchor branch), the standardized action-unit change (auxiliary
branch) and the label. Optical flow is augmented with geometry-consistent
transforms so that the in-network stem stays consistent with the flow.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


def preload_flows(paths: Sequence[str], root: str | os.PathLike | None = None) -> torch.Tensor:
    """Load all optical-flow files into a single (N, 2, H, W) float tensor.

    Each file is a (H, W, 2) array saved as ``.npy``. Paths may be absolute or
    relative to ``root``.
    """
    base = Path(root) if root is not None else None

    def _resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() or base is None else base / path

    stacked = np.stack([np.load(_resolve(p)).astype(np.float32).transpose(2, 0, 1) for p in paths])
    return torch.from_numpy(stacked)


def fit_standardizer(
    features: np.ndarray, fit_idx: np.ndarray, eps: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-feature mean and std estimated on ``fit_idx`` rows only."""
    subset = features[fit_idx]
    return subset.mean(0), subset.std(0) + eps


def make_subject_folds(
    subjects: Sequence[str], n_folds: int, val_ratio: float = 0.2, seed: int = 0
) -> list[dict[str, list[str]]]:
    """Build subject-disjoint folds with disjoint fit/validation/test subjects.

    Subjects are shuffled once and split into ``n_folds`` test groups. For each
    fold, the remaining subjects are split into fit and validation groups, so no
    subject appears in more than one of the three groups.
    """
    unique = sorted(set(subjects))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    test_groups = [list(g) for g in np.array_split(np.asarray(unique, dtype=object), n_folds)]

    folds = []
    for test in test_groups:
        remaining = [s for s in unique if s not in set(test)]
        n_val = max(1, int(round(len(remaining) * val_ratio)))
        val, fit = remaining[:n_val], remaining[n_val:]
        folds.append({"fit_subjects": fit, "val_subjects": val, "test_subjects": list(test)})
    return folds


def subject_indices(subjects: Sequence[str], wanted: set[str]) -> np.ndarray:
    """Indices of clips whose subject is in ``wanted``."""
    return np.array([i for i, s in enumerate(subjects) if s in wanted], dtype=int)


class MoDiNetDataset(Dataset):
    """Serve (flow, motion descriptors, action-unit change, label) per clip.

    Training augmentation transforms the flow vector field so that the geometry
    stem stays consistent: a horizontal flip mirrors the width axis and negates
    the horizontal component, and magnitude scaling multiplies the whole field.
    Feature standardization statistics must be estimated on training clips only.
    """

    def __init__(
        self,
        flows: torch.Tensor,
        motion: np.ndarray,
        au: np.ndarray,
        labels: np.ndarray,
        idx: np.ndarray,
        train: bool,
        motion_mean: np.ndarray,
        motion_std: np.ndarray,
        au_mean: np.ndarray,
        au_std: np.ndarray,
        seed: int = 0,
        augment: bool = True,
        scale_range: tuple[float, float] = (0.8, 1.2),
    ) -> None:
        self.flows = flows
        self.idx = np.asarray(idx)
        self.labels = labels
        self.train = train
        self.augment = augment
        self.scale_range = scale_range
        self.motion = ((motion - motion_mean) / motion_std).astype(np.float32)
        self.au = ((au - au_mean) / au_std).astype(np.float32)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        j = int(self.idx[i])
        flow = self.flows[j].clone()
        if self.train and self.augment:
            if self.rng.random() < 0.5:                       # horizontal flip: mirror width, negate u
                flow = torch.flip(flow, dims=[2])
                flow[0] = -flow[0]
            if self.rng.random() < 0.5:                       # magnitude scaling
                flow = flow * float(self.rng.uniform(*self.scale_range))
        return (
            flow,
            torch.from_numpy(self.motion[j]),
            torch.from_numpy(self.au[j]),
            int(self.labels[j]),
        )

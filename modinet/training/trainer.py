"""Training and subject-disjoint cross-validation for MoDiNet.

The protocol trains on the fit subjects, selects the best epoch on the disjoint
validation subjects, and evaluates the test subjects once. Standardization
statistics are estimated on the fit subjects only, so the test subjects never
influence training, selection or standardization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import MoDiNetDataset, fit_standardizer, subject_indices
from ..models.network import MoDiNet, Pooling
from .loss import BalancedSoftmaxLoss
from .metrics import unweighted_scores
from .optim import build_optimizer


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters for one training run."""

    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 5e-2
    patience: int = 12
    p_drop: float = 0.3
    pooling: Pooling = "mag_spp"
    optimizer: str = "adamw"
    schedule: str = "cosine"  # one of {"cosine", "exp", "none"}
    widths: tuple[int, ...] = (32, 64, 128)


@dataclass
class FoldResult:
    """Test predictions of one fold and its validation score."""

    y_true: list[int]
    y_pred: list[int]
    val_uf1: float


def set_seed(seed: int) -> None:
    """Seed NumPy and PyTorch for reproducible runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _loader(dataset: MoDiNetDataset, batch_size: int, shuffle: bool, drop_last: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, drop_last=drop_last)


def _build_scheduler(optimizer: torch.optim.Optimizer, schedule: str, epochs: int):
    if schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if schedule == "exp":
        gamma = 0.01 ** (1.0 / max(epochs, 1))
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    return None


@torch.no_grad()
def _predict(model: MoDiNet, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for flow, motion, au, label in loader:
        logits = model(flow.to(device), motion.to(device), au.to(device))
        y_pred.extend(logits.argmax(1).cpu().tolist())
        y_true.extend(label.tolist())
    return y_true, y_pred


def train_fold(
    flows: torch.Tensor,
    motion: np.ndarray,
    au: np.ndarray,
    labels: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    n_classes: int,
    seed: int,
    device: torch.device,
    config: TrainConfig,
) -> FoldResult:
    """Train on one fold and return its test predictions and validation score."""
    set_seed(seed)
    m_mean, m_std = fit_standardizer(motion, fit_idx)
    a_mean, a_std = fit_standardizer(au, fit_idx)

    def make(idx: np.ndarray, train: bool) -> MoDiNetDataset:
        return MoDiNetDataset(flows, motion, au, labels, idx, train, m_mean, m_std, a_mean, a_std, seed)

    # A final batch of size 1 breaks batch normalization; drop it in that case.
    drop_last = len(fit_idx) % config.batch_size == 1
    train_loader = _loader(make(fit_idx, True), config.batch_size, True, drop_last=drop_last)
    val_loader = _loader(make(val_idx, False), config.batch_size, False)
    test_loader = _loader(make(test_idx, False), config.batch_size, False)

    model = MoDiNet(
        n_classes,
        motion.shape[1],
        au.shape[1],
        widths=tuple(config.widths),
        pooling=config.pooling,
        p_drop=config.p_drop,
    ).to(device)

    optimizer, is_sam = build_optimizer(config.optimizer, model.parameters(), config.lr, config.weight_decay)
    scheduler = _build_scheduler(optimizer.base if is_sam else optimizer, config.schedule, config.epochs)
    criterion = BalancedSoftmaxLoss(np.bincount(labels[fit_idx], minlength=n_classes)).to(device)

    best_uf1, best_state, waited = -1.0, None, 0
    for _ in range(config.epochs):
        model.train()
        for flow, motion_b, au_b, label in train_loader:
            flow, motion_b, au_b, label = (
                flow.to(device),
                motion_b.to(device),
                au_b.to(device),
                label.to(device),
            )
            if is_sam:
                criterion(model(flow, motion_b, au_b), label).backward()
                optimizer.first_step()
                criterion(model(flow, motion_b, au_b), label).backward()
                optimizer.second_step()
            else:
                optimizer.zero_grad()
                criterion(model(flow, motion_b, au_b), label).backward()
                optimizer.step()
        if scheduler is not None:
            scheduler.step()

        val_true, val_pred = _predict(model, val_loader, device)
        val_uf1, _ = unweighted_scores(val_true, val_pred, n_classes)
        if val_uf1 > best_uf1:
            best_uf1 = val_uf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            waited = 0
        else:
            waited += 1
            if waited >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_true, test_pred = _predict(model, test_loader, device)
    return FoldResult(y_true=test_true, y_pred=test_pred, val_uf1=float(best_uf1))


def cross_validate(
    flows: torch.Tensor,
    motion: np.ndarray,
    au: np.ndarray,
    labels: np.ndarray,
    subjects: Sequence[str],
    folds: Sequence[dict[str, Sequence[str]]],
    n_classes: int,
    config: TrainConfig,
    seeds: Sequence[int] = (4, 5, 7, 31, 42),
    device: str | torch.device | None = None,
) -> dict:
    """Run subject-disjoint cross-validation over several seeds.

    Predictions are pooled across folds within each seed and scored, then
    averaged over seeds. Returns a summary with per-seed and mean UF1/UAR.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    labels = np.asarray(labels)

    per_seed = []
    for seed in seeds:
        pooled_true: list[int] = []
        pooled_pred: list[int] = []
        for fold in folds:
            fit_idx = subject_indices(subjects, set(fold["fit_subjects"]))
            val_idx = subject_indices(subjects, set(fold["val_subjects"]))
            test_idx = subject_indices(subjects, set(fold["test_subjects"]))
            result = train_fold(
                flows, motion, au, labels, fit_idx, val_idx, test_idx,
                n_classes, seed, device, config,
            )
            pooled_true.extend(result.y_true)
            pooled_pred.extend(result.y_pred)
        uf1, uar = unweighted_scores(pooled_true, pooled_pred, n_classes)
        per_seed.append({"seed": int(seed), "uf1": uf1, "uar": uar})

    return {
        "per_seed": per_seed,
        "mean_uf1": float(np.mean([s["uf1"] for s in per_seed])),
        "mean_uar": float(np.mean([s["uar"] for s in per_seed])),
    }

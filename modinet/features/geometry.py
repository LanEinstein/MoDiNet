"""Handcrafted flow-geometry descriptors.

These functions compute the patch-pooled divergence and curl descriptor used by
the anchor branch. They are precomputed once per clip and are distinct from the
dense per-location geometry that the in-network stem produces at training time.
"""

from __future__ import annotations

import numpy as np

DEFAULT_GRID = 16


def divergence_curl(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Divergence and curl of a 2-D flow field via central differences.

    div  = du/dx + dv/dy   (local expansion or contraction)
    curl = dv/dx - du/dy   (local rotation)

    A spatially uniform head translation has zero gradient, so both operators
    suppress global head motion and respond to local facial deformation.
    """
    du_dy, du_dx = np.gradient(u)
    dv_dy, dv_dx = np.gradient(v)
    div = (du_dx + dv_dy).astype(np.float32)
    curl = (dv_dx - du_dy).astype(np.float32)
    return div, curl


def strain_magnitude(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Optical-strain magnitude of a 2-D flow field."""
    du_dy, du_dx = np.gradient(u)
    dv_dy, dv_dx = np.gradient(v)
    exx, eyy = du_dx, dv_dy
    exy, eyx = du_dy, dv_dx
    return np.sqrt(exx ** 2 + eyy ** 2 + 0.5 * (exy + eyx) ** 2).astype(np.float32)


def pool_to_grid(field: np.ndarray, grid: int = DEFAULT_GRID) -> np.ndarray:
    """Mean-pool a 2-D field to a ``grid`` x ``grid`` map and flatten it."""
    cell = field.shape[0] // grid
    pooled = field[: grid * cell, : grid * cell].reshape(grid, cell, grid, cell).mean(axis=(1, 3))
    return pooled.reshape(-1).astype(np.float32)


def divcurl_descriptor(flow: np.ndarray, grid: int = DEFAULT_GRID) -> np.ndarray:
    """Patch-pooled divergence/curl descriptor for one clip.

    Args:
        flow: optical-flow field of shape (H, W, 2) with channels (u, v).
        grid: spatial pooling grid (the default 16 gives a 512-d descriptor).

    Returns:
        A vector of length ``2 * grid * grid`` holding the pooled divergence
        followed by the pooled curl.
    """
    if flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError(f"flow must be (H, W, 2), got {flow.shape}")
    u, v = flow[..., 0], flow[..., 1]
    div, curl = divergence_curl(u, v)
    return np.concatenate([pool_to_grid(div, grid), pool_to_grid(curl, grid)]).astype(np.float32)

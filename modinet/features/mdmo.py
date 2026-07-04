"""Main Directional Mean Optical-flow (MDMO) descriptor.

Reference:
    Y.-J. Liu et al., "A Main Directional Mean Optical Flow Feature for
    Spontaneous Micro-Expression Recognition," IEEE Transactions on Affective
    Computing, 2016.

The descriptor divides the face into 36 landmark-defined regions, computes the
onset-to-apex TV-L1 optical flow, takes the main directional mean flow in each
region, and returns a 108-dimensional vector: 36 magnitudes, 36 cosines and 36
sines of the region orientations.

Requires ``opencv-contrib-python`` for the TV-L1 estimator (``cv2.optflow``).
"""

from __future__ import annotations

import numpy as np

NUM_ROIS = 36
DESCRIPTOR_DIM = NUM_ROIS * 3

# Each region of interest is a polygon over a subset of the 68 facial landmarks.
ROI_DEFINITIONS: dict[int, list[int]] = {
    0: [17, 18, 19, 20, 21, 36, 37, 38, 39],
    1: [17, 18, 36, 37, 0, 1],
    2: [22, 23, 24, 25, 26, 42, 43, 44, 45],
    3: [22, 25, 26, 45, 44, 16, 15],
    4: [36, 37, 38, 39, 40, 41],
    5: [42, 43, 44, 45, 46, 47],
    6: [36, 1, 2, 29, 31, 41],
    7: [45, 14, 15, 29, 35, 47],
    8: [27, 28, 29, 30],
    9: [31, 32, 33, 34, 35],
    10: [2, 3, 4, 31, 41, 40, 39, 36],
    11: [12, 13, 14, 35, 47, 46, 45, 42],
    12: [4, 5, 48, 31, 32],
    13: [11, 12, 54, 35, 34],
    14: [31, 48, 49, 50, 51],
    15: [35, 54, 53, 52, 51],
    16: [31, 48, 60, 67, 59, 58, 57],
    17: [35, 54, 64, 63, 65, 66, 67],
    18: [51, 61, 62, 63, 52],
    19: [51, 67, 66, 65, 63],
    20: [0, 1, 17, 36],
    21: [16, 15, 26, 45],
    22: [3, 4, 5, 6],
    23: [10, 11, 12, 13],
    24: [6, 7, 8, 57, 58],
    25: [8, 9, 10, 55, 56],
    26: [5, 6, 48],
    27: [10, 11, 54],
    28: [38, 39, 40, 41],
    29: [43, 44, 46, 47],
    30: [49, 60, 67, 59],
    31: [53, 64, 65, 55],
    32: [31, 32, 49, 50],
    33: [34, 35, 52, 53],
    34: [48, 59, 58, 5],
    35: [54, 55, 56, 11],
}


def tvl1_flow(frame1: np.ndarray, frame2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the (u, v) TV-L1 optical flow between two grayscale frames."""
    import cv2

    if frame1.ndim == 3:
        frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    if frame2.ndim == 3:
        frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    estimator = cv2.optflow.DualTVL1OpticalFlow_create()
    flow = estimator.calc(frame1, frame2, None)
    return flow[..., 0], flow[..., 1]


def create_roi_masks(
    landmarks: np.ndarray, image_shape: tuple[int, int], num_rois: int = NUM_ROIS
) -> list[np.ndarray]:
    """Build one binary polygon mask per region of interest."""
    import cv2

    height, width = image_shape
    masks = []
    for roi_idx in range(min(num_rois, len(ROI_DEFINITIONS))):
        indices = ROI_DEFINITIONS.get(roi_idx, [])
        mask = np.zeros((height, width), dtype=np.uint8)
        if len(indices) >= 3:
            cv2.fillPoly(mask, [landmarks[indices].astype(np.int32)], 1)
        masks.append(mask)
    return masks


def main_direction(theta: np.ndarray, rho: np.ndarray, num_bins: int = 8) -> tuple[float, float]:
    """Mean magnitude and angle of the flow in its dominant direction bin."""
    if len(theta) == 0:
        return 0.0, 0.0
    bin_edges = np.linspace(-np.pi, np.pi, num_bins + 1)
    hist, _ = np.histogram(theta, bins=bin_edges)
    main_bin = int(np.argmax(hist))
    in_main = (theta >= bin_edges[main_bin]) & (theta < bin_edges[main_bin + 1])
    if not np.any(in_main):
        return float(np.mean(rho)), float(np.mean(theta))
    return float(np.mean(rho[in_main])), float(np.mean(theta[in_main]))


def extract_mdmo_features(
    frames: list[np.ndarray], landmarks: np.ndarray, num_rois: int = NUM_ROIS
) -> np.ndarray:
    """Extract the 108-d MDMO descriptor from a sequence of grayscale frames.

    Args:
        frames: grayscale frames ordered from onset onward (at least two).
        landmarks: 68 facial landmarks of the onset frame, shape (68, 2).
        num_rois: number of regions of interest.

    Returns:
        A vector of length ``3 * num_rois``: magnitudes, cosines and sines of the
        per-region main-direction flow.
    """
    import cv2

    if len(frames) < 2:
        return np.zeros(num_rois * 3, dtype=np.float32)

    height, width = frames[0].shape[:2]
    masks = create_roi_masks(landmarks, (height, width), num_rois)

    per_frame = np.zeros((len(frames) - 1, num_rois, 2))  # (rho, theta) per region
    onset = frames[0]
    for f_idx in range(1, len(frames)):
        u, v = tvl1_flow(onset, frames[f_idx])
        rho, theta = cv2.cartToPolar(u, v)
        for roi_idx, mask in enumerate(masks):
            if mask.sum() == 0:
                continue
            roi_theta = theta[mask == 1]
            roi_rho = rho[mask == 1]
            if len(roi_theta) > 0:
                per_frame[f_idx - 1, roi_idx] = main_direction(roi_theta, roi_rho)

    # Aggregate across frames, weighting each frame by its total flow magnitude.
    frame_weights = per_frame[:, :, 0].sum(axis=1)
    total = frame_weights.sum()
    frame_weights = frame_weights / total if total > 0 else np.ones(len(frames) - 1) / (len(frames) - 1)

    rho = (frame_weights[:, None] * per_frame[:, :, 0]).sum(axis=0)
    theta = (frame_weights[:, None] * per_frame[:, :, 1]).sum(axis=0)

    max_rho = rho.max()
    if max_rho > 0:
        rho = rho / max_rho

    return np.concatenate([rho, np.cos(theta), np.sin(theta)]).astype(np.float32)


def mdmo_descriptor(onset_gray: np.ndarray, apex_gray: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Convenience wrapper: MDMO descriptor from an onset and apex grayscale crop."""
    return extract_mdmo_features([onset_gray, apex_gray], landmarks)

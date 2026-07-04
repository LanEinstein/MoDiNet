"""68-point facial landmark detection with dlib.

Used to define the MDMO regions of interest. Requires ``dlib`` and the
``shape_predictor_68_face_landmarks.dat`` model, which is distributed by the
dlib project and must be downloaded separately.
"""

from __future__ import annotations

import numpy as np


class DlibLandmarker:
    """Detect 68 facial landmarks on a grayscale frame.

    If no face is detected, the whole image rectangle is used as a fallback so
    that a landmark set is always returned.
    """

    def __init__(self, predictor_path: str) -> None:
        import dlib

        self._dlib = dlib
        self._detector = dlib.get_frontal_face_detector()
        self._predictor = dlib.shape_predictor(predictor_path)

    def __call__(self, gray: np.ndarray) -> np.ndarray:
        """Return the 68 landmarks as an array of shape (68, 2)."""
        rects = self._detector(gray, 1)
        if rects:
            rect = rects[0]
        else:
            rect = self._dlib.rectangle(0, 0, gray.shape[1], gray.shape[0])
        shape = self._predictor(gray, rect)
        return np.array([[p.x, p.y] for p in shape.parts()], dtype=np.float32)

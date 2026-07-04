"""Handcrafted descriptor extraction: action units, MDMO and flow geometry.

Heavy or optional dependencies (torch/torchvision/Pillow for action units,
opencv-contrib for MDMO, dlib for landmarks) are imported lazily, so importing
this package needs only NumPy.
"""

from .au import OpenGraphAUExtractor
from .geometry import divcurl_descriptor, divergence_curl, pool_to_grid, strain_magnitude
from .landmarks import DlibLandmarker
from .mdmo import ROI_DEFINITIONS, extract_mdmo_features, mdmo_descriptor

__all__ = [
    "OpenGraphAUExtractor",
    "divcurl_descriptor",
    "divergence_curl",
    "pool_to_grid",
    "strain_magnitude",
    "DlibLandmarker",
    "ROI_DEFINITIONS",
    "extract_mdmo_features",
    "mdmo_descriptor",
]

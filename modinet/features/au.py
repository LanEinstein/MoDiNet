"""Action-unit change descriptor from an off-the-shelf AU detector.

Uses the OpenGraphAU model (Luo et al., 2022) to read 41 action-unit
probabilities (27 main plus 14 supplementary) from a face crop, and returns the
onset-to-apex change as the descriptor for the auxiliary and anchor branches.

This is an external dependency: clone the OpenGraphAU repository and download its
ResNet-50 second-stage checkpoint, then pass their paths to ``OpenGraphAUExtractor``.
The repository, torch, torchvision and Pillow must be importable.
"""

from __future__ import annotations

import os
import sys

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class OpenGraphAUExtractor:
    """Extract 41 action-unit probabilities and their onset-to-apex change.

    Args:
        repo_dir: path to a local clone of the OpenGraphAU repository.
        checkpoint: path to the ResNet-50 second-stage checkpoint.
        device: torch device string, e.g. ``"cuda:0"`` or ``"cpu"``.
    """

    def __init__(self, repo_dir: str, checkpoint: str, device: str = "cpu") -> None:
        import torch
        from torchvision import transforms

        self._torch = torch
        self.device = device

        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)

        # The checkpoint predates torch 2.6, whose torch.load defaults to
        # weights_only=True and rejects it. Load it in the legacy mode. The
        # repository also resolves its pretrained backbone relative to the
        # working directory, so build the model from inside the repository.
        original_load = torch.load

        def _legacy_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        previous_cwd = os.getcwd()
        torch.load = _legacy_load
        try:
            os.chdir(repo_dir)
            from model.ANFL import MEFARG
            from utils import load_state_dict

            if not os.path.exists(checkpoint):
                raise FileNotFoundError(f"OpenGraphAU checkpoint not found: {checkpoint}")
            net = MEFARG(num_main_classes=27, num_sub_classes=14, backbone="resnet50")
            net = load_state_dict(net, checkpoint)
        finally:
            torch.load = original_load
            os.chdir(previous_cwd)

        net.eval()
        if device.startswith("cuda") and torch.cuda.is_available():
            net = net.to(device)
        self.net = net

        self.transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def au_vector(self, image_path: str) -> np.ndarray:
        """Return the 41 action-unit probabilities for one face crop."""
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        x = self.transform(image).unsqueeze(0)
        if self.device.startswith("cuda") and self._torch.cuda.is_available():
            x = x.to(self.device)
        with self._torch.no_grad():
            pred = self.net(x).squeeze().detach().cpu().numpy().astype(np.float32)
        return pred

    def delta_au(self, onset_path: str, apex_path: str) -> np.ndarray:
        """Return the onset-to-apex action-unit change (apex minus onset)."""
        return self.au_vector(apex_path) - self.au_vector(onset_path)

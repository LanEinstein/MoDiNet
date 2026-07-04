# MoDiNet

MoDiNet is a compact, motion-only network for micro-expression recognition. It
classifies the subtle onset-to-apex facial motion in a short clip from optical
flow alone, with no static-appearance or RGB pathway, and reaches competitive
accuracy at well under a million trainable parameters.

## Overview

A micro-expression is a weak, brief, spatially local facial movement, while the
raw frame is dominated by identity and pose. MoDiNet is organized entirely
around the motion:

- **Flow-geometry stem.** A fixed, parameter-free stem turns the raw flow field
  `(u, v)` into a seven-channel description of local kinematics
  `[u, v, mag, div, curl, e1, e2]`: magnitude, divergence, curl and the two
  principal strain rates.
- **Anchored motion floor.** Frozen handcrafted motion descriptors (action-unit
  change, MDMO and a pooled divergence/curl descriptor) enter the penultimate
  vector through batch normalization. Because the linear head can reproduce a
  linear classifier over these descriptors, they form a linear motion floor and
  the trunk only learns the nonlinear residual above it.
- **Nonlinear trunk.** Three convolutional blocks provide the model's only
  nonlinear transformation of the geometry channels.
- **Saliency spatial-pyramid pooling.** Trunk features are pooled over `2x2` and
  `4x4` grids with a saliency weight equal to the mean absolute activation, so
  the pooled descriptor concentrates on the responsive locations.
- **Auxiliary branch.** A small nonlinear projection of the action-unit change.
- **Balanced-softmax objective.** The training loss adds the training-fold class
  prior to the logits to handle rare classes; inference uses the plain logits.

## Repository structure

```
modinet/
  models/
    stem.py         Fixed flow-geometry stem (u, v -> 7 channels)
    network.py      MoDiNet architecture and pooling
  features/
    au.py           Action-unit change from the OpenGraphAU detector
    mdmo.py         Main Directional Mean Optical-flow descriptor (108-d)
    geometry.py     Pooled divergence/curl and strain descriptors from flow
    landmarks.py    68-point dlib facial landmarks (MDMO regions)
  data/
    dataset.py      Dataset, flow-consistent augmentation, standardization, folds
  training/
    loss.py         Balanced-softmax cross-entropy
    optim.py        Optimizer factory (AdamW, SGD, SAM)
    metrics.py      Unweighted F1 (UF1) and unweighted average recall (UAR)
    trainer.py      Fold training and subject-disjoint cross-validation
train.py            Command-line cross-validation entry point
splits/             Subject-disjoint 5-fold cross-validation splits (all datasets)
REPRODUCIBILITY.md  Preprocessing, search space, and per-setting configurations
```

## Installation

MoDiNet requires **Python 3.10 or newer** and three packages:

| Package        | Purpose                                                   |
| -------------- | --------------------------------------------------------- |
| `torch`        | model definition, training and inference (GPU optional)   |
| `numpy`        | optical-flow arrays and handcrafted descriptors           |
| `scikit-learn` | UF1 / UAR evaluation metrics                              |

Install all dependencies with a single command:

```bash
pip install "torch>=2.0" "numpy>=1.23" "scikit-learn>=1.1"
```

Training uses a CUDA GPU automatically when one is available and falls back to
CPU otherwise; GPU support needs only a CUDA-enabled build of `torch` and no
extra package. Using a fresh virtual environment is recommended:

```bash
python -m venv .venv && source .venv/bin/activate
pip install "torch>=2.0" "numpy>=1.23" "scikit-learn>=1.1"
```

### Optional: descriptor extraction

The scripts under `modinet/features/` build the handcrafted descriptors. The
pooled divergence/curl descriptor (`geometry.py`) needs only NumPy. The other
two use external detectors and extra packages:

```bash
# Action units (modinet/features/au.py)
pip install torchvision pillow
# MDMO (modinet/features/mdmo.py, modinet/features/landmarks.py)
pip install opencv-contrib-python dlib
```

In addition, action-unit extraction requires a local clone of the
[OpenGraphAU](https://github.com/lingjivoo/OpenGraphAU) repository and its
ResNet-50 second-stage checkpoint, and MDMO requires the dlib model
`shape_predictor_68_face_landmarks.dat`. Both are downloaded separately and
their paths are passed to the extractors. If descriptors are already available
as arrays, none of these are needed.

## Data format

`train.py` reads a single `.npz` bundle with the arrays:

| key          | shape      | description                                        |
| ------------ | ---------- | -------------------------------------------------- |
| `flow_paths` | `(N,)`     | paths to per-clip optical-flow files, each `(H, W, 2)` |
| `motion`     | `(N, D_m)` | motion descriptor stack for the anchor branch      |
| `au`         | `(N, D_a)` | action-unit change for the auxiliary branch        |
| `labels`     | `(N,)`     | integer class labels                               |
| `subjects`   | `(N,)`     | subject identifier per clip                        |

Optical flow between the onset and apex frames can be computed with any dense
estimator (for example TV-L1). The `motion` stack is the concatenation of the
action-unit change (41-d), the MDMO descriptor (108-d) and the pooled
divergence/curl descriptor (512-d), for a total of 661 dimensions. All three
extractors are provided under `modinet/features/`:

```python
import cv2
import numpy as np
from modinet.features import (
    DlibLandmarker,
    OpenGraphAUExtractor,
    divcurl_descriptor,
    mdmo_descriptor,
)

# Divergence/curl descriptor from the onset-to-apex flow (NumPy only).
flow = np.load("clip_flow.npy")                          # (H, W, 2)
divcurl = divcurl_descriptor(flow)                       # (512,)

# Action-unit change (41-d) from the OpenGraphAU detector.
au = OpenGraphAUExtractor("path/to/OpenGraphAU", "path/to/checkpoint.pth")
au_change = au.delta_au("onset.png", "apex.png")         # (41,)

# MDMO descriptor (108-d) from onset/apex crops and dlib landmarks.
landmarker = DlibLandmarker("shape_predictor_68_face_landmarks.dat")
onset = cv2.imread("onset.png", cv2.IMREAD_GRAYSCALE)
apex = cv2.imread("apex.png", cv2.IMREAD_GRAYSCALE)
mdmo = mdmo_descriptor(onset, apex, landmarker(onset))   # (108,)

motion = np.concatenate([au_change, mdmo, divcurl])      # (661,)
```

## Usage

Command line:

```bash
python train.py --data dataset.npz --flow-root /path/to/flows --n-classes 5
```

Python API:

```python
import numpy as np
from modinet.data import make_subject_folds, preload_flows
from modinet.training import TrainConfig, cross_validate

flows = preload_flows(flow_paths, root=flow_root)
folds = make_subject_folds(subjects, n_folds=5)
summary = cross_validate(
    flows, motion, au, labels, subjects, folds,
    n_classes=5, config=TrainConfig(),
)
print(summary["mean_uf1"], summary["mean_uar"])
```

The cross-validation is subject-disjoint: for each fold the fit, validation and
test subjects are disjoint, standardization statistics are estimated on the fit
subjects only, the best epoch is selected on the validation subjects, and the
test subjects are evaluated once. Predictions are pooled across folds and seeds
before scoring.

## Reproducibility

Everything needed to reproduce the reported results is in this repository.
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) documents the exact optical-flow
(TV-L1) and face-crop settings, the OpenGraphAU / MDMO / divergence-curl
descriptor construction, the hyperparameter search space, and the selected
per-setting configuration (optimizer, learning rate, schedule, trunk width) for
each dataset and label granularity. The subject-disjoint 5-fold splits used for
every result are provided as JSON under [`splits/`](splits/), one file per
dataset and granularity, each listing the fit / validation / test subjects of
every fold.

## Citation

A citation will be added once the associated paper is published.

## License

Released under the Apache License 2.0. See [`LICENSE`](LICENSE) for details.

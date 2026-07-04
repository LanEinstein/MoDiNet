# Reproducibility

This document records the exact preprocessing, search space, per-setting
configurations, and cross-validation splits behind the reported results, so the
paper's numbers can be reproduced from the code in this repository.

## Data splits (`splits/`)

Subject-disjoint 5-fold cross-validation splits for all three datasets at both
label granularities:

```
splits/{mmew,casme3,dfme}_{3,5}class_5fold_v1.json
```

Each file holds five folds; every fold lists its `fit_subjects`,
`val_subjects`, and `test_subjects`, which are mutually disjoint at both the
subject and the clip level. Folds are built once with split seed `20260613`;
the inner validation split is about 20% of the training subjects. DFME merges
the official train / test-A / test-B partitions before forming the
subject-disjoint folds, so the partitioning rule is identical across datasets.

## Optical flow

Onset-to-apex dense flow is computed with TV-L1
(`cv2.optflow.DualTVL1OpticalFlow`) on the aligned crops, using the default
parameters `tau=0.25`, `lambda=0.15`, `theta=0.3`, `nscales=5`, `warps=5`,
`epsilon=0.01`, `innerIterations=30`, `outerIterations=10`. Flow is saved as a
float32 `(224, 224, 2)` array.

## Face crop and alignment

dlib frontal-face detector and 68-point landmarks; eye-anchored in-plane
levelling rotation; a width-driven square crop with `forehead=0.10` headroom; a
single affine warp to `224x224` with `INTER_LINEAR` and `BORDER_REPLICATE`.
Crops are stored as BGR PNG.

## Descriptors (motion stack, 661-d)

- **ΔAU (41-d).** Apex-minus-onset change of OpenGraphAU intensities: MEFARG with
  a ResNet-50 backbone and the second-stage checkpoint (27 main + 14 sub = 41
  action units). Input `Resize(256) -> CenterCrop(224) -> ImageNet-normalized`
  RGB; sigmoid outputs.
- **MDMO (108-d).** Main directional mean optical-flow descriptor over 36
  landmark regions of interest.
- **Pooled divergence/curl (512-d).** Divergence and curl of the flow field,
  each mean-pooled on a 16x16 grid (256 + 256).

## Search space (fixed before any test evaluation)

- optimizer in {adamw, adamp, adabelief, adan, sam, sgd, madgrad, lion}
- trunk width in {(32,64,128), (48,96,192), (64,128,256)}
- learning rate: per-optimizer grid (adam-family {5e-3 ... 5e-5}; sgd
  {1e-1 ... 1e-4}; madgrad / lion around {3e-3 ... 1e-5})
- schedule in {cosine, exp}; epochs in {60, 100}
- fixed: batch size 64, weight decay 5e-2, dropout 0.3, patience 12, saliency
  spatial-pyramid pooling, balanced-softmax training with plain-logit inference.

The trunk width is set by a coarse validation search; the optimizer, learning
rate, and schedule are selected by 5-fold x 5-seed (seeds 4, 5, 7, 31, 42)
validation UF1. The test fold never enters fitting, standardization, or model
selection.

## Selected per-setting configurations

| Setting        | Optimizer | LR   | Schedule | Epochs | Trunk width   |
| -------------- | --------- | ---- | -------- | ------ | ------------- |
| CASME3 5-class | AdamW     | 1e-3 | cosine   | 60     | (32, 64, 128) |
| CASME3 3-class | AdamW     | 1e-3 | cosine   | 60     | (32, 64, 128) |
| MMEW 5-class   | AdamP     | 5e-3 | cosine   | 100    | (64, 128, 256)|
| MMEW 3-class   | AdamW     | 5e-3 | cosine   | 60     | (32, 64, 128) |
| DFME 5-class   | AdamW     | 1e-3 | cosine   | 60     | (32, 64, 128) |
| DFME 3-class   | SAM       | 1e-3 | cosine   | 60     | (48, 96, 192) |

All settings use batch size 64, weight decay 5e-2, and dropout 0.3.

## Metrics

Unweighted F1 (UF1, primary) and unweighted average recall (UAR), pooled over
the five folds and five seeds. Significance uses a paired subject-cluster
bootstrap (2000 resamples) that resamples whole subjects.

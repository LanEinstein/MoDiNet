"""Command-line entry point for subject-disjoint cross-validation of MoDiNet.

Expected input is a single ``.npz`` bundle with the arrays:

    flow_paths : (N,) str    paths to per-clip optical-flow files, each (H, W, 2)
    motion     : (N, D_m)    motion descriptor stack for the anchor branch
    au         : (N, D_a)    action-unit change for the auxiliary branch
    labels     : (N,)        integer class labels
    subjects   : (N,)        subject identifier per clip

The motion descriptor stack is typically the concatenation of action units,
MDMO and the pooled divergence/curl descriptor from ``modinet.features.geometry``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from modinet.data import make_subject_folds, preload_flows
from modinet.training import TrainConfig, cross_validate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="path to the .npz input bundle")
    parser.add_argument("--flow-root", default=None, help="root directory for relative flow paths")
    parser.add_argument("--n-classes", type=int, required=True)
    parser.add_argument("--folds", default=None, help="optional JSON file with explicit fold definitions")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seeds", default="4,5,7,31,42")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--p-drop", type=float, default=0.3)
    parser.add_argument("--pooling", default="mag_spp", choices=["gap", "spp", "mag_spp"])
    parser.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd", "sam"])
    parser.add_argument("--schedule", default="cosine", choices=["cosine", "exp", "none"])
    parser.add_argument("--widths", default="32,64,128")
    parser.add_argument("--out", default=None, help="optional path to write the summary JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = np.load(args.data, allow_pickle=True)
    flow_paths = [str(p) for p in bundle["flow_paths"]]
    motion = bundle["motion"].astype(np.float64)
    au = bundle["au"].astype(np.float64)
    labels = bundle["labels"].astype(np.int64)
    subjects = [str(s) for s in bundle["subjects"]]

    flows = preload_flows(flow_paths, root=args.flow_root)

    if args.folds is not None:
        folds = json.loads(open(args.folds).read())["folds"]
    else:
        folds = make_subject_folds(subjects, n_folds=args.n_folds)

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        p_drop=args.p_drop,
        pooling=args.pooling,
        optimizer=args.optimizer,
        schedule=args.schedule,
        widths=tuple(int(w) for w in args.widths.split(",")),
    )
    seeds = tuple(int(s) for s in args.seeds.split(","))

    summary = cross_validate(
        flows, motion, au, labels, subjects, folds, args.n_classes, config, seeds=seeds
    )
    print(json.dumps(summary, indent=2))
    if args.out is not None:
        with open(args.out, "w") as handle:
            json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()

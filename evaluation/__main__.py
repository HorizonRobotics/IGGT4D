# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run an IGGT4D benchmark from a repository checkout."""

import argparse
import importlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "pyproject.toml").is_file():
    ROOT = Path.cwd()
STATIC = ("hiroom", "eth3d", "7scenes", "scannetpp")
DYNAMIC = ("sintel", "bonn", "tum", "waymo", "pointodyssey")
SEM = ("waymo", "scannetpp")
INS = (*SEM, "hoi4d", "pointodyssey")


def main():
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    tasks_by_name = {
        "geo_da3": ("geometry.eval_da3", STATIC),
        "geo_dynamic": ("geometry.eval_dynamic", DYNAMIC),
        "instance": ("ins_sem.eval_instance", INS),
        "semantic": ("ins_sem.eval_semantic", SEM),
    }
    for task, (_, choices) in tasks_by_name.items():
        cmd = tasks.add_parser(task)
        cmd.add_argument("--data", type=Path, default=ROOT / "benchmarks")
        cmd.add_argument("--output", type=Path, default=ROOT / "outputs/evaluation")
        cmd.add_argument(
            "--datasets", nargs="+", metavar="DATASET", default=choices,
            help="Datasets to evaluate (default: " + ", ".join(choices) + ")",
        )
        cmd.add_argument("--scene", help="Evaluate a single scene (use one dataset)")
        if task in ("geo_da3", "geo_dynamic", "instance"):
            cmd.add_argument("--weights", type=Path, default=ROOT / "checkpoints/model.safetensors")
        if task in ("geo_da3", "geo_dynamic"):
            cmd.add_argument("--mode", choices=["full", "stream"], default="stream")
        else:
            cmd.add_argument("--split", choices=["short", "long"], default="short")
            cmd.add_argument(
                "--mode", choices=["online", "offline"], default="offline",
                help="Evaluation protocol for streaming predictions: frame-by-frame or whole-scene (default).",
            )
        if task == "geo_da3":
            cmd.add_argument("--keep-intermediates", action="store_true",
                             help="Keep DA3 prediction archives, GT metadata and fused point clouds")
        if task == "geo_dynamic":
            cmd.add_argument("--keep-intermediates", action="store_true",
                             help="Save per-scene depth and camera predictions to predictions.npz")
        if task == "instance":
            cmd.add_argument("--keep-intermediates", action="store_true",
                             help="Save per-frame instance embeddings and per-scene depth and camera predictions")
        if task == "semantic":
            cmd.add_argument("--encoder", choices=("lseg", "openseg"),
                             help="Override the default visual encoder for the selected datasets")
            cmd.add_argument("--keep-intermediates", action="store_true",
                             help="Cache raw visual embeddings for reuse across runs")
            cmd.add_argument("--lseg-checkpoint", type=Path, default=ROOT / "checkpoints/lseg/demo_e200.ckpt")
            cmd.add_argument("--openseg-model", type=Path, default=ROOT / "checkpoints/openseg_exported_clip")
    args = parser.parse_args()
    module, supported = tasks_by_name[args.task]
    if args.task == "geo_da3":
        supported += ("dtu", "dtu64")
    for dataset in args.datasets:
        if dataset not in supported:
            parser.error(f"Unknown {args.task} dataset: {dataset}")
    if args.scene and len(args.datasets) != 1:
        parser.error("--scene requires exactly one dataset")
    args.output = args.output.resolve()
    args.data = args.data.resolve()
    if hasattr(args, "weights"):
        os.environ["IGGT4D_CHECKPOINT_PATH"] = str(args.weights.resolve(strict=True))
    importlib.import_module("evaluation." + module).run(args)


if __name__ == "__main__":
    main()

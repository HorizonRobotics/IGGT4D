# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Read benchmark splits and write per-scene outputs and metric summaries."""

import json
import os
import tempfile
from pathlib import Path
from statistics import mean

import numpy as np


def save_geometry_predictions(path, pred, image_paths, data_root):
    """Store model-space predictions with their ordered RGB paths relative to the benchmark root."""
    arrays = {
        "image_files": np.array([Path(p).relative_to(data_root).as_posix() for p in image_paths]),
        "depth": pred.depth,
        "extrinsics": pred.extrinsics,
        "intrinsics": pred.intrinsics,
    }
    if pred.conf is not None:
        arrays["conf"] = pred.conf
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        archive = Path(tmp) / path.name
        np.savez_compressed(archive, **arrays)
        archive.replace(path)


def save_array(path, array):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            np.save(tmp, array)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        try:
            json.dump(obj, tmp, indent=2, allow_nan=False)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def dataset_root(args, ds):
    return args.data / "ins_sem_bench" / ds


def ins_sem_output(args, task):
    split = args.split if args.mode == "offline" else f"{args.split}_online"
    return args.output / "ins_sem" / task / split


def read_split(directory, split):
    return json.loads((directory / (split + ".json")).read_text())["scenes"]


def scenes(args, ds):
    items = read_split(dataset_root(args, ds), args.split)
    return {args.scene: items[args.scene]} if args.scene else items


def summary(root, args, scores, average=None):
    result = dict(scores)
    result["Avg"] = (
        average
        if average is not None
        else {
            k: mean(row[k] for row in scores.values() if k in row)
            for k in sorted(set().union(*scores.values()))
        }
    )
    # Subset runs cannot overwrite the standard aggregate.
    name = "-".join(args.datasets)
    if args.scene:
        name += "-" + args.scene.replace("/", "_")
    write(root / ("summary-" + name + ".json"), result)
    print(json.dumps(result, indent=2))

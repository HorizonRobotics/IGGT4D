# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Score IGGT4D geometry with the DA3 dataset readers and evaluator."""

import json
import random
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from addict import Dict

from iggt4d.api import IGGT4D
from iggt4d.utils.geometry import as_homogeneous
from ..benchmark_io import summary, write
from ..third_party.da3.dtu import DTU
from ..third_party.da3.dtu64 import DTU64
from ..third_party.da3.eth3d import ETH3D
from ..third_party.da3.hiroom import HiRoomDataset
from ..third_party.da3.metrics import compute_pose
from ..third_party.da3.scannetpp import ScanNetPP
from ..third_party.da3.sevenscenes import SevenScenes

DATASETS = {
    "hiroom": HiRoomDataset, "eth3d": ETH3D, "7scenes": SevenScenes,
    "scannetpp": ScanNetPP, "dtu": DTU, "dtu64": DTU64,
}


def ordered_frames(dataset, scene, root, manifest):
    """Apply the same frame permutation to RGB, calibration and per-view metadata."""
    data = dataset.get_data(scene)
    if manifest is None:
        if len(data.image_files) <= 100:
            return data
        indices = list(range(len(data.image_files)))
        random.Random(42).shuffle(indices)
        indices = sorted(indices[:100])
    else:
        by_path = {Path(p).resolve(): i for i, p in enumerate(data.image_files)}
        indices = [by_path[(root / path).resolve()] for path in manifest[scene]]
    if len(indices) != len(set(indices)):
        raise ValueError(f"Duplicate frames in {scene}")

    aux = Dict()
    for key, value in data.aux.items():
        if isinstance(value, np.ndarray) and len(value) == len(data.image_files):
            value = value[indices]
        elif isinstance(value, list) and len(value) == len(data.image_files):
            value = [value[i] for i in indices]
        aux[key] = value
    return Dict(
        image_files=[data.image_files[i] for i in indices],
        intrinsics=data.intrinsics[indices],
        extrinsics=data.extrinsics[indices],
        aux=aux,
    )


def export_prediction(model, frames, folder, streaming, posed):
    """Write the mini_npz that DA3 uses for both pose scoring and TSDF fusion."""
    camera = (
        dict(extrinsics=frames.extrinsics, intrinsics=frames.intrinsics)
        if posed
        else dict(align_to_input_ext_scale=False)
    )
    pred = model.inference(
        frames.image_files, streaming=streaming, run_instance=False,
        ref_view_strategy="first", **camera,
    )
    path = folder / "exports/mini_npz/results.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(depth=np.round(pred.depth, 8), extrinsics=pred.extrinsics, intrinsics=pred.intrinsics)
    if pred.conf is not None:
        arrays["conf"] = np.round(pred.conf, 2)
    np.savez_compressed(path, **arrays)
    # Fusion reloads these paths to pair each prediction with the reordered GT.
    np.savez_compressed(
        folder / "exports/gt_meta.npz", image_files=np.asarray(frames.image_files),
        extrinsics=frames.extrinsics, intrinsics=frames.intrinsics,
    )
    return str(path), pred.extrinsics


def evaluate(args, model, root, ds):
    manifest = None
    if ds not in ("dtu", "dtu64"):
        order_file = root / "streaming_frame_orders" / f"{ds}.json"
        manifest = json.loads(order_file.read_text())["scenes"]

    output = args.output / "geo" / "da3" / args.mode / ds
    dataset = DATASETS[ds](root / ds)
    scenes = [args.scene] if args.scene else (manifest if manifest is not None else dataset.SCENES)
    if not scenes:
        raise ValueError(f"No scenes for {ds} under {root}")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene in scenes:
        frames = ordered_frames(dataset, scene, root / ds, manifest)
        row = {}
        for posed in ([False] if ds == "dtu64" else [False, True]):
            folder = output / "model_results" / ds / scene / ("posed" if posed else "unposed")
            workspace = nullcontext(folder) if args.keep_intermediates else TemporaryDirectory(dir=output)
            with workspace as work:
                folder = Path(work)
                result, extrinsics = export_prediction(model, frames, folder, args.mode == "stream", posed)
                if not posed:
                    pose = compute_pose(
                        torch.from_numpy(as_homogeneous(extrinsics)),
                        torch.from_numpy(as_homogeneous(frames.extrinsics)),
                    )
                    row.update({k: float(pose[k]) for k in ("auc03", "auc30")})
                if ds != "dtu64":
                    mode = "recon_posed" if posed else "recon_unposed"
                    ply = str(folder / "exports" / mode / "pcd.ply")
                    dataset.fuse3d(scene, result, ply, mode)
                    metrics = dataset.eval3d(scene, ply)
                    for key in ("fscore", "overall"):
                        if key in metrics:
                            row[f"{mode}/{key}"] = float(metrics[key])
        write(output / "scores" / scene / "metrics.json", row)
        rows.append(row)
    return {k: mean(row[k] for row in rows) for k in rows[0]}


def run(args):
    root = (args.data / "geo_bench/da3_bench").resolve(strict=True)
    model = IGGT4D().cuda().eval()
    scores = {ds: evaluate(args, model, root, ds) for ds in args.datasets}
    work = args.output / "geo" / "da3"
    static = [row for ds, row in scores.items() if ds not in ("dtu", "dtu64")]
    avg = {k: mean(row[k] for row in static) for k in static[0]} if static else {}
    summary(work / args.mode, args, scores, avg)

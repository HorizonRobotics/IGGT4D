# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate depth and camera motion on the same ordered RGB sequence."""

from statistics import mean

import numpy as np

from iggt4d.api import IGGT4D
from . import dynamic_sequences as data
from ..third_party.spatialbench import metrics as spatial_metrics
from ..benchmark_io import dataset_root, read_split, save_geometry_predictions, summary, write


def load_scenes(args, ds):
    if ds in ("waymo", "pointodyssey"):
        directory = dataset_root(args, ds)
        manifest = read_split(directory, "long")
        if args.scene:
            manifest = {args.scene: manifest[args.scene]}
        return data.shared_scenes(directory, ds, manifest)

    directory = args.data / "geo_bench/dynamic_bench"
    readers = {"sintel": data.load_sintel, "bonn": data.load_bonn, "tum": data.load_tum}
    return readers[ds](directory, scene_id=args.scene)


def score_scene(pred, scene):
    """Align depth with one median scale per sequence and score camera-to-world poses."""
    gt, valid = data._load_scene_depth(scene)
    depth = data._resize_prediction(pred.depth, gt.shape[1:])
    valid &= np.isfinite(depth) & (depth > 0)
    if scene.source_dataset == "sintel":
        valid &= gt < 70
    scale = np.median(gt[valid]) / (np.median(depth[valid]) + 1e-8)
    scores = spatial_metrics.depth_scores(depth[valid] * scale, gt[valid])
    scores.update(spatial_metrics.pose_scores(data._invert_w2c(pred.extrinsics), scene.gt_c2w))
    return scores


def run(args):
    root = args.output / "geo" / "dynamic" / args.mode
    model = IGGT4D().cuda().eval()
    scores = {}
    for ds in args.datasets:
        scenes = load_scenes(args, ds)
        if not scenes:
            raise ValueError(f"No complete scenes for {ds} under {args.data}")
        rows = []
        for scene in scenes:
            pred = model.inference(
                [str(p) for p in scene.image_paths],
                streaming=args.mode == "stream",
                run_instance=False,
                align_to_input_ext_scale=False,
                ref_view_strategy="first",
                process_res=504,
                process_res_method="upper_bound_resize",
            )
            row = score_scene(pred, scene)
            scene_dir = root / ds / scene.scene_id
            if args.keep_intermediates:
                save_geometry_predictions(scene_dir / "predictions.npz", pred, scene.image_paths, args.data)
            write(scene_dir / "metrics.json", row)
            rows.append(row)
        scores[ds] = {key: mean(row[key] for row in rows) for key in rows[0]}

    summary(root, args, scores)

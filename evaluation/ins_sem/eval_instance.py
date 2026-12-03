# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Generate temporal instance masks and score their per-frame GT matches."""

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from iggt4d.api import IGGT4D
from iggt4d.streaming_cluster import StreamingInstanceClusterer
from iggt4d.utils.instance_visualization import mask_to_evaluation_ids
from ..benchmark_io import dataset_root, ins_sem_output, save_array, save_geometry_predictions, scenes, summary, write


def instance_counts(mask, gt):
    """Return matched IoU sum, successful matches and visible GT object count."""
    labels, indices = np.unique(mask, return_inverse=True)
    gt_labels, targets = np.unique(gt, return_inverse=True)
    pred = cv2.resize(
        indices.reshape(mask.shape).astype("int32"), gt.shape[::-1], interpolation=cv2.INTER_NEAREST
    )
    pairs = pred.ravel() * len(gt_labels) + targets.ravel()
    counts = np.bincount(pairs, minlength=len(labels) * len(gt_labels)).reshape(len(labels), -1)
    unions = counts.sum(0) + counts.sum(1)[:, None] - counts
    iou = (counts / np.maximum(unions, 1))[np.ix_(labels != 0, gt_labels != 0)]
    matched = iou[linear_sum_assignment(-iou)]
    kept = matched[matched >= 0.1]
    return np.array([kept.sum(), len(kept), iou.shape[1]])


@torch.inference_mode()
def run(args):
    model = IGGT4D().cuda().eval()
    root = ins_sem_output(args, "instance")
    scores = {}
    for ds in args.datasets:
        total = np.zeros(3)
        for scene, frames in scenes(args, ds).items():
            source = dataset_root(args, ds) / scene
            dest = root / ds / scene
            dest.mkdir(parents=True, exist_ok=True)
            # Publish the scene manifest only after every mask is complete.
            (dest / "scene.json").unlink(missing_ok=True)
            paths = [str(source / "image" / f) for f in frames]
            inputs = model._preprocess_inputs(paths, None, None, 504, "upper_bound_resize")
            inputs = model._prepare_model_inputs(*inputs, streaming=True)
            raw = model._run_model_forward(
                *inputs, streaming=True, run_instance=True, cluster_instances=False
            )
            features = raw["ins_feature"][0].permute(0, 2, 3, 1)
            cluster = StreamingInstanceClusterer(
                0.95, 0.90, 50, rewrite_history_on_merge=args.mode == "offline"
            )
            feature_dir = dest / "ins_features"
            if args.keep_intermediates:
                save_geometry_predictions(
                    dest / "predictions.npz", model._convert_to_prediction(raw), paths, args.data
                )
                feature_dir.mkdir(exist_ok=True)
            events = {}
            for i, feat in enumerate(features):
                if args.keep_intermediates:
                    save_array(feature_dir / (Path(frames[i]).stem + ".npy"), feat.float().cpu().numpy())
                mask = cluster(feat.cuda().permute(2, 0, 1).contiguous().permute(1, 2, 0))
                # Freeze this frame before a later cluster merge can rewrite its IDs.
                if args.mode == "online":
                    save_array(
                        dest / (Path(frames[i]).stem + ".npy"), mask_to_evaluation_ids(mask.numpy())
                    )
                    if cluster.last_id_remap is not None:
                        events[i] = {
                            j + 1: k + 1 for j, k in enumerate(cluster.last_id_remap.tolist()) if j != k
                        }
            counts = np.zeros(3)
            for i, f in enumerate(frames):
                stem = Path(f).stem
                path = dest / (stem + ".npy")
                if args.mode == "offline":
                    save_array(path, mask_to_evaluation_ids(cluster.saved_masks[i].numpy()))
                counts += instance_counts(
                    np.load(path), np.load(source / "ins" / ("ins_" + stem + ".npy"))
                )
            write(dest / "scene.json", dict(frames=frames, events=events, counts=counts.tolist()))
            total += counts
            del raw, features, inputs, cluster
        scores[ds] = dict(zip(("T-mIoU", "T-SR"), 100 * total[:2] / total[2]))
    summary(root, args, scores)

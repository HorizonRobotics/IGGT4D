# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Streaming geometry and multi-view instance supervision for the public datasets."""

import torch
import torch.nn.functional as F

from iggt4d.model.transform import extri_intri_to_pose_encoding
from iggt4d.utils.geometry import affine_inverse, as_homogeneous


def camera_rays(intrinsic, c2w, height, width, offset=0.0):
    y, x = torch.meshgrid(
        torch.arange(height, device=c2w.device, dtype=c2w.dtype) + offset,
        torch.arange(width, device=c2w.device, dtype=c2w.dtype) + offset,
        indexing="ij",
    )
    fx, fy = intrinsic[..., 0, 0, None, None], intrinsic[..., 1, 1, None, None]
    cx, cy = intrinsic[..., 0, 2, None, None], intrinsic[..., 1, 2, None, None]
    u, v = (x - cx) / fx, (y - cy) / fy
    local = torch.stack((u, v, torch.ones_like(u)), dim=-1)
    return torch.einsum("btij,bthwj->bthwi", c2w[..., :3, :3], local)


@torch.no_grad()
def geometry_targets(batch, first_frame=True, first_frame_quantile=1.0):
    depth = batch["depth"].float()
    valid = depth > 1e-8
    w2c = as_homogeneous(batch["extrinsic"].float())
    aligned = w2c @ affine_inverse(w2c[:, :1])
    c2w = affine_inverse(aligned)
    height, width = depth.shape[-2:]
    directions = camera_rays(batch["intrinsic"], c2w, height, width)
    points = depth[..., None] * directions + c2w[..., None, None, :3, 3]
    selected = slice(0, 1) if first_frame else slice(None)
    scales = []
    for cloud, mask in zip(points[:, selected], valid[:, selected]):
        distances = cloud[mask].norm(dim=-1)
        if first_frame and distances.numel() and 0 < first_frame_quantile < 1:
            distances = distances[
                distances <= torch.quantile(distances, first_frame_quantile)
            ]
        scales.append(
            distances.mean().clamp_min(0.1)
            if distances.numel()
            else depth.new_tensor(1.0)
        )
    scale = torch.stack(scales)
    c2w[..., :3, 3] /= scale[:, None, None]
    return dict(
        depth=depth / scale[:, None, None, None],
        points=points / scale[:, None, None, None, None],
        valid_depth=valid,
        # All datasets use the same frame gate: strictly more than 10% valid depth.
        valid_frame=valid.float().mean((-2, -1)) > 0.1,
        c2w=c2w,
        intrinsic=batch["intrinsic"],
    )


def mean_or_zero(values):
    return values.mean() if values.numel() else values.sum()


def trim_depth(values, quantile):
    if values.numel() <= 1000 or not 0 < quantile < 1:
        return values
    values = values.clamp(max=100)
    rank = round(quantile * (values.numel() - 1))
    detached = values.detach()
    if torch.are_deterministic_algorithms_enabled():
        threshold = detached.sort().values[rank]
    else:
        threshold = detached.kthvalue(rank + 1).values
    keep = values < threshold
    return values[keep] if keep.sum() > 1000 else values


def point_loss(pred, target, *, quantile=0.98, point_gate=0.0):
    """L1 world points O + D V; the detached error also gates bad samples."""
    depth = pred["depth"].float()
    valid_frame = target["valid_frame"]
    valid = valid_frame[..., None, None] & target["valid_depth"]
    ray = pred["ray"].float()
    b, t, h, w = depth.shape
    rh, rw = ray.shape[2:4]
    up = ray.permute(0, 1, 4, 2, 3).reshape(b * t, 6, rh, rw)
    up = F.interpolate(up, (h, w), mode="bilinear", align_corners=True)
    up = up.reshape(b, t, 6, h, w).permute(0, 1, 3, 4, 2)
    point_error = (
        up[..., 3:] + depth[..., None] * up[..., :3] - target["points"]
    ).abs()
    ids = torch.arange(b, device=depth.device)[:, None, None, None].expand_as(depth)[
        valid
    ]
    error = point_error[valid]
    if error.shape[0] < 100:
        error, ids = error[:0], ids[:0]
    if error.numel() and 0 < quantile < 1:
        distances = error.detach().mean(-1)
        sample = distances
        if distances.numel() > 16_000_000:
            sample = distances[
                torch.randperm(distances.numel(), device=depth.device)[:1_000_000]
            ]
        keep = distances <= torch.quantile(sample, quantile)
        error, ids = error[keep], ids[keep]
    good = depth.new_ones(b)
    if point_gate > 0:
        for i in range(b):
            subset = error.detach()[ids == i]
            if subset.numel():
                good[i] = subset.mean() <= point_gate
    weight = good
    return {"geometry/point": mean_or_zero(error * weight[ids, None])}, good


def depth_loss(pred, target, weight, *, quantile=0.98, confidence_alpha=0.2):
    """Depth L1, confidence-weighted L1 and adjacent-pixel gradient loss."""
    depth = pred["depth"].float()
    gt_depth = target["depth"]
    valid = target["valid_frame"][..., None, None] & target["valid_depth"]
    terms = {}
    pixel_weights = weight[:, None, None, None].expand_as(depth)
    delta = (depth - gt_depth).abs()
    mask = valid if valid.sum() >= 100 else torch.zeros_like(valid)
    confidence = pred["depth_conf"][mask].float()
    regression = delta[mask]
    terms["geometry/depth_l1"] = mean_or_zero(
        trim_depth(regression * pixel_weights[mask], quantile)
    )
    conf_error = (
        regression * confidence - confidence_alpha * confidence.log()
    ) * pixel_weights[mask]
    terms["geometry/depth_confidence"] = mean_or_zero(trim_depth(conf_error, quantile))
    grad = depth.sum() * 0.0
    for axis in (-2, -1):
        left = [slice(None)] * depth.ndim
        right = left.copy()
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        left, right = tuple(left), tuple(right)
        pair = mask[left] & mask[right]
        diff = ((depth[right] - depth[left]) - (gt_depth[right] - gt_depth[left])).abs()
        grad = grad + mean_or_zero((diff * pixel_weights[left])[pair])
    terms["geometry/depth_gradient"] = grad

    return terms


def ray_loss(pred, target, weight):
    """L1 ray direction and origin at the decoder's ray resolution."""
    ray = pred["ray"].float()
    h, w = target["depth"].shape[-2:]
    rh, rw = ray.shape[2:4]
    valid_frame = target["valid_frame"]
    terms = {}
    c2w, k = target["c2w"], target["intrinsic"]
    scaled = k.clone()
    scaled[..., 0, :] *= rw / w
    scaled[..., 1, :] *= rh / h
    direction = camera_rays(scaled, c2w, rh, rw, offset=0.5)
    origin = c2w[..., None, None, :3, 3]
    for key, diff in (
        ("ray_direction", ray[..., :3] - direction),
        ("ray_origin", ray[..., 3:] - origin),
    ):
        terms["geometry/" + key] = mean_or_zero(
            (diff.abs().sum(-1) * weight[:, None, None, None])[valid_frame]
        )
    return terms


def camera_loss(pred, target, weight):
    """L1 translation, sign-invariant quaternion distance and focal encoding."""
    b, t, h, w = target["depth"].shape
    valid_frame = target["valid_frame"]
    c2w, k = target["c2w"], target["intrinsic"]
    terms = {}
    pose_gt = extri_intri_to_pose_encoding(c2w[..., :3, :], k, (h, w))[valid_frame]
    pose = pred["pose_enc"][valid_frame]
    cam_weight = weight[:, None].expand(b, t)[valid_frame]
    delta = (pose - pose_gt).abs()
    terms["geometry/camera_translation"] = mean_or_zero(
        (delta[:, :3] * cam_weight[:, None]).clamp(max=100)
    )
    quat_error = torch.minimum(
        delta[:, 3:7].sum(1), (pose[:, 3:7] + pose_gt[:, 3:7]).abs().sum(1)
    )
    terms["geometry/camera_rotation"] = mean_or_zero(quat_error * cam_weight)
    terms["geometry/camera_focal"] = mean_or_zero(delta[:, 7:] * cam_weight[:, None])
    return terms


def geometry_loss(pred, target, *, config):
    """Return weighted depth, ray, point, and camera loss contributions."""
    depth_cfg, point_cfg = config.get("depth", {}), config.get("point", {})
    ray_cfg, camera_cfg = config.get("ray", {}), config.get("camera", {})
    terms, good = point_loss(pred, target,
        quantile=point_cfg.get("valid_quantile", 0.98),
        point_gate=point_cfg.get("bad_sample_threshold", 0.0))
    weight = good
    terms["geometry/point"] *= point_cfg.get("weight", 1.0)
    depth_terms = depth_loss(pred, target, weight,
        quantile=depth_cfg.get("valid_quantile", 0.98),
        confidence_alpha=depth_cfg.get("confidence_alpha", 0.2))
    for name, key in (("depth_l1", "l1_weight"), ("depth_confidence", "confidence_weight"),
                      ("depth_gradient", "gradient_weight")):
        terms["geometry/" + name] = depth_terms["geometry/" + name] * depth_cfg.get("weight", 1.0) * depth_cfg.get(key, 1.0)
    for name, value in ray_loss(pred, target, weight).items():
        key = "direction_weight" if name.endswith("direction") else "origin_weight"
        terms[name] = value * ray_cfg.get("weight", 1.0) * ray_cfg.get(key, 1.0)
    for name, value in camera_loss(pred, target, weight).items():
        key = name.split("/")[-1].removeprefix("camera_") + "_weight"
        default = 0.5 if key == "focal_weight" else 1.0
        terms[name] = value * camera_cfg.get("weight", 1.0) * camera_cfg.get(key, default)
    return terms, good


def instance_loss(
    feature,
    batch,
    *,
    margins,
    weights,
    min_pixels=50,
    sample_weights=None,
    hard_negative_mining=True,
):
    """Use nearest-center negatives for intra-push, or all pairs when disabled."""
    feature = feature.float()
    b, t, _, h, w = feature.shape
    mask = batch["ins_mask"]
    ignore = batch["ignore_mask"]
    if mask.shape[-2:] != (h, w):
        # Nearest-neighbour indexing preserves integer IDs exactly at feature resolution.
        rows = torch.arange(h, device=mask.device) * mask.shape[-2] // h
        cols = torch.arange(w, device=mask.device) * mask.shape[-1] // w
        mask = mask[:, :, rows[:, None], cols]
        ignore = ignore[:, :, rows[:, None], cols]
    keys = ("intra_pull", "intra_push", "cross_pull", "cross_push")
    zero = feature.flatten()[:0].sum()
    sums = {key: zero for key in keys}
    counts = {key: zero.detach() for key in keys}
    for i in range(b):
        weight = (
            sample_weights[i] if sample_weights is not None else feature.new_tensor(1.0)
        )
        centers, times, ids = [], [], []
        for j in range(t):
            labels = mask[i, j]
            foreground = (labels > 0) & ~ignore[i, j]
            instance_ids, areas = labels[foreground].unique(return_counts=True)
            keep = instance_ids[areas >= min_pixels]
            if not len(keep):
                continue
            pixels = feature[i, j].permute(1, 2, 0)
            mus, pull = [], []
            for instance_id in keep:
                selected = pixels[(labels == instance_id) & foreground]
                mu = F.normalize(selected.mean(0), dim=0)
                d = ((selected - mu).square().sum(-1) + 1e-8).sqrt()
                mus.append(mu)
                pull.append(F.relu(d - margins[0]).mean())
            means = torch.stack(mus)
            sums["intra_pull"] = sums["intra_pull"] + torch.stack(pull).mean() * weight
            counts["intra_pull"] = counts["intra_pull"] + weight
            if len(keep) > 1:
                dist = torch.cdist(means, means)
                diagonal = torch.eye(len(keep), device=feature.device, dtype=torch.bool)
                if hard_negative_mining:
                    # Keep the nearest min(5, K // 2) negative centers per instance.
                    negatives = (
                        dist.masked_fill(diagonal, torch.inf)
                        .topk(min(5, len(keep) // 2), largest=False)
                        .values
                    )
                else:
                    negatives = dist[~diagonal]
                sums["intra_push"] = (
                    sums["intra_push"] + F.relu(margins[1] - negatives).mean() * weight
                )
                counts["intra_push"] = counts["intra_push"] + weight
            centers.append(means)
            ids.append(keep)
            times.append(torch.full_like(keep, j))
        if len(centers) < 2:
            continue
        means, labels, frames = torch.cat(centers), torch.cat(ids), torch.cat(times)
        # Symmetric cross-frame supervision: both centers receive gradients.
        distance = torch.cdist(means, means)
        different_frames = frames[:, None] != frames[None, :]
        same = labels[:, None] == labels[None, :]
        for key, pairs, penalty in (
            ("cross_pull", same & different_frames, distance - margins[2]),
            ("cross_push", ~same & different_frames, margins[3] - distance),
        ):
            if pairs.any():
                sums[key] = sums[key] + F.relu(penalty[pairs]).mean() * weight
                counts[key] = counts[key] + weight
    terms = {
        "instance/" + key: sums[key] / counts[key].clamp_min(1e-6) * wgt
        for key, wgt in zip(keys, weights)
    }
    return terms

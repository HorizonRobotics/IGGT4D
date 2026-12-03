# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Shared frame sampling and RGB, mask and depth alignment for HOI4D and RE10K."""

import cv2
import numpy as np
from PIL import Image

from .temporal_sampling import sample_temporal_indices


def read_geometry_views(dataset, index, count, resolution, rng):
    scene = dataset.scene_metadata[index]
    ids = scene["frame_ids"]
    positions = sample_temporal_indices(
        len(ids),
        count,
        dataset.frame_gap,
        rng,
        timesteps=np.asarray(ids),
    )
    offset = int(rng.integers(dataset.aug_crop)) if dataset.aug_crop > 1 else None
    arrays = dataset.scene_arrays(scene, ("depth", "intrinsics", "extrinsics"))
    return [
        _read_frame(dataset, scene, arrays, pos, resolution, rng, offset)
        for pos in positions
    ]


def _read_frame(dataset, scene, arrays, position, resolution, rng, offset):
    frame = scene["frame_ids"][position]
    row = scene["array_rows"][position]
    paths = scene["modalities"]
    rgb_path = dataset.root / paths["rgb"] / scene["rgb_files"][position]
    rgb = cv2.imread(str(rgb_path))
    if rgb is None:
        raise OSError(f"Cannot read {rgb_path}")
    mask = dataset.read_instances(dataset.root / paths["instances"], frame)
    h, w = scene["depth_shape"]
    src_h, src_w = rgb.shape[:2]
    if (src_h, src_w) != (h, w):
        interpolation = cv2.INTER_CUBIC if w > src_w or h > src_h else cv2.INTER_AREA
        rgb = cv2.resize(rgb, (w, h), interpolation=interpolation)
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    depth = dataset._valid_depth(np.asarray(arrays["depth"][row], dtype=np.float32))
    intrinsics = arrays["intrinsics"]
    k = np.array(
        intrinsics if intrinsics.ndim == 2 else intrinsics[row], dtype=np.float32
    )
    if dataset.dataset_name == "hoi4d" and "ZY20210800003" in scene["scene_id"]:
        rgb, mask, depth = rgb[:-10, 5:], mask[:-10, 5:], depth[:-10, 5:]
        k[0, 2] -= 5
    image = Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
    image, depth, mask, k = dataset._crop_resize_if_necessary(
        image,
        depth,
        k,
        mask,
        resolution,
        rng=rng,
        info=str(rgb_path),
        aug_crop_offset=offset,
    )
    return dict(
        img=image,
        depthmap=depth,
        camera_intrinsics=k,
        seg_mask=mask,
        camera_pose=np.array(arrays["extrinsics"][row], dtype=np.float32),
        scene_name=scene["scene_id"],
        image_name=f"frame_{frame:05d}",
        sampling_id=frame,
    )

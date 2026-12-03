# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Processed RoboTwin episodes and their random-background variants."""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .common.base import SequenceDataset
from .common.temporal_sampling import (
    complete_unique_temporal_indices,
    repeat_in_temporal_order,
    short_temporal_unique_count,
    temporal_successors,
)


def _as_w2c(extrinsic: Any) -> np.ndarray:
    extrinsic = np.asarray(extrinsic, dtype=np.float32)
    if extrinsic.shape == (4, 4):
        return extrinsic
    if extrinsic.shape == (3, 4):
        result = np.eye(4, dtype=np.float32)
        result[:3] = extrinsic
        return result
    raise ValueError(f"Expected a 3x4 or 4x4 extrinsic, got {extrinsic.shape}")


def _read_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


class RoboTwin(SequenceDataset):
    dataset_name = "robotwin"

    def __init__(
        self,
        *,
        depth_scale=0.001,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.depth_scale = depth_scale
        self.sampling_retry_count = 10
        self.allow_duplicate_img = True

    def _get_views(self, index, count, resolution, rng):
        scene = self.scene_metadata[index]
        frames = self._sample_nearby(scene, count, rng)
        return self._load_sampled_views(scene, frames, resolution, rng)

    @staticmethod
    def _scene_timesteps(scene: dict[str, Any]) -> np.ndarray:
        return np.asarray(scene["frame_ids"], dtype=np.int64)

    def _pad_ids(
        self,
        ids: list[int],
        num_images: int,
        count: int,
        rng: np.random.Generator,
        *,
        sort_output: bool = True,
    ) -> np.ndarray:
        unique_ids = list(dict.fromkeys(int(frame_id) for frame_id in ids))
        if len(unique_ids) >= count:
            result = unique_ids[:count]
            return np.asarray(
                sorted(result) if sort_output else result,
                dtype=np.int64,
            )
        if num_images >= count:
            return complete_unique_temporal_indices(
                unique_ids,
                num_images,
                count,
                rng,
                sort_output=sort_output,
            )
        if not self.allow_duplicate_img:
            raise ValueError(
                f"Cannot sample {count} unique frames from {num_images} frames"
            )
        if not unique_ids:
            unique_ids = [int(rng.integers(num_images))]
        repeated = repeat_in_temporal_order(
            sorted(unique_ids) if sort_output else unique_ids,
            count,
        )
        return np.asarray(repeated, dtype=np.int64)

    def _sample_nearby(
        self,
        scene: dict[str, Any],
        count: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        num_images = len(scene["frame_ids"])
        if count <= 1:
            return np.asarray([int(rng.integers(num_images))], dtype=np.int64)
        timesteps = self._scene_timesteps(scene)
        min_gap, max_gap = self.frame_gap
        target_unique = short_temporal_unique_count(num_images, count, rng)
        all_ids, successors, longest = temporal_successors(timesteps, self.frame_gap)

        if int(longest.max()) >= target_unique:
            starts = all_ids[longest >= target_unique]
            ids = [int(rng.choice(starts))]
            while len(ids) < target_unique:
                remaining = target_unique - len(ids)
                candidates = successors[ids[-1]]
                candidates = candidates[longest[candidates] >= remaining]
                ids.append(int(rng.choice(candidates)))
            return self._pad_ids(ids, num_images, count, rng)

        best_ids: list[int] = []

        for _ in range(self.sampling_retry_count):
            ids = [int(rng.integers(num_images))]
            while len(ids) < target_unique:
                previous = ids[-1]
                delta = timesteps - timesteps[previous]
                valid = (all_ids > previous) & (delta >= min_gap) & (delta <= max_gap)
                candidates = all_ids[valid]
                if not candidates.size:
                    break
                ids.append(int(rng.choice(candidates)))
            if len(ids) == target_unique:
                return self._pad_ids(ids, num_images, count, rng)
            if len(ids) > len(best_ids):
                best_ids = ids

        if count > num_images and best_ids:
            return self._pad_ids(best_ids, num_images, count, rng)

        ids = [int(rng.integers(num_images))]
        while len(ids) < target_unique:
            previous = ids[-1]
            forward = all_ids[all_ids > previous]
            if not forward.size:
                break
            delta = timesteps[forward] - timesteps[previous]
            in_range = forward[(delta >= min_gap) & (delta <= max_gap)]
            if in_range.size:
                ids.append(int(rng.choice(in_range)))
                continue
            distance = np.minimum(abs(delta - min_gap), abs(delta - max_gap))
            ids.append(int(rng.choice(forward[distance == distance.min()])))
        return self._pad_ids(ids, num_images, count, rng)

    def _load_processed_npy_frame(
        self,
        scene: dict[str, Any],
        frame_index: int,
    ) -> tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray, Path, np.ndarray]:
        arrays = self.scene_arrays(scene, ("depth", "intrinsics", "extrinsics", "instances"))
        source_index = scene["array_rows"][frame_index]
        image_path = self.root / scene["modalities"]["rgb"] / scene["rgb_files"][frame_index]
        image = _read_image(image_path)
        raw_depth = arrays["depth"][source_index]
        if raw_depth.ndim == 3:
            raw_depth = raw_depth[..., 0]
        depth = self._valid_depth(raw_depth.astype(np.float32) * self.depth_scale)
        # RoboTwin's farthest depth layer is treated as background by the original reader.
        depth[depth == depth.max()] = 0
        intrinsic = np.asarray(arrays["intrinsics"][source_index], dtype=np.float32)
        extrinsic = _as_w2c(arrays["extrinsics"][source_index])
        instance = np.asarray(arrays["instances"][source_index])
        if instance.ndim == 3 and instance.shape[-1] == 3:
            instance = (
                (instance[..., 0].astype(np.int32) << 16)
                | (instance[..., 1].astype(np.int32) << 8)
                | instance[..., 2].astype(np.int32)
            )
        elif instance.ndim == 3:
            instance = instance[..., 0]
        return image, depth, intrinsic, extrinsic, image_path, instance.astype(np.int32)

    def _load_sampled_views(
        self,
        scene: dict[str, Any],
        frame_ids: np.ndarray,
        resolution: tuple[int, int],
        rng: np.random.Generator,
    ) -> list[dict[str, Any]]:
        aug_crop_offset = (
            int(rng.integers(self.aug_crop)) if self.aug_crop > 1 else None
        )
        views = []
        for frame_index_value in frame_ids:
            frame_index = int(frame_index_value)
            image, depth, intrinsic, extrinsic, image_path, mask = (
                self._load_processed_npy_frame(scene, frame_index)
            )
            image, depth, mask, intrinsic = self._crop_resize_if_necessary(
                image,
                depth,
                intrinsic,
                mask,
                resolution,
                rng=rng,
                info=image_path,
                aug_crop_offset=aug_crop_offset,
                focal_rng=rng,
                subpixel_intrinsics=True,
            )
            views.append(
                {
                    "img": image,
                    "depthmap": depth.astype(np.float32, copy=False),
                    "camera_pose": extrinsic.astype(np.float32, copy=False),
                    "camera_intrinsics": intrinsic,
                    "seg_mask": mask.astype(np.int32, copy=False),
                    "scene_name": scene["scene_id"],
                    "image_name": image_path.name,
                    "sampling_id": int(self._scene_timesteps(scene)[frame_index]),
                }
            )
        return views

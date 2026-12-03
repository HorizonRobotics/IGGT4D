# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
# https://creativecommons.org/licenses/by-nc-sa/4.0/
# Adapted for IGGT4D training by Beijing Horizon Information Technology Co., Ltd. in 2026.
#
# --------------------------------------------------------
# base class for implementing datasets
# --------------------------------------------------------
from pathlib import Path

import cv2
import numpy as np
import PIL.Image
import torch
from torch.utils.data import Dataset

from training.datasets.common.index import load_index

from .memmap import MmapArrayCache
from .cropping import ImageList, bbox_from_intrinsics_in_out, camera_matrix_of_crop
from .transforms import ColorJitterWithCojitter, prepare_transform_for_sequence


def training_transform(augmentation=None):
    options = dict(
        cojitter=True,
        cojitter_ratio=0.4,
        color_jitter=dict(
            brightness=0.2, contrast=0.4, saturation=0.3, hue=0.1, p=0.75
        ),
        independent_color_jitter=dict(
            brightness=0.1, contrast=0.2, saturation=0.15, hue=0.05
        ),
        gray_scale=False,
        gau_blur=True,
        normalize_only=False,
    )
    # Partial color settings inherit the training defaults for the other components.
    for key, value in (augmentation or {}).items():
        options[key] = options[key] | value if key in ("color_jitter", "independent_color_jitter") else value
    return ColorJitterWithCojitter(**options)


class SequenceDataset(Dataset):
    def __init__(
        self,
        *,
        index=None,
        root=None,
        max_open_scenes=8,
        resolution=None,
        frame_gap=(1, 6),
        transform=None,
        augmentation=None,
        seed=985,
        aug_crop=16,
        aug_focal=False,
        max_depth=50,
    ):
        self._set_resolutions(
            [(504, h) for h in range(504, 223, -14)]
            if resolution is None
            else resolution
        )
        min_gap, max_gap = frame_gap
        if not all(type(v) is int for v in frame_gap) or not 1 <= min_gap <= max_gap:
            raise ValueError("frame_gap must contain two integers with 1 <= min <= max")
        self.frame_gap = (min_gap, max_gap)
        if transform is not None and augmentation is not None:
            raise ValueError("Specify either transform or augmentation")
        self.transform = training_transform(augmentation) if transform is None else transform
        self.seed = seed
        self.current_epoch = 0
        self.aug_crop = aug_crop
        self.aug_focal = aug_focal
        self.max_depth = max_depth
        if index is None and root is None:
            raise ValueError("Provide an index path or a release root")
        path = (
            Path(index)
            if index is not None
            else Path(root) / self.dataset_name / "train.joblib"
        )
        data = load_index(path)
        header = data["header"]
        if header["dataset"] != self.dataset_name or header["split"] != "train":
            raise ValueError(
                f"Unexpected {self.dataset_name} index at {path}: {header}"
            )
        if header.get("version") != 1 or header.get("path_base") != "index_directory":
            raise ValueError(f"Unsupported index format at {path}: {header}")
        self.root = path.absolute().parent
        self.scene_metadata = data["scenes"]
        if not self.scene_metadata:
            raise ValueError(f"Empty scene index at {path}")
        self.max_open_scenes = max_open_scenes
        self._array_cache = MmapArrayCache(max_open_scenes)

    def __getstate__(self):
        return dict(self.__dict__, _array_cache=MmapArrayCache(self.max_open_scenes))

    def scene_arrays(self, scene, keys):
        def load():
            return {
                k: np.load(
                    self.root / scene["modalities"][k],
                    mmap_mode="r",
                    allow_pickle=False,
                )
                for k in keys
            }

        return self._array_cache.get_or_load(scene["scene_id"], load)

    def __len__(self):
        return len(self.scene_metadata)

    def __getitem__(self, item):
        if isinstance(item, tuple):
            index, aspect, *rest = item
            count = rest[0] if rest else 1
        else:
            if len(self._resolutions) != 1:
                raise ValueError(
                    "Choose a resolution with (scene_index, resolution_index, frame_count)"
                )
            index, aspect, count = item, 0, 1
        rng = self._rng_for_index(index)
        resolution = self._resolutions[aspect]
        views = self._get_views(index, count, resolution, rng)
        prepare_transform_for_sequence(self.transform)
        masks = np.stack([v["seg_mask"] for v in views])
        # Preserve scene IDs across frames; zero and negative labels are excluded from instance supervision.
        result = dict(
            images=torch.stack([self.transform(v["img"]) for v in views]),
            intrinsic=np.stack([v["camera_intrinsics"] for v in views]),
            extrinsic=np.stack([v["camera_pose"][:3] for v in views]).astype(
                np.float32
            ),
            true_shape=np.array([v["img"].size[::-1] for v in views], dtype=np.int32),
            ins_mask=masks,
            valid_ins=masks > 0,
            dataset=self.dataset_name,
            ignore_mask=masks <= 0,
        )
        for key in ("scene_name", "image_name", "sampling_id"):
            result[key] = [v[key] for v in views]
        result["depth"] = np.stack([v["depthmap"] for v in views])
        return result

    def _valid_depth(self, depth):
        """Zero invalid depths after conversion to the dataset's training units."""
        return np.where(np.isfinite(depth) & (depth > 0) & (depth < self.max_depth), depth, 0)

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    def _rng_for_index(self, idx, *stream_ids):
        base_seed = self.seed if self.seed is not None else torch.initial_seed()
        seed_sequence = np.random.SeedSequence(
            [
                int(base_seed),
                int(self.current_epoch),
                int(idx),
                *(int(stream_id) for stream_id in stream_ids),
            ]
        )
        return np.random.default_rng(seed_sequence)

    def _set_resolutions(self, resolutions):
        assert resolutions is not None, "undefined resolution"

        if not isinstance(resolutions, list):
            resolutions = [resolutions]

        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int):
                width = height = resolution
            else:
                width, height = resolution
            assert isinstance(width, int), (
                f"Bad type for {width=} {type(width)=}, should be int"
            )
            assert isinstance(height, int), (
                f"Bad type for {height=} {type(height)=}, should be int"
            )
            assert width >= height
            self._resolutions.append((width, height))

    def _crop_resize_if_necessary(
        self,
        image,
        depthmap,
        intrinsics,
        mask,
        resolution,
        rng=None,
        info=None,
        aug_crop_offset=None,
        *,
        focal_rng=None,
        subpixel_intrinsics=False,
    ):
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)

        W, H = image.size
        if depthmap.shape[:2] != (H, W) or mask.shape[:2] != (H, W):
            raise ValueError(f"RGB, depth and instance grids differ at {info}")
        cx, cy = intrinsics[:2, 2].round().astype(int)
        min_margin_x = min(cx, W - cx)
        min_margin_y = min(cy, H - cy)

        assert min_margin_x > W / 10, (
            f"Bad principal point in view={info}, min_margin_x={min_margin_x}, W={W}"
        )
        assert min_margin_y > H / 10, (
            f"Bad principal point in view={info}, min_margin_y={min_margin_y}, H={H}"
        )

        left, top = cx - min_margin_x, cy - min_margin_y
        right, bottom = cx + min_margin_x, cy + min_margin_y
        crop_bbox = (left, top, right, bottom)
        image, depthmap, mask, intrinsics = self.crop_image_depthmap_mask(
            image, depthmap, mask, intrinsics, crop_bbox
        )

        W, H = image.size
        assert resolution[0] >= resolution[1]

        target_resolution = np.array(resolution)
        if self.aug_focal:
            random_focal = np.random if focal_rng is None else focal_rng
            crop_scale = self.aug_focal + (1.0 - self.aug_focal) * random_focal.beta(
                0.5, 0.5
            )
            image, depthmap, mask, intrinsics = self.center_crop_image_depthmap_mask(
                image, depthmap, mask, intrinsics, crop_scale
            )

        if self.aug_crop > 1:
            if aug_crop_offset is not None:
                target_resolution = target_resolution + aug_crop_offset
            else:
                target_resolution = target_resolution + rng.integers(0, self.aug_crop)
        image, depthmap, mask, intrinsics = self.rescale_image_depthmap_mask(
            image, depthmap, mask, intrinsics, target_resolution
        )

        intrinsics2 = camera_matrix_of_crop(
            intrinsics, image.size, resolution, offset_factor=0.5
        )
        crop_bbox = bbox_from_intrinsics_in_out(intrinsics, intrinsics2, resolution)
        image, depthmap, mask, rounded_intrinsics = self.crop_image_depthmap_mask(
            image, depthmap, mask, intrinsics, crop_bbox
        )

        return image, depthmap, mask, intrinsics2 if subpixel_intrinsics else rounded_intrinsics

    def crop_image_depthmap_mask(
        self, image, depthmap, mask, camera_intrinsics, crop_bbox
    ):
        image = ImageList(image)
        left, top, right, bottom = crop_bbox

        image = image.crop((left, top, right, bottom))
        depthmap = depthmap[top:bottom, left:right]
        mask = mask[top:bottom, left:right]

        camera_intrinsics = camera_intrinsics.copy()
        camera_intrinsics[0, 2] -= left
        camera_intrinsics[1, 2] -= top

        return image.to_pil(), depthmap, mask, camera_intrinsics

    def center_crop_image_depthmap_mask(
        self, image, depthmap, mask, camera_intrinsics, crop_scale
    ):
        assert 0 < crop_scale <= 1, "crop_scale must be between 0 and 1"

        image = ImageList(image)
        input_resolution = np.array(image.size)
        if depthmap is not None:
            assert depthmap.shape[:2] == tuple(image.size[::-1]), (
                "Depthmap size must match image size"
            )

        output_resolution = np.floor(input_resolution * crop_scale).astype(int)
        crop_scale = output_resolution / input_resolution

        margins = input_resolution - output_resolution
        offset = margins / 2

        left, top = offset.astype(int)
        right = left + output_resolution[0]
        bottom = top + output_resolution[1]
        crop_bbox = (left, top, right, bottom)

        image = image.crop(crop_bbox)
        if depthmap is not None:
            depthmap = depthmap[top:bottom, left:right]
        if mask is not None:
            mask = mask[top:bottom, left:right]

        adjusted_intrinsics = camera_intrinsics.copy()
        adjusted_intrinsics[0, 2] -= left
        adjusted_intrinsics[1, 2] -= top

        return image.to_pil(), depthmap, mask, adjusted_intrinsics

    def rescale_image_depthmap_mask(
        self, image, depthmap, mask, camera_intrinsics, output_resolution, force=True
    ):
        image = ImageList(image)
        input_resolution = np.array(image.size)
        output_resolution = np.array(output_resolution)
        if depthmap is not None:
            assert tuple(depthmap.shape[:2]) == image.size[::-1]
        if mask is not None:
            assert mask.shape[:2] == image.size[::-1]

        assert output_resolution.shape == (2,)
        scale_final = max(output_resolution / image.size) + 1e-8
        if scale_final >= 1 and not force:
            return (image.to_pil(), depthmap, mask, camera_intrinsics)
        output_resolution = np.floor(input_resolution * scale_final).astype(int)

        image = image.resize(tuple(output_resolution))
        if depthmap is not None:
            depthmap = cv2.resize(
                depthmap, tuple(output_resolution), interpolation=cv2.INTER_NEAREST
            )
        if mask is not None:
            mask = cv2.resize(
                mask, tuple(output_resolution), interpolation=cv2.INTER_NEAREST
            )

        camera_intrinsics = camera_matrix_of_crop(
            camera_intrinsics, input_resolution, output_resolution, scaling=scale_final
        )

        return image.to_pil(), depthmap, mask, camera_intrinsics

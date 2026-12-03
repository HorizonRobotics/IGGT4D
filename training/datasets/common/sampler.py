# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
# https://creativecommons.org/licenses/by-nc-sa/4.0/
# Adapted for IGGT4D training by Beijing Horizon Information Technology Co., Ltd. in 2026.
#
# --------------------------------------------------------
# Random sampling under a constraint
# --------------------------------------------------------
from collections import deque

import numpy as np
import torch


def compute_image_batch_sizes(resolutions, base_image_count):
    """Keep the per-sample pixel budget no larger than the largest resolution batch."""
    normalized_resolutions = [tuple(map(int, resolution)) for resolution in resolutions]
    if not normalized_resolutions:
        raise ValueError("resolutions must not be empty")
    if base_image_count < 1:
        raise ValueError("base_image_count must be positive")

    pixel_areas = [width * height for width, height in normalized_resolutions]
    if any(area <= 0 for area in pixel_areas):
        raise ValueError("resolution dimensions must be positive")

    max_pixel_area = max(pixel_areas)
    max_pixel_budget = max_pixel_area * int(base_image_count)
    return np.asarray(
        [max_pixel_budget // pixel_area for pixel_area in pixel_areas],
        dtype=np.int64,
    )


class AnchorFrameSampler:
    """Yield (scene indices..., resolution index, frame budget) for a logical batch.

    The training loop shards the same epoch schedule across ranks.
    """

    def __init__(self, dataset, batch_size, world_size=1, drop_last=True, *,
                 single_clip_probability=0.7, max_clips_per_batch=12):
        if not 0 <= single_clip_probability <= 1:
            raise ValueError("single_clip_probability must be in [0, 1]")
        if type(max_clips_per_batch) is not int or max_clips_per_batch < 2:
            raise ValueError("max_clips_per_batch must be an integer >= 2")
        self.single_clip_probability = single_clip_probability
        self.max_clips_per_batch = max_clips_per_batch
        self.total_size = len(dataset)
        if drop_last:
            self.total_size -= self.total_size % world_size
        self.image_budgets = compute_image_batch_sizes(dataset._resolutions, batch_size)
        self.epoch = None

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.total_size

    def __iter__(self):
        epoch = self.epoch
        if epoch is None:
            epoch = int(torch.empty((), dtype=torch.int64).random_().item())
        rng = np.random.default_rng(epoch + 88)
        shuffled = rng.permutation(self.total_size)
        resolution_indices = rng.integers(len(self.image_budgets), size=self.total_size)
        recent = np.zeros(self.total_size, dtype=bool)
        history = deque(maxlen=min(10_000, self.total_size))
        for resolution_index in resolution_indices:
            budget = int(self.image_budgets[resolution_index])
            clip_count = 1
            if rng.random() >= self.single_clip_probability and budget >= 4:
                max_clips = min(self.max_clips_per_batch, budget // 2)
                clip_count = int(rng.integers(2, max_clips + 1))
            available = np.flatnonzero(~recent)
            if len(available) >= clip_count:
                positions = rng.choice(available, size=clip_count, replace=False)
            else:
                positions = rng.integers(self.total_size, size=clip_count)
            for pos in positions:
                if len(history) == history.maxlen:
                    recent[history.popleft()] = False
                history.append(pos)
                recent[pos] = True
            yield (*shuffled[positions].tolist(), int(resolution_index), budget)

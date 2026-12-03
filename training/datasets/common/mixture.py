# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
# https://creativecommons.org/licenses/by-nc-sa/4.0/
# Adapted for IGGT4D training by Beijing Horizon Information Technology Co., Ltd. in 2026.
#
# --------------------------------------------------------
# A dataset base class that you can easily resize and combine.
# --------------------------------------------------------
import numpy as np
from torch.utils.data import Dataset

from .sampler import AnchorFrameSampler


class TrainingMixture(Dataset):
    """Apply the training recipe's per-epoch scene counts and resolution sampler."""

    def __init__(self, weighted_datasets):
        self.datasets = [dataset for _, dataset in weighted_datasets]
        self.sizes = [size for size, _ in weighted_datasets]
        self.ends = np.cumsum(self.sizes)
        self._resolutions = self.datasets[0]._resolutions
        if any(ds._resolutions != self._resolutions for ds in self.datasets):
            raise ValueError("All datasets must use the same resolution list")
        if any(len(ds) == 0 for ds in self.datasets):
            raise ValueError("Each dataset must contain at least one scene")
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.indices = []
        for size, dataset in zip(self.sizes, self.datasets):
            dataset.set_epoch(epoch)
            permutation = np.random.default_rng(epoch + 777).permutation(len(dataset))
            self.indices.append(np.resize(permutation, size))

    def __len__(self):
        return int(self.ends[-1])

    def make_sampler(self, batch_size, world_size=1, drop_last=True, **sampling):
        return AnchorFrameSampler(self, batch_size, world_size, drop_last, **sampling)

    def __getitem__(self, item):
        *indices, resolution_index, frame_budget = item
        frames_per_clip = frame_budget // len(indices)
        samples = []
        for index in indices:
            if not 0 <= index < len(self):
                raise IndexError(index)
            part = int(self.ends.searchsorted(index, side="right"))
            offset = self.ends[part - 1] if part else 0
            scene = self.indices[part][index - offset]
            samples.append(self.datasets[part][scene, resolution_index, frames_per_clip])
        return samples

# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .common.base import SequenceDataset
from .common.geometry_views import read_geometry_views


class RE10KDataset(SequenceDataset):
    dataset_name = "re10k"

    def _get_views(self, index, count, resolution, rng):
        return read_geometry_views(self, index, count, resolution, rng)

    @staticmethod
    def read_instances(folder, frame):
        labels = np.load(folder / f"{frame:05d}_mask.npy", allow_pickle=False)
        if labels.ndim == 3 and labels.shape[-1] == 1:
            labels = labels[..., 0]
        if labels.ndim != 2:
            raise ValueError(f"Invalid RE10K instance mask at {folder}, frame {frame}")
        return labels.astype(np.int32, copy=False)

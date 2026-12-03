# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import cv2
import numpy as np

from .common.base import SequenceDataset
from .common.geometry_views import read_geometry_views


class HOI4DDataset(SequenceDataset):
    dataset_name = "hoi4d"

    def _get_views(self, index, count, resolution, rng):
        return read_geometry_views(self, index, count, resolution, rng)

    @staticmethod
    def read_instances(folder, frame):
        path = folder / f"{frame:05d}.png"
        stored = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if stored is None or stored.dtype != np.uint16 or stored.ndim != 2:
            raise ValueError(f"Expected a uint16 instance map at {path}")
        labels = stored.astype(np.int32)
        labels[labels == 65535] = -1
        return labels

# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import cv2
import numpy as np


def visualize_depth(
    depth: np.ndarray,
    colormap: int = cv2.COLORMAP_TURBO,
    normalize: bool = True,
    depth_min: float | None = None,
    depth_max: float | None = None,
    inverse: bool = True,
) -> np.ndarray:
    depth_viz = np.asarray(depth).copy()
    valid_mask = depth_viz > 0

    if normalize:
        if depth_min is None:
            depth_min = depth_viz[valid_mask].min() if valid_mask.any() else 0.0
        if depth_max is None:
            depth_max = depth_viz[valid_mask].max() if valid_mask.any() else 1.0
        depth_range = depth_max - depth_min
        if depth_range > 1e-8:
            normalized = (depth_viz - depth_min) / depth_range
        else:
            normalized = np.zeros_like(depth_viz)
        normalized[~valid_mask] = 0.0
        normalized = np.clip(normalized, 0.0, 1.0)
        depth_uint8 = ((1.0 - normalized if inverse else normalized) * 255).astype(np.uint8)
        depth_uint8[~valid_mask] = 0
    else:
        scale_max = depth_max if depth_max is not None else 100.0
        normalized = np.clip(depth_viz / scale_max, 0.0, 1.0)
        depth_uint8 = ((1.0 - normalized if inverse else normalized) * 255).astype(np.uint8)
        depth_uint8[~valid_mask] = 0

    colored_depth = cv2.applyColorMap(depth_uint8, colormap)
    colored_depth[~valid_mask] = 0
    return colored_depth

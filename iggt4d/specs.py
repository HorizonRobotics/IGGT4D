# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# This file has been modified by Beijing Horizon Information Technology Co., Ltd. on 2026/08/31.
# Modification: Extended data specifications for IGGT4D outputs and instance features.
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

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import numpy as np


@dataclass
class Prediction:
    depth: np.ndarray  # N, H, W
    is_metric: int
    conf: np.ndarray | None = None  # N, H, W
    extrinsics: np.ndarray | None = None  # N, 4, 4
    intrinsics: np.ndarray | None = None  # N, 3, 3
    ins_mask: np.ndarray | None = None  # N, H, W
    processed_images: np.ndarray | None = None  # N, H, W, 3 - processed images for visualization
    aux: dict[str, Any] = None  #
    scale_factor: Optional[float] = None  # metric scale

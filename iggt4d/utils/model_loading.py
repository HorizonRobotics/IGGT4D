# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# This file has been modified by Beijing Horizon Information Technology Co., Ltd. on 2026/08/31.
# Modification: Adapted checkpoint discovery and loading for IGGT4D models.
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

from pathlib import Path

import torch
from safetensors.torch import load_file

from iggt4d.utils.logger import logger


MODEL_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "iggt4d.yaml"
DEFAULT_MODEL_CHECKPOINT_PATH = Path("checkpoints") / "model.safetensors"


def load_model_weights(model: torch.nn.Module) -> Path:
    checkpoint_path = DEFAULT_MODEL_CHECKPOINT_PATH.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {checkpoint_path}")

    model.load_state_dict(load_file(str(checkpoint_path)), strict=True)
    logger.info(f"Loaded model checkpoint: {checkpoint_path}")
    return checkpoint_path

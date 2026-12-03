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

import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from iggt4d.cfg import load_config

from iggt4d.utils.logger import logger


MODEL_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "iggt4d.yaml"
DEFAULT_MODEL_CHECKPOINT_PATH = Path("checkpoints") / "model.safetensors"


def resolve_checkpoint(path=None) -> Path:
    path = Path(path or os.environ.get("IGGT4D_CHECKPOINT_PATH") or DEFAULT_MODEL_CHECKPOINT_PATH).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {path}")
    return path


def model_config(size="giant"):
    """Use the same architecture for training, inference, and evaluation."""
    config = load_config(str(MODEL_CONFIG_PATH))
    if size == "large":
        config.net.name = "vitl"
        config.net.out_layers = [11, 15, 19, 23]
        config.net.alt_start = config.net.qknorm_start = config.net.rope_start = 8
        config.cam_enc.dim_out = 1024
        config.head.dim_in = config.cam_dec.dim_in = 2048
    elif size != "giant":
        raise ValueError(f"Unknown model size: {size}")
    return config


def checkpoint_size(path) -> str:
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        width = checkpoint.get_slice("backbone.pretrained.patch_embed.proj.weight").get_shape()[0]
    sizes = {1024: "large", 1536: "giant"}
    if width not in sizes:
        raise ValueError(f"Unsupported backbone width {width} in {path}")
    return sizes[width]


def load_model_weights(model: torch.nn.Module, path=None) -> Path:
    checkpoint_path = resolve_checkpoint(path)
    # Accept both full state dictionaries and save_model's deduplicated parameters.
    state = load_file(str(checkpoint_path))
    shared = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        shared.setdefault(id(parameter), []).append(name)
    for names in shared.values():
        source = next((name for name in names if name in state), None)
        if source is not None:
            for name in names:
                state.setdefault(name, state[source])
    model.load_state_dict(state, strict=True)
    logger.info(f"Loaded model checkpoint: {checkpoint_path}")
    return checkpoint_path

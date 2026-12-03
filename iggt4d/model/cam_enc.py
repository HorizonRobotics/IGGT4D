# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# This file has been modified by Beijing Horizon Information Technology Co., Ltd. on 2026/08/31.
# Modification: Added causal streaming camera encoding and per-layer KV caching.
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

from typing import Optional

import torch
import torch.nn as nn

from iggt4d.model.attention import Mlp
from iggt4d.model.block import Block
from iggt4d.model.transform import extri_intri_to_pose_encoding
from iggt4d.utils.geometry import affine_inverse


class CameraEnc(nn.Module):
    """
    CameraEnc encodes raw camera extrinsics/intrinsics into pose tokens.

    The trunk consists of ``trunk_depth`` transformer blocks that refine pose
    tokens with self-attention.  During streaming inference the trunk supports
    per-layer KV caching so that each new frame's pose token can attend to all
    previously encoded pose tokens (matching training-time causal attention).
    """

    def __init__(
        self,
        dim_out: int = 1024,
        dim_in: int = 9,
        trunk_depth: int = 4,
        target_dim: int = 9,
        num_heads: int = 16,
        mlp_ratio: int = 4,
        init_values: float = 0.01,
        **kwargs,
    ):
        super().__init__()
        self.target_dim = target_dim
        self.trunk_depth = trunk_depth
        self.trunk = nn.Sequential(
            *[
                Block(
                    dim=dim_out,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    init_values=init_values,
                )
                for _ in range(trunk_depth)
            ]
        )
        self.token_norm = nn.LayerNorm(dim_out)
        self.trunk_norm = nn.LayerNorm(dim_out)
        self.pose_branch = Mlp(
            in_features=dim_in,
            hidden_features=dim_out // 2,
            out_features=dim_out,
            drop=0,
        )

    def forward(
        self,
        ext,
        ixt,
        image_size,
        kv_cache_list: Optional[list] = None,
        use_cache: bool = False,
        causal_mask: bool = False,
    ):
        """Encode camera parameters into pose tokens.

        Returns:
            If ``use_cache`` is False: ``pose_tokens``  (backward compatible).
            If ``use_cache`` is True:  ``(pose_tokens, new_kv_cache_list)``.
        """
        c2ws = affine_inverse(ext)
        pose_encoding = extri_intri_to_pose_encoding(
            c2ws,
            ixt,
            image_size,
        )
        pose_tokens = self.pose_branch(pose_encoding)
        pose_tokens = self.token_norm(pose_tokens)

        if use_cache:
            new_kv_cache_list: list = []
            for i, block in enumerate(self.trunk):
                past_kv = kv_cache_list[i] if kv_cache_list is not None else None
                pose_tokens, new_kv = block(
                    pose_tokens, past_kv=past_kv, use_cache=True,
                )
                new_kv_cache_list.append(new_kv)
            pose_tokens = self.trunk_norm(pose_tokens)
            return pose_tokens, new_kv_cache_list

        mask = None
        if causal_mask:
            frames = torch.arange(pose_tokens.shape[1], device=pose_tokens.device)
            mask = frames[:, None] >= frames[None, :]
        for block in self.trunk:
            pose_tokens = block(pose_tokens, attn_mask=mask)

        pose_tokens = self.trunk_norm(pose_tokens)
        return pose_tokens

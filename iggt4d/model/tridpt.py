# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# This file has been modified by Beijing Horizon Information Technology Co., Ltd. on 2026/08/31.
# Modification: Added the joint depth, ray, and instance prediction decoder for IGGT4D.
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

from functools import partial
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from addict import Dict
from torch.utils.checkpoint import checkpoint

from iggt4d.model.dpt import _make_fusion_block, _make_scratch
from iggt4d.model.geo_attention import UnifiedStageAttentionBlock
from iggt4d.model.head_utils import (
    Permute,
    create_uv_grid,
    custom_interpolate,
    position_grid_to_embed,
)


class TriDPT(nn.Module):
    """Joint depth, ray, and instance DPT decoder.

    Depth, ray, and instance decoding are interleaved from level 4 to level 1.
    At each level, the depth and ray features are fused into a geometry prior
    and injected into the matching instance attention block. No multi-scale
    feature list is exported.

    The caller runs the depth/ray path with autocast disabled. On CUDA, this
    module explicitly enables BF16 autocast for the instance pyramid,
    refinement blocks, geometry attention, and instance output head. Geometry
    priors are formed and cast to the current instance dtype only at the
    attention boundary. Instance autocast is disabled on non-CUDA devices.
    """

    def __init__(
        self,
        dim_in: int,
        *,
        patch_size: int = 14,
        output_dim: int = 2,
        instance_output_dim: int = 8,
        activation: str = "exp",
        conf_activation: str = "expp1",
        features: int = 256,
        out_channels: Sequence[int] = (256, 512, 1024, 1024),
        pos_embed: bool = True,
        down_ratio: int = 1,
        aux_pyramid_levels: int = 4,
        aux_out1_conv_num: int = 5,
        head_names: tuple[str, str] = ("depth", "ray"),
        instance_layer_indices: tuple[int, int, int, int] = (0, 1, 2, 3),
        use_geo_prior: bool = True,
        use_gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if len(out_channels) != 4:
            raise ValueError(f"TriDPT requires four pyramid channels, got {out_channels}")
        if aux_pyramid_levels < 1:
            raise ValueError("aux_pyramid_levels must be positive")

        self.patch_size = patch_size
        self.down_ratio = down_ratio
        self.pos_embed = pos_embed
        self.activation = activation
        self.conf_activation = conf_activation
        self.head_depth, self.head_ray = head_names
        self.instance_layer_indices = instance_layer_indices
        self.training_instance_dtype = torch.bfloat16
        self.use_geo_prior = use_geo_prior
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.depth_ray = nn.Module()
        self.instance = nn.Module()

        self._build_depth_ray(
            dim_in=dim_in,
            output_dim=output_dim,
            features=features,
            out_channels=out_channels,
            aux_pyramid_levels=aux_pyramid_levels,
            aux_out1_conv_num=aux_out1_conv_num,
        )
        self._build_instance(
            dim_in=dim_in,
            output_dim=instance_output_dim,
            features=features,
            out_channels=out_channels,
            use_geo_prior=use_geo_prior,
        )

    def _build_depth_ray(
        self,
        *,
        dim_in: int,
        output_dim: int,
        features: int,
        out_channels: Sequence[int],
        aux_pyramid_levels: int,
        aux_out1_conv_num: int,
    ) -> None:
        branch = self.depth_ray
        branch.norm = nn.LayerNorm(dim_in)
        branch.projects = nn.ModuleList(
            [nn.Conv2d(dim_in, channels, 1) for channels in out_channels]
        )
        branch.resize_layers = self._make_resize_layers(out_channels)
        branch.scratch = _make_scratch(list(out_channels), features, expand=False)
        branch.scratch.refinenet1 = _make_fusion_block(features)
        branch.scratch.refinenet2 = _make_fusion_block(features)
        branch.scratch.refinenet3 = _make_fusion_block(features)
        branch.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)

        head_features = 32
        branch.scratch.output_conv1 = nn.Conv2d(features, features // 2, 3, 1, 1)
        branch.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, head_features, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_features, output_dim, 1),
        )

        branch.scratch.refinenet1_aux = _make_fusion_block(features)
        branch.scratch.refinenet2_aux = _make_fusion_block(features)
        branch.scratch.refinenet3_aux = _make_fusion_block(features)
        branch.scratch.refinenet4_aux = _make_fusion_block(
            features, has_residual=False
        )
        branch.scratch.output_conv1_aux = nn.ModuleList(
            [
                self._make_ray_prehead(features, aux_out1_conv_num)
                for _ in range(aux_pyramid_levels)
            ]
        )
        to_channels_last = Permute((0, 2, 3, 1))
        ray_norm = nn.LayerNorm(head_features)
        to_channels_first = Permute((0, 3, 1, 2))
        branch.scratch.output_conv2_aux = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(features // 2, head_features, 3, 1, 1),
                    to_channels_last,
                    ray_norm,
                    to_channels_first,
                    nn.ReLU(inplace=True),
                    nn.Conv2d(head_features, 7, 1),
                )
                for _ in range(aux_pyramid_levels)
            ]
        )

    def _build_instance(
        self,
        *,
        dim_in: int,
        output_dim: int,
        features: int,
        out_channels: Sequence[int],
        use_geo_prior: bool,
    ) -> None:
        branch = self.instance
        branch.norm = nn.LayerNorm(dim_in)
        branch.projects = nn.ModuleList(
            [nn.Conv2d(dim_in, channels, 1) for channels in out_channels]
        )
        branch.resize_layers = self._make_resize_layers(out_channels)
        branch.scratch = _make_scratch(list(out_channels), features, expand=False)
        branch.scratch.refinenet1 = _make_fusion_block(features)
        branch.scratch.refinenet2 = _make_fusion_block(features)
        branch.scratch.refinenet3 = _make_fusion_block(features)
        branch.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)

        if use_geo_prior:
            branch.scratch.geo_attns = nn.ModuleList(
                [
                    UnifiedStageAttentionBlock(
                        dim=features,
                        num_heads=8 if stage_idx < 2 else 4,
                        window_size=8,
                        overlap_ratio=0.5,
                        stage_idx=stage_idx,
                    )
                    for stage_idx in range(4)
                ]
            )
            branch.scratch.geo_attns.append(
                UnifiedStageAttentionBlock(
                    dim=features // 2,
                    num_heads=4,
                    window_size=8,
                    overlap_ratio=0.5,
                    stage_idx=4,
                )
            )
        else:
            branch.scratch.geo_attns = None

        branch.scratch.output_conv1 = nn.Conv2d(features, features // 2, 3, 1, 1)
        branch.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(32, output_dim, 1),
        )

    @staticmethod
    def _make_resize_layers(out_channels: Sequence[int]) -> nn.ModuleList:
        return nn.ModuleList(
            [
                nn.ConvTranspose2d(out_channels[0], out_channels[0], 4, 4),
                nn.ConvTranspose2d(out_channels[1], out_channels[1], 2, 2),
                nn.Identity(),
                nn.Conv2d(out_channels[3], out_channels[3], 3, 2, 1),
            ]
        )

    @staticmethod
    def _make_ray_prehead(features: int, num_convs: int) -> nn.Sequential:
        if num_convs == 1:
            channels = [(features, features // 2)]
        elif num_convs == 3:
            channels = [
                (features, features // 2),
                (features // 2, features),
                (features, features // 2),
            ]
        elif num_convs == 5:
            channels = [
                (features, features // 2),
                (features // 2, features),
                (features, features // 2),
                (features // 2, features),
                (features, features // 2),
            ]
        else:
            raise ValueError(f"Unsupported aux_out1_conv_num: {num_convs}")
        return nn.Sequential(
            *[nn.Conv2d(in_channels, out_channels, 3, 1, 1) for in_channels, out_channels in channels]
        )

    def forward(
        self,
        feats: list[torch.Tensor],
        H: int,
        W: int,
        patch_start_idx: int = 0,
        chunk_size: int | None = 2,
        run_instance: bool = True,
    ) -> Dict:
        """Decode backbone features into depth, ray, and instance predictions.

        Args:
            feats: Four backbone feature entries. Their first element has shape
                ``(B, N, T, C)``.
            H: Input image height.
            W: Input image width.
            patch_start_idx: Number of leading non-patch tokens to discard.
            chunk_size: Maximum flattened ``B * N`` items decoded together.
            run_instance: Run the instance branch when true.

        Returns:
            A dictionary containing ``depth``, ``depth_conf``, ``ray``, and
            ``ray_conf``. When enabled, ``ins_feature`` has shape
            ``(B, N, C_ins, H_out, W_out)``.
        """
        batch_size, num_frames, num_tokens, channels = feats[0][0].shape
        flat_feats = [
            feat[0].reshape(batch_size * num_frames, num_tokens, channels)
            for feat in feats
        ]
        # Recompute decoder activations during backward instead of retaining the
        # full depth/ray/instance pyramids for every frame in the sequence.
        decode = self._forward_chunk
        if self.training and self.use_gradient_checkpointing:
            decode = partial(checkpoint, decode, use_reentrant=False)

        if chunk_size is None or chunk_size >= batch_size * num_frames:
            output = decode(
                flat_feats, H, W, patch_start_idx, run_instance
            )
        else:
            chunks = []
            for start in range(0, batch_size * num_frames, chunk_size):
                end = min(start + chunk_size, batch_size * num_frames)
                chunks.append(
                    decode(
                        [feat[start:end] for feat in flat_feats],
                        H,
                        W,
                        patch_start_idx,
                        run_instance,
                    )
                )
            output = {
                key: torch.cat([chunk[key] for chunk in chunks], dim=0)
                for key in chunks[0]
            }

        return Dict(
            {
                key: value.reshape(batch_size, num_frames, *value.shape[1:])
                for key, value in output.items()
            }
        )

    def _forward_chunk(
        self,
        feats: list[torch.Tensor],
        H: int,
        W: int,
        patch_start_idx: int,
        run_instance: bool,
    ) -> dict[str, torch.Tensor]:
        """Decode one flattened chunk with interleaved depth/ray/instance levels."""
        depth_levels = self._prepare_pyramid(
            self.depth_ray, (0, 1, 2, 3), feats, H, W, patch_start_idx
        )
        depth_levels = self._adapt_pyramid(self.depth_ray, depth_levels)

        instance_levels = None
        if run_instance:
            with self._instance_autocast(feats[0].device):
                instance_levels = self._prepare_pyramid(
                    self.instance,
                    self.instance_layer_indices,
                    feats,
                    H,
                    W,
                    patch_start_idx,
                )
                instance_levels = self._adapt_pyramid(
                    self.instance, instance_levels
                )

        depth_out = None
        ray_out = None
        instance_out = None
        level_names = ("4", "3", "2", "1")
        depth_top_down = list(reversed(depth_levels))
        instance_top_down = (
            list(reversed(instance_levels)) if instance_levels is not None else None
        )

        for stage_idx, level_name in enumerate(level_names):
            depth_lateral = depth_top_down[stage_idx]
            next_depth_size = (
                depth_top_down[stage_idx + 1].shape[2:]
                if stage_idx < 3
                else None
            )
            depth_block = getattr(
                self.depth_ray.scratch, f"refinenet{level_name}"
            )
            ray_block = getattr(
                self.depth_ray.scratch, f"refinenet{level_name}_aux"
            )
            if stage_idx == 0:
                depth_out = depth_block(
                    depth_lateral, size=next_depth_size
                )
                ray_out = ray_block(depth_lateral, size=next_depth_size)
            elif stage_idx < 3:
                depth_out = depth_block(
                    depth_out, depth_lateral, size=next_depth_size
                )
                ray_out = ray_block(
                    ray_out, depth_lateral, size=next_depth_size
                )
            else:
                depth_out = depth_block(depth_out, depth_lateral)
                ray_out = ray_block(ray_out, depth_lateral)

            if instance_top_down is not None:
                with self._instance_autocast(instance_top_down[stage_idx].device):
                    instance_lateral = instance_top_down[stage_idx]
                    next_instance_size = (
                        instance_top_down[stage_idx + 1].shape[2:]
                        if stage_idx < 3
                        else None
                    )
                    instance_block = getattr(
                        self.instance.scratch, f"refinenet{level_name}"
                    )
                    if stage_idx == 0:
                        instance_out = instance_block(
                            instance_lateral, size=next_instance_size
                        )
                    elif stage_idx < 3:
                        instance_out = instance_block(
                            instance_out,
                            instance_lateral,
                            size=next_instance_size,
                        )
                    else:
                        instance_out = instance_block(
                            instance_out, instance_lateral
                        )
                    instance_out = self._geometry_attention(
                        stage_idx,
                        instance_out,
                        depth_out,
                        ray_out,
                    )

        output = self._depth_ray_output(depth_out, ray_out, H, W)
        if instance_out is not None:
            with self._instance_autocast(instance_out.device):
                output["ins_feature"] = self._instance_output(
                    instance_out, H, W
                )
        return output

    def _instance_autocast(self, device: torch.device):
        dtype = self.training_instance_dtype if self.training else torch.bfloat16
        return torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=device.type == "cuda" and dtype != torch.float32,
        )

    def _prepare_pyramid(
        self,
        branch: nn.Module,
        layer_indices: Sequence[int],
        feats: list[torch.Tensor],
        H: int,
        W: int,
        patch_start_idx: int,
    ) -> list[torch.Tensor]:
        batch_size, _, channels = feats[0].shape
        patch_h, patch_w = H // self.patch_size, W // self.patch_size
        levels = []
        for stage_idx, layer_idx in enumerate(layer_indices):
            x = branch.norm(feats[layer_idx][:, patch_start_idx:])
            x = x.permute(0, 2, 1)
            # The training DualDPT passed channels-last inputs to its projections.
            # SegDPT explicitly made its own input contiguous.
            if not self.training or branch is self.instance:
                x = x.contiguous()
            x = x.reshape(batch_size, channels, patch_h, patch_w)
            x = branch.projects[stage_idx](x)
            if self.pos_embed:
                x = self._add_pos_embed(x, W, H)
            levels.append(branch.resize_layers[stage_idx](x))
        return levels

    @staticmethod
    def _adapt_pyramid(
        branch: nn.Module, levels: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        return [
            getattr(branch.scratch, f"layer{level_idx}_rn")(level)
            for level_idx, level in enumerate(levels, start=1)
        ]

    def _geometry_attention(
        self,
        stage_idx: int,
        instance_feature: torch.Tensor,
        depth_feature: torch.Tensor | None,
        ray_feature: torch.Tensor | None,
    ) -> torch.Tensor:
        """Fuse depth and ray as geometry, then inject it into instance features."""
        if not self.use_geo_prior:
            return instance_feature
        if depth_feature is not None:
            depth_feature = depth_feature.to(instance_feature.dtype)
        if ray_feature is not None:
            ray_feature = ray_feature.to(instance_feature.dtype)
        block = self.instance.scratch.geo_attns[stage_idx]
        if self.training and self.use_gradient_checkpointing:
            return checkpoint(
                block,
                instance_feature,
                depth_feature,
                ray_feature,
                use_reentrant=False,
            )
        return block(instance_feature, depth_feature, ray_feature)

    def _depth_ray_output(
        self,
        depth_feature: torch.Tensor,
        ray_feature: torch.Tensor,
        H: int,
        W: int,
    ) -> dict[str, torch.Tensor]:
        """Project the final FP32 depth and ray features to output maps."""
        output_size = self._output_size(H, W)
        depth_feature = self.depth_ray.scratch.output_conv1(depth_feature)
        depth_feature = custom_interpolate(
            depth_feature,
            output_size,
            mode="bilinear",
            align_corners=True,
        )
        if self.pos_embed:
            depth_feature = self._add_pos_embed(depth_feature, W, H)
        depth_map = self.depth_ray.scratch.output_conv2(depth_feature).permute(
            0, 2, 3, 1
        )

        ray_feature = self.depth_ray.scratch.output_conv1_aux[-1](ray_feature)
        if self.pos_embed:
            ray_feature = self._add_pos_embed(ray_feature, W, H)
        ray_map = self.depth_ray.scratch.output_conv2_aux[-1](ray_feature).permute(
            0, 2, 3, 1
        )

        return {
            self.head_depth: self._activate(
                depth_map[..., :-1], self.activation
            ).squeeze(-1),
            f"{self.head_depth}_conf": self._activate(
                depth_map[..., -1], self.conf_activation
            ),
            self.head_ray: ray_map[..., :-1],
            f"{self.head_ray}_conf": self._activate(
                ray_map[..., -1], self.conf_activation
            ),
        }

    def _instance_output(
        self, instance_feature: torch.Tensor, H: int, W: int
    ) -> torch.Tensor:
        """Project and L2-normalize the final per-pixel instance embedding."""
        instance_feature = self.instance.scratch.output_conv1(instance_feature)
        instance_feature = self._geometry_attention(
            4,
            instance_feature,
            None,
            None,
        )
        instance_feature = custom_interpolate(
            instance_feature,
            self._output_size(H, W),
            mode="bilinear",
            align_corners=True,
        )
        if self.pos_embed:
            instance_feature = self._add_pos_embed(instance_feature, W, H)
        instance_feature = self.instance.scratch.output_conv2(instance_feature)
        return F.normalize(instance_feature, p=2, dim=1)

    def _output_size(self, H: int, W: int) -> tuple[int, int]:
        return (
            int((H // self.patch_size) * self.patch_size / self.down_ratio),
            int((W // self.patch_size) * self.patch_size / self.down_ratio),
        )

    @staticmethod
    def _add_pos_embed(
        x: torch.Tensor, W: int, H: int, ratio: float = 0.1
    ) -> torch.Tensor:
        width, height = x.shape[-1], x.shape[-2]
        pos = create_uv_grid(
            width,
            height,
            aspect_ratio=W / H,
            dtype=x.dtype,
            device=x.device,
        )
        pos = position_grid_to_embed(pos, x.shape[1]) * ratio
        return x + pos.permute(2, 0, 1)[None]

    @staticmethod
    def _activate(x: torch.Tensor, activation: str) -> torch.Tensor:
        activation = activation.lower()
        if activation == "exp":
            return torch.exp(x)
        if activation == "expm1":
            return torch.expm1(x)
        if activation == "expp1":
            return torch.exp(x) + 1
        if activation == "relu":
            return torch.relu(x)
        if activation == "sigmoid":
            return torch.sigmoid(x)
        if activation == "softplus":
            return F.softplus(x)
        if activation == "tanh":
            return torch.tanh(x)
        return x

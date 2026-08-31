# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# This file has been modified by Beijing Horizon Information Technology Co., Ltd. on 2026/08/31.
# Modification: Added multi-stage geometry-aware attention for the IGGT4D decoder.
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _layer_norm_head_dim(head_dim: int) -> nn.LayerNorm:
    """Build per-head QK normalization with a legacy PyTorch fallback."""
    try:
        return nn.LayerNorm(head_dim, elementwise_affine=True, bias=False)
    except TypeError:
        return nn.LayerNorm(head_dim)


class Mlp(nn.Module):
    """MLP that preserves the ``(B, H, W, C)`` layout."""
    def __init__(self, dim, hidden_features=None, act_layer=nn.GELU):
        super().__init__()
        hidden_features = hidden_features or dim
        self.fc1 = nn.Linear(dim, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class GlobalCrossAttention(nn.Module):
    """Global cross-attention for stages 0 and 1 in BHWC layout.

    The caller applies pre-normalization to the query. QK normalization is
    applied per head after the linear projections.
    """
    def __init__(self, dim, num_heads):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_norm = _layer_norm_head_dim(self.head_dim)
        self.k_norm = _layer_norm_head_dim(self.head_dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

    def forward(self, q_in, k_in, v_in):
        B, H, W, C = q_in.shape
        N = H * W
        q = self.q(q_in).view(B, N, self.num_heads, self.head_dim)
        k = self.k(k_in).view(B, N, self.num_heads, self.head_dim)
        v = self.v(v_in).view(B, N, self.num_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, H, W, C)
        return out


class OverlappingCrossAttention(nn.Module):
    """Overlapping-window cross-attention in BHWC layout.

    The caller applies pre-normalization. Projected queries and keys are
    normalized per head before window reshaping and unfolding.
    """
    def __init__(self, dim, window_size, overlap_ratio, num_heads):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.ws = window_size
        self.ov_ws = int(window_size * overlap_ratio) + window_size

        self.q_norm = _layer_norm_head_dim(self.head_dim)
        self.k_norm = _layer_norm_head_dim(self.head_dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

        pad = (self.ov_ws - self.ws) // 2
        self.unfold = nn.Unfold(kernel_size=self.ov_ws, stride=self.ws, padding=pad)

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((self.ws + self.ov_ws - 1) ** 2, num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        self.register_buffer('relative_position_index', self._calculate_rpi_oca())

    def _calculate_rpi_oca(self):
        ws_ori = self.ws
        ws_ext = self.ov_ws

        coords_h = torch.arange(ws_ori)
        coords_w = torch.arange(ws_ori)
        coords_ori = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_ori_flatten = torch.flatten(coords_ori, 1)

        coords_h = torch.arange(ws_ext)
        coords_w = torch.arange(ws_ext)
        coords_ext = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_ext_flatten = torch.flatten(coords_ext, 1)

        relative_coords = coords_ext_flatten[:, None, :] - coords_ori_flatten[:, :, None]
        relative_coords = relative_coords.permute(1, 2, 0)

        relative_coords[:, :, 0] += ws_ori - ws_ext + 1
        relative_coords[:, :, 1] += ws_ori - ws_ext + 1
        relative_coords[:, :, 0] *= ws_ori + ws_ext - 1

        return relative_coords.sum(-1)

    def forward(self, q_in, k_in, v_in):
        B, H, W, C = q_in.shape
        ws = self.ws
        ov_ws2 = self.ov_ws ** 2

        # Pad spatial dimensions to complete query windows.
        pad_r = (ws - W % ws) % ws
        pad_b = (ws - H % ws) % ws
        if pad_r > 0 or pad_b > 0:
            q_in = F.pad(q_in, (0, 0, 0, pad_r, 0, pad_b))
            k_in = F.pad(k_in, (0, 0, 0, pad_r, 0, pad_b))
            v_in = F.pad(v_in, (0, 0, 0, pad_r, 0, pad_b))
        Hp, Wp = q_in.shape[1], q_in.shape[2]
        num_win_h, num_win_w = Hp // ws, Wp // ws

        # Project Q/K/V and normalize Q/K over each head dimension.
        q = self.q(q_in)
        k = self.k(k_in)
        v = self.v(v_in)
        q = q.view(B, Hp, Wp, self.num_heads, self.head_dim)
        q = self.q_norm(q).view(B, Hp, Wp, C)
        k = k.view(B, Hp, Wp, self.num_heads, self.head_dim)
        k = self.k_norm(k).view(B, Hp, Wp, C)

        # Partition queries into non-overlapping windows.
        q = q.view(B, num_win_h, ws, num_win_w, ws, self.num_heads, self.head_dim)
        q = q.permute(0, 1, 3, 5, 2, 4, 6).reshape(
            -1, self.num_heads, ws * ws, self.head_dim
        ).contiguous()

        # Extract overlapping key windows.
        k = k.permute(0, 3, 1, 2)  # BHWC -> BCHW
        k = self.unfold(k).view(B, self.num_heads, self.head_dim, ov_ws2, -1)
        k = k.permute(0, 4, 1, 3, 2).reshape(
            -1, self.num_heads, ov_ws2, self.head_dim
        ).contiguous()

        # Extract matching value windows without QK normalization.
        v = v.permute(0, 3, 1, 2)
        v = self.unfold(v).view(B, self.num_heads, self.head_dim, ov_ws2, -1)
        v = v.permute(0, 4, 1, 3, 2).reshape(
            -1, self.num_heads, ov_ws2, self.head_dim
        ).contiguous()

        # Combine relative position bias with the padding mask.
        rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            ws * ws, ov_ws2, self.num_heads
        )
        attn_mask = rpb.permute(2, 0, 1).unsqueeze(0).to(
            dtype=q.dtype, device=q.device
        ).contiguous()

        # Unfold introduces border padding even when H and W divide evenly.
        valid_mask = torch.ones((B, 1, H, W), dtype=q.dtype, device=q.device)
        valid_mask = F.pad(valid_mask, (0, pad_r, 0, pad_b), value=0.0)

        # Extract validity windows with the same operation used for K/V.
        mask_unfold = self.unfold(valid_mask)

        # [B, ov_ws2, num_win] -> [B * num_win, 1, 1, ov_ws2]
        mask_unfold = mask_unfold.view(B, 1, ov_ws2, -1).permute(0, 3, 1, 2)
        mask_unfold = mask_unfold.reshape(-1, 1, 1, ov_ws2)

        pad_mask = torch.zeros_like(mask_unfold)
        pad_mask.masked_fill_(mask_unfold < 0.5, float("-inf"))
        attn_mask = attn_mask + pad_mask

        # Scaled dot-product attention.
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        # Restore the padded BHWC feature map and remove dynamic padding.
        out = out.view(
            B, num_win_h, num_win_w, self.num_heads, ws, ws, self.head_dim
        )
        out = out.permute(0, 1, 4, 2, 5, 3, 6).reshape(B, Hp, Wp, C)

        if pad_r > 0 or pad_b > 0:
            out = out[:, :H, :W, :].contiguous()

        return out

class UnifiedStageAttentionBlock(nn.Module):
    """Route each decoder stage to its geometry-attention mechanism.

    Stages 0 and 1 use global cross-attention, stages 2 and 3 use
    overlapping-window cross-attention, and stage 4 uses overlapping-window
    self-attention after instance-channel reduction.
    """
    def __init__(
        self,
        dim=256,
        num_heads=8,
        window_size=12,
        overlap_ratio=0.5,
        stage_idx=0,
    ):
        super().__init__()

        self.ca_block = None
        self.sa_block = None

        if stage_idx in [0, 1]:
            self.ca_block = GlobalCrossAttention(dim, num_heads)

        elif stage_idx in [2, 3]:
            self.ca_block = OverlappingCrossAttention(dim, window_size, overlap_ratio, num_heads)

        elif stage_idx == 4:
            self.sa_block = OverlappingCrossAttention(dim, window_size, overlap_ratio, num_heads)

        # Adapt depth and ray features independently before using them as K/V.
        if self.ca_block is not None:
            self.depth_proj = nn.Sequential(
                nn.Linear(dim, dim, bias=False),
                nn.LayerNorm(dim),
                nn.GELU(),
            )
            self.ray_proj = nn.Sequential(
                nn.Linear(dim, dim, bias=False),
                nn.LayerNorm(dim),
                nn.GELU(),
            )
            self.beta = nn.Parameter(torch.tensor(0.5))

        # All stages share the output projection and MLP path.
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = Mlp(dim, dim * 4)

    def forward(self, x_seg, feat_depth=None, feat_ray=None):
        # Follow the active instance-feature precision, including BF16 autocast.
        target_dtype = x_seg.dtype
        x = x_seg.permute(0, 2, 3, 1).contiguous()
        shortcut = x

        # Project depth and ray separately, then fuse them as cross-attention K/V.
        geo = None
        if self.ca_block is not None and feat_depth is not None:
            geo = feat_depth.permute(0, 2, 3, 1).to(target_dtype)
            geo = self.depth_proj(geo)
            if feat_ray is not None:
                ray = feat_ray.permute(0, 2, 3, 1).to(target_dtype)
                ray = self.ray_proj(ray)
                geo = geo + self.beta.to(dtype=geo.dtype) * ray

        # Apply the single shared query pre-normalization.
        x_norm = self.norm1(x)

        # Cross-attention uses instance queries and geometry keys/values.
        if self.ca_block is not None and geo is not None:
            x_attn = self.ca_block(q_in=x_norm, k_in=geo, v_in=geo)
            x = self.proj(x_attn) + shortcut
            shortcut = x
            x = self.mlp(self.norm2(x)) + shortcut

        # Stage 4 self-attention uses the normalized instance feature for Q/K/V.
        if self.sa_block is not None:
            x_attn = self.sa_block(q_in=x_norm, k_in=x_norm, v_in=x_norm)
            x = self.proj(x_attn) + shortcut
            shortcut = x
            x = self.mlp(self.norm2(x)) + shortcut

        return x.permute(0, 3, 1, 2).contiguous()

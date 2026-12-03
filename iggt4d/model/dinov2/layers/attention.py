# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This file has been modified by Beijing Horizon Information Technology Co., Ltd. on 2026/08/31.
# Modification: Added IGGT4D-specific attention modes and causal streaming support.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from typing import Union, Tuple, Optional


class _AttentionKVCache:
    def __init__(self, key: Tensor, value: Tensor, max_frames: int) -> None:
        capacity = key.shape[2] * max_frames
        self.key = key.new_empty(*key.shape[:2], capacity, key.shape[-1])
        self.value = value.new_empty(*value.shape[:2], capacity, value.shape[-1])
        self.length = 0

    def append(self, key: Tensor, value: Tensor) -> Tuple[Tensor, Tensor]:
        end = self.length + key.shape[2]
        if end > self.key.shape[2]:
            self.key = torch.cat([self.key[:, :, :self.length], key], dim=2)
            self.value = torch.cat([self.value[:, :, :self.length], value], dim=2)
        else:
            self.key[:, :, self.length:end].copy_(key)
            self.value[:, :, self.length:end].copy_(value)
        self.length = end
        return self.key[:, :, :end], self.value[:, :, :end]


class Attention(nn.Module):
    """
    Attention module supporting both standard forward and streaming KV cache.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,
        rope=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope
        self._raw_kv_max_frames = None

    def forward(
        self, 
        x: Tensor, 
        pos=None, 
        attn_mask=None,
        seq_lens=None,
        past_key_values=None,
        use_cache=False,
        **kwargs
    ) -> Union[Tensor, Tuple[Tensor, Tuple, Optional[float]]]:
        """
        Forward pass supporting both standard and KV Cache inference
        
        Args:
            x: Input tokens [B, N, C]
            pos: RoPE position encoding
            attn_mask: Attention mask
            seq_lens: Sequence lengths (unused, kept for compatibility)
            past_key_values: Historical KV cache (past_k, past_v)
            use_cache: Whether to use cache
            
        Returns:
            If use_cache=False: x (output tokens)
            If use_cache=True: (x, new_kv, None)
        """
        B, N, C = x.shape
        
        # Check input for NaN/Inf
        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.where(torch.isnan(x) | torch.isinf(x), torch.zeros_like(x), x)
            
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, raw_k, v = qkv.unbind(0)

        # The preallocated streaming path uses the same spatial grid every frame.
        # Cache SDPA-ready keys there. Tuple caches keep their raw-key contract.
        cache = past_key_values if isinstance(past_key_values, _AttentionKVCache) else None
        preallocated = use_cache and (
            cache is not None or (past_key_values is None and self._raw_kv_max_frames is not None)
        )
        new_kv = None
        if use_cache and not preallocated:
            if past_key_values is not None:
                past_k, past_v = past_key_values[:2]
                raw_k = torch.cat([past_k, raw_k], dim=2)
                v = torch.cat([past_v, v], dim=2)
            new_kv = (raw_k, v)

        q, k = self.q_norm(q), self.k_norm(raw_k)

        if self.rope is not None and pos is not None:
            if not (torch.isnan(pos).any() or torch.isinf(pos).any()):
                q = self.rope(q, pos)
                key_pos = pos
                if use_cache and not preallocated:
                    history_frames = k.shape[2] // pos.shape[1]
                    key_pos = pos.repeat(1, history_frames, 1)
                k = self.rope(k, key_pos)

        if preallocated:
            if self.fused_attn and torch.is_autocast_enabled(x.device.type):
                # Match the cast SDPA would perform on the normalized, rotated key.
                k = k.to(torch.get_autocast_dtype(x.device.type))
            if cache is None:
                cache = _AttentionKVCache(k, v, self._raw_kv_max_frames)
            k, v = cache.append(k, v)
            new_kv = cache

        expanded_mask = None

        if attn_mask is not None:
            q_len, kv_len = q.shape[2], k.shape[2]
            if kv_len > q_len:
                pad_len = kv_len - q_len
                attn_mask = F.pad(attn_mask, (pad_len, 0), value=0.0 if not attn_mask.dtype == torch.bool else True)

            if attn_mask.dim() == 2:
                expanded_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.dim() == 3:
                expanded_mask = attn_mask.unsqueeze(1)
            elif attn_mask.dim() == 4:
                expanded_mask = attn_mask

        if self.fused_attn:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                x = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=self.attn_drop.p if self.training else 0.0,
                    attn_mask=expanded_mask
                )
        else:
            # Non-fused mathematical fallback.
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            if expanded_mask is not None:
                if expanded_mask.dtype == torch.bool:
                    attn = attn.masked_fill(~expanded_mask, float('-inf'))
                else:
                    attn = attn + expanded_mask
                
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        if use_cache:
            return x, new_kv, None
        return x

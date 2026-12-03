# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# This file has been modified by Beijing Horizon Information Technology Co., Ltd. on 2026/08/31.
# Modification: Implemented the IGGT4D network composition and causal streaming execution path.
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

import torch
import torch.nn as nn
from addict import Dict
from omegaconf import OmegaConf
from tqdm.auto import tqdm

from iggt4d.cfg import create_object
from iggt4d.model.transform import pose_encoding_to_extri_intri
from iggt4d.streaming_cluster import (
    CLUSTERING_CONFIG,
    StreamingInstanceClusterer,
    stream_cluster_features,
)
from iggt4d.utils.geometry import affine_inverse
from iggt4d.utils.ray_utils import get_extrinsic_from_camray


def _wrap_cfg(cfg_obj):
    return OmegaConf.create(cfg_obj)


class IGGT4DNet(nn.Module):
    """Core IGGT4D network for depth, ray, camera, and instance prediction.

    The network combines a DINOv2 backbone, a unified TriDPT depth/ray/instance
    head, and optional camera encoder/decoder modules. Depth and ray features
    form the geometry prior injected into the instance branch. Full-sequence
    inference processes all frames together. Streaming inference processes one
    frame at a time, reuses backbone and camera-encoder KV caches, and
    immediately converts every instance feature map to an instance mask.

    Args:
        net: Backbone module or object configuration.
        head: TriDPT module or object configuration.
        cam_dec: Optional camera decoder module or configuration.
        cam_enc: Optional camera encoder module or configuration.
        use_gradient_checkpointing: Enable checkpointing when constructing the
            backbone from configuration.

    Outputs use a leading ``(B, N)`` batch/frame layout. They include depth,
    depth confidence, extrinsics, intrinsics, and optional auxiliary features.
    Instance inference additionally returns ``ins_feature`` and ``ins_mask``.
    """

    # Patch size for feature extraction
    PATCH_SIZE = 14

    def __init__(self, net, head, cam_dec=None, cam_enc=None, use_gradient_checkpointing=False):
        super().__init__()
        # If net is a config object, add use_gradient_checkpointing to it
        if not isinstance(net, nn.Module):
            net_cfg = _wrap_cfg(net)
            # Add use_gradient_checkpointing to net config if not already present
            if not hasattr(net_cfg, 'use_gradient_checkpointing'):
                net_cfg.use_gradient_checkpointing = use_gradient_checkpointing
            elif use_gradient_checkpointing:
                # Override if explicitly provided
                net_cfg.use_gradient_checkpointing = use_gradient_checkpointing
            self.backbone = create_object(net_cfg)
        else:
            self.backbone = net
        self.head = head if isinstance(head, nn.Module) else create_object(_wrap_cfg(head))
        self.cam_dec, self.cam_enc = None, None
        if cam_dec is not None:
            self.cam_dec = (
                cam_dec if isinstance(cam_dec, nn.Module) else create_object(_wrap_cfg(cam_dec))
            )
            self.cam_enc = (
                cam_enc if isinstance(cam_enc, nn.Module) else create_object(_wrap_cfg(cam_enc))
            )
    def forward(
        self,
        x: torch.Tensor,
        extrinsics: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
        export_feat_layers: list[int] | None = None,
        use_ray_pose: bool = False,
        ref_view_strategy: str = "first",
        run_instance: bool = True,
        cluster_instances: bool = True,
        rewrite_history_on_merge: bool = True,
        match_threshold: float = CLUSTERING_CONFIG["match_threshold"],
        grow_threshold: float = CLUSTERING_CONFIG["grow_threshold"],
        min_pixels: int = CLUSTERING_CONFIG["min_pixels"],
        causal_mask: bool = False,
        run_camera_head: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Process the sequence, optionally restricting attention to past and current frames."""
        if causal_mask and ref_view_strategy != "first":
            raise ValueError("Causal sequences must preserve the first frame as their reference")
        if extrinsics is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                cam_token = self.cam_enc(extrinsics, intrinsics, x.shape[-2:], causal_mask=causal_mask)
        else:
            cam_token = None

        backbone_kwargs = {
            'cam_token': cam_token,
            'ref_view_strategy': ref_view_strategy,
            'export_feat_layers': list(export_feat_layers or []),
            'causal_mask': causal_mask,
        }
        # Preserve the caller's precision while releasing autocast weight copies
        # between backbone operations on long full-sequence inputs.
        device_type = x.device.type
        with torch.autocast(
            device_type=device_type,
            enabled=torch.is_autocast_enabled(device_type),
            dtype=torch.get_autocast_dtype(device_type),
            cache_enabled=False,
        ):
            feats, aux_feats = self.backbone(x, **backbone_kwargs)
        if not export_feat_layers:
            aux_feats = None

        H, W = x.shape[-2], x.shape[-1]

        with torch.autocast(device_type=x.device.type, enabled=False):
            camera_output = (
                None
                if use_ray_pose or not run_camera_head
                else self._process_camera_estimation(feats, H, W, Dict())
            )
            head_feats = [(feat[0],) for feat in feats]
            del feats
            output = self._process_tridpt_head(head_feats, H, W, run_instance=run_instance)
            del head_feats
            if cluster_instances and "ins_feature" in output:
                output.ins_mask = self._cluster_instance_sequence(
                    output.ins_feature,
                    rewrite_history_on_merge=rewrite_history_on_merge,
                    match_threshold=match_threshold,
                    grow_threshold=grow_threshold,
                    min_pixels=min_pixels,
                )
            
            if use_ray_pose:
                output = self._process_ray_pose_estimation(output, H, W)
            else:
                if "ray_conf" in output:
                    del output.ray_conf
                if camera_output is not None:
                    output.update(camera_output)

        if export_feat_layers and aux_feats is not None:
            output.aux = self._extract_auxiliary_features(aux_feats, export_feat_layers, H, W)
        else:
            output.aux = Dict()

        return output

    @torch.no_grad()
    def forward_streaming(
        self,
        x: torch.Tensor,
        extrinsics: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
        export_feat_layers: list[int] | None = None,
        use_ray_pose: bool = False,
        ref_view_strategy: str = "first",
        run_instance: bool = True,
        cluster_instances: bool = True,
        rewrite_history_on_merge: bool = True,
        match_threshold: float = CLUSTERING_CONFIG["match_threshold"],
        grow_threshold: float = CLUSTERING_CONFIG["grow_threshold"],
        min_pixels: int = CLUSTERING_CONFIG["min_pixels"],
    ) -> Dict[str, torch.Tensor]:
        """Run frame-by-frame inference with KV caches and immediate masks.

        A separate instance clusterer is maintained for each batch item. When
        historical rewriting is enabled, later global-center merges update the
        masks already stored in earlier frame predictions before concatenation.
        """
        batch_size, num_frames, _, H, W = x.shape
        device = next(self.backbone.parameters()).device
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        feat_layers = list(export_feat_layers or [])
        for module in self.backbone.modules():
            if hasattr(module, "_raw_kv_max_frames"):
                module._raw_kv_max_frames = num_frames
        cam_enc_kv_cache = None
        past_key_values = None
        predictions = []
        instance_clusterers = (
            [
                StreamingInstanceClusterer(
                    match_threshold=match_threshold,
                    grow_threshold=grow_threshold,
                    min_pixels=min_pixels,
                    rewrite_history_on_merge=rewrite_history_on_merge,
                )
                for _ in range(batch_size)
            ]
            if run_instance and cluster_instances
            else []
        )

        for frame_idx in tqdm(
            range(num_frames),
            desc="Streaming inference",
            unit="frame",
            dynamic_ncols=True,
        ):
            current_x = x[:, frame_idx : frame_idx + 1].to(device, non_blocking=True)
            if extrinsics is not None:
                with torch.autocast(device_type=device.type, enabled=False):
                    cam_token, cam_enc_kv_cache = self.cam_enc(
                        extrinsics[:, frame_idx : frame_idx + 1].to(device, non_blocking=True),
                        intrinsics[:, frame_idx : frame_idx + 1].to(device, non_blocking=True),
                        current_x.shape[-2:],
                        kv_cache_list=cam_enc_kv_cache,
                        use_cache=True,
                    )
            else:
                cam_token = None

            # Each backbone weight is used once per step. Avoid keeping its
            # autocast copy resident alongside the FP32 decoder and the KV cache.
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, cache_enabled=False):
                feats, aux_feats, past_key_values = self.backbone(
                    current_x,
                    cam_token=cam_token,
                    ref_view_strategy=ref_view_strategy,
                    past_key_values=past_key_values,
                    use_cache=True,
                    export_feat_layers=feat_layers,
                )
            if not feat_layers:
                aux_feats = None

            with torch.autocast(device_type=device.type, enabled=False):
                camera_output = (
                    None
                    if use_ray_pose
                    else self._process_camera_estimation(feats, H, W, Dict())
                )
                head_feats = [(feat[0],) for feat in feats]
                del feats
                output = self._process_tridpt_head(head_feats, H, W, run_instance=run_instance)
                del head_feats
                if cluster_instances and "ins_feature" in output:
                    output.ins_mask = self._cluster_instance_frame(
                        output.ins_feature, instance_clusterers
                    )
                if use_ray_pose:
                    output = self._process_ray_pose_estimation(output, H, W)
                else:
                    if "ray_conf" in output:
                        del output.ray_conf
                    output.update(camera_output)

            if feat_layers and aux_feats is not None:
                output.aux = self._extract_auxiliary_features(
                    aux_feats, feat_layers, H, W
                )
            else:
                output.aux = Dict()

            self._cleanup_intermediate_features(output)
            self._offload_to_cpu(output)
            predictions.append(output)

            del aux_feats, current_x

        return self._merge_streaming_predictions(predictions)

    @staticmethod
    def _cluster_instance_sequence(
        ins_feature,
        rewrite_history_on_merge,
        match_threshold,
        grow_threshold,
        min_pixels,
    ):
        """Cluster each batch item's complete instance-feature sequence."""
        masks = []
        for batch_feature in ins_feature:
            feature_sequence = batch_feature.permute(0, 2, 3, 1).detach()
            masks.append(
                stream_cluster_features(
                    feature_sequence,
                    match_threshold=match_threshold,
                    grow_threshold=grow_threshold,
                    min_pixels=min_pixels,
                    rewrite_history_on_merge=rewrite_history_on_merge,
                )
            )
        return torch.stack(masks, dim=0)

    @staticmethod
    def _cluster_instance_frame(ins_feature, clusterers):
        """Cluster one frame and retain live mask references when requested."""
        if ins_feature.shape[1] != 1 or ins_feature.shape[0] != len(clusterers):
            raise ValueError(
                "Streaming instance clustering expects one frame and one clusterer "
                f"per batch item, got feature shape {tuple(ins_feature.shape)} "
                f"and {len(clusterers)} clusterers"
            )
        masks = [
            clusterer(frame_feature.permute(1, 2, 0).detach())
            for frame_feature, clusterer in zip(
                ins_feature[:, 0], clusterers, strict=True
            )
        ]
        stacked_masks = torch.stack(masks, dim=0)[:, None]
        # Future center merges must update the masks already stored in predictions.
        for batch_idx, clusterer in enumerate(clusterers):
            if clusterer.rewrite_history_on_merge:
                clusterer.saved_masks[-1] = stacked_masks[batch_idx, 0]
        return stacked_masks

    @staticmethod
    def _cleanup_intermediate_features(output):
        """Drop intermediate ray maps before accumulating frame predictions."""
        for k in ['ray', 'ray_conf']:
            if k in output:
                del output[k]

    @staticmethod
    def _offload_to_cpu(output):
        """Move one frame's retained outputs to CPU to release GPU memory."""
        for k, v in output.items():
            if isinstance(v, torch.Tensor):
                output[k] = v.cpu()
        if hasattr(output, 'aux') and output.aux:
            for aux_key, aux_value in output.aux.items():
                if isinstance(aux_value, torch.Tensor):
                    output.aux[aux_key] = aux_value.cpu()

    def _process_ray_pose_estimation(
        self, output: Dict[str, torch.Tensor], height: int, width: int
    ) -> Dict[str, torch.Tensor]:
        """Process ray pose estimation if ray pose decoder is available."""
        if "ray" in output and "ray_conf" in output:
            pred_extrinsic, pred_focal_lengths, pred_principal_points = get_extrinsic_from_camray(
                output.ray,
                output.ray_conf,
                output.ray.shape[-3],
                output.ray.shape[-2],
            )
            pred_extrinsic = affine_inverse(pred_extrinsic) # c2w -> w2c
            pred_extrinsic = pred_extrinsic[:, :, :3, :]
            pred_intrinsic = torch.eye(3, 3)[None, None].repeat(pred_extrinsic.shape[0], pred_extrinsic.shape[1], 1, 1).clone().to(pred_extrinsic.device)
            pred_intrinsic[:, :, 0, 0] = pred_focal_lengths[:, :, 0] / 2 * width
            pred_intrinsic[:, :, 1, 1] = pred_focal_lengths[:, :, 1] / 2 * height
            pred_intrinsic[:, :, 0, 2] = pred_principal_points[:, :, 0] * width * 0.5
            pred_intrinsic[:, :, 1, 2] = pred_principal_points[:, :, 1] * height * 0.5
            del output.ray
            del output.ray_conf
            output.extrinsics_ray = pred_extrinsic
            output.intrinsics_ray = pred_intrinsic
            output.extrinsics = pred_extrinsic
            output.intrinsics = pred_intrinsic
        return output

    def _process_tridpt_head(
        self,
        feats: list[torch.Tensor],
        H: int,
        W: int,
        run_instance: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run the unified TriDPT depth/ray/instance head."""
        return self.head(
            feats,
            H,
            W,
            patch_start_idx=0,
            run_instance=run_instance,
        )

    def _process_camera_estimation(
        self,
        feats: list[torch.Tensor],
        H: int,
        W: int,
        output: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Process camera pose estimation if camera decoder is available."""
        if self.cam_dec is not None:
            pose_enc = self.cam_dec(feats[-1][1])

            if "ray_conf" in output:
                del output.ray_conf

            c2w, ixt = pose_encoding_to_extri_intri(pose_enc, (H, W))
            output.extrinsics = affine_inverse(c2w)
            output.intrinsics = ixt
            output.pose_enc = pose_enc

        return output

    def _extract_auxiliary_features(
        self, feats: list[torch.Tensor], feat_layers: list[int], H: int, W: int
    ) -> Dict[str, torch.Tensor]:
        """Extract auxiliary features from specified layers."""
        aux_features = Dict()
        assert len(feats) == len(feat_layers)
        for feat, feat_layer in zip(feats, feat_layers):
            # Reshape features to spatial dimensions
            feat_reshaped = feat.reshape(
                [
                    feat.shape[0],
                    feat.shape[1],
                    H // self.PATCH_SIZE,
                    W // self.PATCH_SIZE,
                    feat.shape[-1],
                ]
            )
            aux_features[f"feat_layer_{feat_layer}"] = feat_reshaped

        return aux_features

    def _merge_streaming_predictions(
        self,
        all_predictions: list,
    ) -> Dict[str, torch.Tensor]:
        merged = Dict()
        first_pred = all_predictions[0]

        tensor_keys_to_merge = [
            'depth', 'depth_conf', 'extrinsics', 'intrinsics',
            'extrinsics_ray', 'intrinsics_ray', 'pose_enc',
            'ins_feature', 'ins_mask'
        ]

        for key in tensor_keys_to_merge:
            tensors_to_cat = [
                getattr(pred, key)
                for pred in all_predictions
                if hasattr(pred, key) and isinstance(getattr(pred, key), torch.Tensor)
            ]
            if tensors_to_cat:
                merged[key] = torch.cat(tensors_to_cat, dim=1)

        if hasattr(first_pred, 'aux') and first_pred.aux and len(first_pred.aux) > 0:
            merged.aux = Dict()
            for aux_key in first_pred.aux.keys():
                aux_tensors = [
                    pred.aux[aux_key]
                    for pred in all_predictions
                    if (
                        hasattr(pred, 'aux')
                        and aux_key in pred.aux
                        and isinstance(pred.aux[aux_key], torch.Tensor)
                    )
                ]
                if aux_tensors:
                    merged.aux[aux_key] = torch.cat(aux_tensors, dim=1)

        return merged

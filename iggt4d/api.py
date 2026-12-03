# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# This file has been modified by Beijing Horizon Information Technology Co., Ltd. on 2026/08/31.
# Modification: Adapted the public API for IGGT4D model loading and streaming inference.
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
"""
IGGT4D API module.

This module provides the fixed IGGT4D inference API.
"""

from __future__ import annotations

import time
from typing import Optional, Sequence
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from iggt4d.cfg import create_object
from iggt4d.specs import Prediction
from iggt4d.streaming_cluster import CLUSTERING_CONFIG
from iggt4d.utils.geometry import affine_inverse
from iggt4d.utils.io.input_processor import InputProcessor
from iggt4d.utils.io.output_processor import OutputProcessor
from iggt4d.utils.logger import logger
from iggt4d.utils.model_loading import checkpoint_size, load_model_weights, model_config, resolve_checkpoint
from iggt4d.utils.pose_align import align_poses_umeyama

torch.backends.cudnn.benchmark = False

class IGGT4D(nn.Module):
    """High-level inference API for Large and Giant IGGT4D checkpoints.

    Construction loads the packaged model config and strictly restores its
    safetensors checkpoint. ``forward`` accepts preprocessed tensors, while
    ``inference`` also handles image preprocessing, optional camera alignment,
    and result export.
    """

    def __init__(self, checkpoint=None):
        super().__init__()
        path = resolve_checkpoint(checkpoint)
        self.config = model_config(checkpoint_size(path))
        self.model = create_object(self.config)
        self.checkpoint_path = load_model_weights(self.model, path)
        self.model.eval()

        # Initialize processors
        self.input_processor = InputProcessor()
        self.output_processor = OutputProcessor()

        # Device management (set by user)
        self.device = None

    @torch.inference_mode()
    def forward(
        self,
        image: torch.Tensor,
        extrinsics: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
        export_feat_layers: list[int] | None = None,
        use_ray_pose: bool = False,
        ref_view_strategy: str = "first",
        streaming: bool = False,
        run_instance: bool = True,
        cluster_instances: bool = True,
        rewrite_history_on_merge: bool = True,
        match_threshold: float = CLUSTERING_CONFIG["match_threshold"],
        grow_threshold: float = CLUSTERING_CONFIG["grow_threshold"],
        min_pixels: int = CLUSTERING_CONFIG["min_pixels"],
    ) -> dict[str, torch.Tensor]:
        """Run tensor inference in full-sequence or streaming mode.

        Args:
            image: Input batch with shape ``(B, N, 3, H, W)`` on the model device, or on CPU for streaming.
            extrinsics: Optional camera extrinsics with shape ``(B, N, 4, 4)``.
            intrinsics: Optional camera intrinsics with shape ``(B, N, 3, 3)``.
            export_feat_layers: Layer indices to return intermediate features for.
            use_ray_pose: Use ray-based pose estimation instead of camera decoder.
            ref_view_strategy: Strategy for selecting reference view from multiple views.
            streaming: Select sequential KV-cache inference instead of full-sequence inference.
            run_instance: Run the instance head and produce instance features.
            cluster_instances: Convert instance features into integer instance masks.
            rewrite_history_on_merge: Remap earlier instance IDs after center merges.
            match_threshold: Similarity threshold for matching and center merging.
            grow_threshold: Per-frame similarity threshold for region growing.
            min_pixels: Minimum per-frame candidate instance area.

        Returns:
            Model predictions containing depth, confidence, camera parameters,
            and optional auxiliary features. With ``run_instance=True``, both
            ``ins_feature`` and its immediately clustered ``ins_mask`` are
            included.
        """
        # Determine optimal autocast dtype
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(
            device_type=self._get_model_device().type if streaming else image.device.type,
            dtype=autocast_dtype,
            enabled=not streaming,
        ):
            forward_fn = self.model.forward_streaming if streaming else self.model.forward
            forward_kwargs = {
                "export_feat_layers": export_feat_layers,
                "use_ray_pose": use_ray_pose,
                "ref_view_strategy": ref_view_strategy,
                "run_instance": run_instance,
                "cluster_instances": cluster_instances,
                "rewrite_history_on_merge": rewrite_history_on_merge,
                "match_threshold": match_threshold,
                "grow_threshold": grow_threshold,
                "min_pixels": min_pixels,
            }
            return forward_fn(
                image,
                extrinsics,
                intrinsics,
                **forward_kwargs,
            )

    def inference(
        self,
        image: list[np.ndarray | Image.Image | str],
        extrinsics: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
        align_to_input_ext_scale: bool = True,
        use_ray_pose: bool = False,
        ref_view_strategy: str = "first",
        streaming: bool = False,
        process_res: int | tuple[int, int] = 504,
        process_res_method: str = "upper_bound_resize",
        export_dir: str | None = None,
        export_format: str = "mini_npz",
        export_feat_layers: Sequence[int] | None = None,
        run_instance: bool = True,
        cluster_instances: bool = True,
        rewrite_history_on_merge: bool = True,
        match_threshold: float = CLUSTERING_CONFIG["match_threshold"],
        grow_threshold: float = CLUSTERING_CONFIG["grow_threshold"],
        min_pixels: int = CLUSTERING_CONFIG["min_pixels"],
        # GLB export parameters
        conf_thresh_percentile: float = 40.0,
        num_max_points: int = 1_000_000,
        show_cameras: bool = True,
        export_kwargs: Optional[dict] = {},
    ) -> Prediction:
        """Preprocess images, run the model, and optionally export predictions.

        Args:
            image: List of input images (numpy arrays, PIL Images, or file paths)
            extrinsics: Camera extrinsics (N, 4, 4)
            intrinsics: Camera intrinsics (N, 3, 3)
            align_to_input_ext_scale: Align predicted scale to the input poses.
            use_ray_pose: Use ray-based pose estimation instead of the camera decoder.
            ref_view_strategy: Strategy for selecting reference view from multiple views.
                Options: "first", "middle", "saddle_balanced", "saddle_sim_range".
                Default: "first". For at most two views, no reordering is performed.
            streaming: Run frame by frame with KV-cache reuse.
            process_res: Processing resolution.
            process_res_method: Resize method for processing.
            export_dir: Directory to export results.
            export_format: Export format (mini_npz, npz, glb, depth_vis).
            export_feat_layers: Layer indices to export intermediate features from.
            run_instance: If False, skip instance prediction (depth/pose only).
            cluster_instances: If False, retain instance features without generating masks.
            rewrite_history_on_merge: Remap earlier instance IDs after center merges.
            match_threshold: Similarity threshold for matching and center merging.
            grow_threshold: Per-frame similarity threshold for region growing.
            min_pixels: Minimum per-frame candidate instance area.
            conf_thresh_percentile: GLB confidence percentile threshold.
            num_max_points: Maximum number of points in a GLB point cloud.
            show_cameras: Include camera wireframes in GLB output.
            export_kwargs: Additional arguments passed to export functions.

        Returns:
            A prediction containing depth, confidence, cameras, processed
            images, and instance features/masks when instance inference runs.
        """
        # Preprocess images
        imgs_cpu, extrinsics, intrinsics = self._preprocess_inputs(
            image, extrinsics, intrinsics, process_res, process_res_method
        )

        # Prepare tensors for model
        imgs, ex_t, in_t = self._prepare_model_inputs(
            imgs_cpu, extrinsics, intrinsics, streaming=streaming
        )

        # Normalize extrinsics
        ex_t_norm = self._normalize_extrinsics(ex_t.clone() if ex_t is not None else None)

        # Run model forward pass
        export_feat_layers = list(export_feat_layers) if export_feat_layers is not None else []

        raw_output = self._run_model_forward(
            imgs,
            ex_t_norm,
            in_t,
            export_feat_layers,
            use_ray_pose,
            ref_view_strategy,
            streaming,
            run_instance=run_instance,
            cluster_instances=cluster_instances,
            rewrite_history_on_merge=rewrite_history_on_merge,
            match_threshold=match_threshold,
            grow_threshold=grow_threshold,
            min_pixels=min_pixels,
        )

        # Convert raw output to prediction
        prediction = self._convert_to_prediction(raw_output)

        # Align prediction to extrinsincs
        prediction = self._align_to_input_extrinsics_intrinsics(
            extrinsics, intrinsics, prediction, align_to_input_ext_scale
        )

        # Add processed images for visualization
        prediction = self._add_processed_images(prediction, imgs_cpu)

        # Export if requested
        if export_dir is not None:

            # Add GLB export parameters
            if "glb" in export_format:
                if "glb" not in export_kwargs:
                    export_kwargs["glb"] = {}
                export_kwargs["glb"].update(
                    {
                        "conf_thresh_percentile": conf_thresh_percentile,
                        "num_max_points": num_max_points,
                        "show_cameras": show_cameras,
                    }
                )
            self._export_results(prediction, export_format, export_dir, **export_kwargs)

        return prediction

    def _preprocess_inputs(
        self,
        image: list[np.ndarray | Image.Image | str],
        extrinsics: np.ndarray | None = None,
        intrinsics: np.ndarray | None = None,
        process_res: int | tuple[int, int] = 504,
        process_res_method: str = "upper_bound_resize",
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Preprocess input images using input processor."""
        start_time = time.time()
        imgs_cpu, extrinsics, intrinsics = self.input_processor(
            image,
            extrinsics.copy() if extrinsics is not None else None,
            intrinsics.copy() if intrinsics is not None else None,
            process_res,
            process_res_method,
        )
        end_time = time.time()
        logger.info(
            "Processed Images Done taking",
            end_time - start_time,
            "seconds. Shape: ",
            imgs_cpu.shape,
        )
        return imgs_cpu, extrinsics, intrinsics

    def _prepare_model_inputs(
        self,
        imgs_cpu: torch.Tensor,
        extrinsics: torch.Tensor | None,
        intrinsics: torch.Tensor | None,
        *,
        streaming: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Prepare tensors for model input."""
        device = self._get_model_device()

        imgs = imgs_cpu if streaming else imgs_cpu.to(device, non_blocking=True)
        imgs = imgs[None].float()

        # Convert camera parameters to tensors
        ex_t = (
            extrinsics.to(device, non_blocking=True)[None].float()
            if extrinsics is not None
            else None
        )
        in_t = (
            intrinsics.to(device, non_blocking=True)[None].float()
            if intrinsics is not None
            else None
        )

        return imgs, ex_t, in_t

    def _normalize_extrinsics(self, ex_t: torch.Tensor | None) -> torch.Tensor | None:
        """Normalize extrinsics"""
        if ex_t is None:
            return None
        transform = affine_inverse(ex_t[:, :1])
        ex_t_norm = ex_t @ transform
        c2ws = affine_inverse(ex_t_norm)
        translations = c2ws[..., :3, 3]
        dists = translations.norm(dim=-1)
        median_dist = torch.median(dists)
        median_dist = torch.clamp(median_dist, min=1e-1)
        ex_t_norm[..., :3, 3] = ex_t_norm[..., :3, 3] / median_dist
        return ex_t_norm

    def _align_to_input_extrinsics_intrinsics(
        self,
        extrinsics: torch.Tensor | None,
        intrinsics: torch.Tensor | None,
        prediction: Prediction,
        align_to_input_ext_scale: bool = True,
        ransac_view_thresh: int = 10,
    ) -> Prediction:
        """Align depth map to input extrinsics"""
        if extrinsics is None:
            return prediction
        prediction.intrinsics = intrinsics.numpy()
        _, _, scale, aligned_extrinsics = align_poses_umeyama(
            prediction.extrinsics,
            extrinsics.numpy(),
            ransac=len(extrinsics) >= ransac_view_thresh,
            return_aligned=True,
            random_state=42,
        )
        if align_to_input_ext_scale:
            prediction.extrinsics = extrinsics[..., :3, :].numpy()
            prediction.depth /= scale
        else:
            prediction.extrinsics = aligned_extrinsics
        return prediction

    def _run_model_forward(
        self,
        imgs: torch.Tensor,
        ex_t: torch.Tensor | None,
        in_t: torch.Tensor | None,
        export_feat_layers: Sequence[int] | None = None,
        use_ray_pose: bool = False,
        ref_view_strategy: str = "first",
        streaming: bool = False,
        run_instance: bool = True,
        cluster_instances: bool = True,
        rewrite_history_on_merge: bool = True,
        match_threshold: float = CLUSTERING_CONFIG["match_threshold"],
        grow_threshold: float = CLUSTERING_CONFIG["grow_threshold"],
        min_pixels: int = CLUSTERING_CONFIG["min_pixels"],
    ) -> dict[str, torch.Tensor]:
        """Run model forward pass.

        When ``streaming`` is True, run the model frame by frame with KV-cache
        reuse. Otherwise, run the regular full-sequence forward.
        """
        device = self._get_model_device() if streaming else imgs.device
        need_sync = device.type == "cuda"
        if need_sync:
            torch.cuda.synchronize(device)
        start_time = time.time()
        feat_layers = list(export_feat_layers) if export_feat_layers is not None else None
        output = self.forward(
            imgs,
            ex_t,
            in_t,
            export_feat_layers=feat_layers,
            use_ray_pose=use_ray_pose,
            ref_view_strategy=ref_view_strategy,
            streaming=streaming,
            run_instance=run_instance,
            cluster_instances=cluster_instances,
            rewrite_history_on_merge=rewrite_history_on_merge,
            match_threshold=match_threshold,
            grow_threshold=grow_threshold,
            min_pixels=min_pixels,
        )
        if need_sync:
            torch.cuda.synchronize(device)
        end_time = time.time()
        logger.info(f"Model Forward Pass Done. Time: {end_time - start_time} seconds")
        return output

    def _convert_to_prediction(self, raw_output: dict[str, torch.Tensor]) -> Prediction:
        """Convert raw model output to Prediction object."""
        start_time = time.time()
        output = self.output_processor(raw_output)
        end_time = time.time()
        logger.info(f"Conversion to Prediction Done. Time: {end_time - start_time} seconds")
        return output

    def _add_processed_images(self, prediction: Prediction, imgs_cpu: torch.Tensor) -> Prediction:
        """Add processed images to prediction for visualization."""
        # Convert from (N, 3, H, W) to (N, H, W, 3) and denormalize
        processed_imgs = imgs_cpu.permute(0, 2, 3, 1).cpu().numpy()  # (N, H, W, 3)

        # Denormalize from ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        processed_imgs = processed_imgs * std + mean
        processed_imgs = np.clip(processed_imgs, 0, 1)
        processed_imgs = (processed_imgs * 255).astype(np.uint8)

        prediction.processed_images = processed_imgs
        return prediction

    def _export_results(
        self, prediction: Prediction, export_format: str, export_dir: str, **kwargs
    ) -> None:
        """The minimal release exports results through ``streaming_infer.py``."""
        raise NotImplementedError(
            "Generic export backends are not included in the minimal release. "
            "Use streaming_infer.py to write single-scene outputs."
        )

    def _get_model_device(self) -> torch.device:
        """
        Get the device where the model is located.

        Returns:
            Device where the model parameters are located

        Raises:
            ValueError: If no tensors are found in the model
        """
        if self.device is not None:
            return self.device

        # Find device from parameters
        for param in self.parameters():
            self.device = param.device
            return param.device

        # Find device from buffers
        for buffer in self.buffers():
            self.device = buffer.device
            return buffer.device

        raise ValueError("No tensor found in model")

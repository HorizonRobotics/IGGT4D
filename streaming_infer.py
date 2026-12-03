#!/usr/bin/env python3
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

"""Run IGGT4D on an RGB sequence, with optional cameras and visualizations."""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from iggt4d.api import IGGT4D
from iggt4d.streaming_cluster import CLUSTERING_CONFIG
from iggt4d.utils.depth_visualization import visualize_depth
from iggt4d.utils.instance_visualization import (
    apply_pca_colormap,
    mask_to_evaluation_ids,
    mask_to_rgb,
)
from iggt4d.utils.pointcloud_export import export_inference_pointclouds


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
PROCESS_RESOLUTION = 504
PROCESS_RESOLUTION_METHOD = "upper_bound_resize"


def list_images(image_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_cameras(camera_dir: Path, num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    extrinsics_path = camera_dir / "extrinsics.npy"
    intrinsics_path = camera_dir / "intrinsics.npy"
    if not extrinsics_path.is_file() or not intrinsics_path.is_file():
        raise FileNotFoundError(
            f"{camera_dir} must contain extrinsics.npy and intrinsics.npy"
        )

    extrinsics = np.asarray(np.load(extrinsics_path), dtype=np.float32)
    intrinsics = np.asarray(np.load(intrinsics_path), dtype=np.float32)
    if extrinsics.shape == (num_frames, 3, 4):
        bottom = np.zeros((num_frames, 1, 4), dtype=np.float32)
        bottom[:, 0, 3] = 1.0
        extrinsics = np.concatenate((extrinsics, bottom), axis=1)
    if extrinsics.shape != (num_frames, 4, 4):
        raise ValueError(
            f"Expected extrinsics shape ({num_frames}, 4, 4), got {extrinsics.shape}"
        )
    if intrinsics.shape != (num_frames, 3, 3):
        raise ValueError(
            f"Expected intrinsics shape ({num_frames}, 3, 3), got {intrinsics.shape}"
        )
    return extrinsics, intrinsics


def build_model(device: torch.device, checkpoint=None) -> IGGT4D:
    return IGGT4D(checkpoint=checkpoint).to(device).eval()


def save_outputs(
    output_dir: Path,
    stems: list[str],
    prediction,
    ins_feature: torch.Tensor,
    ins_mask: torch.Tensor,
    visualize: bool,
    save_npy: bool,
    save_ply: bool,
) -> None:
    depth_dir = output_dir / "depth"
    confidence_dir = output_dir / "depth_conf"
    feature_dir = output_dir / "ins_features"
    mask_dir = output_dir / "ins_masks"

    depth = np.asarray(prediction.depth, dtype=np.float32)
    confidence = (
        np.asarray(prediction.conf, dtype=np.float32)
        if prediction.conf is not None
        else None
    )
    features = ins_feature.permute(0, 2, 3, 1).detach().float().cpu().numpy()
    masks = ins_mask.detach().to(dtype=torch.int32, device="cpu").numpy()
    if prediction.extrinsics is None or prediction.intrinsics is None:
        raise RuntimeError("Model output must contain camera extrinsics and intrinsics")

    if save_npy:
        for directory in (depth_dir, feature_dir, mask_dir):
            directory.mkdir(parents=True, exist_ok=True)
        if confidence is not None:
            confidence_dir.mkdir(parents=True, exist_ok=True)

    feature_rgb = None
    if visualize or save_ply:
        feature_rgb = apply_pca_colormap(torch.from_numpy(features)).numpy()
        feature_rgb = (feature_rgb.clip(0.0, 1.0) * 255.0).astype(np.uint8)
    if visualize:
        for name in ("depth_vis", "ins_features_vis", "ins_masks_vis"):
            (output_dir / name).mkdir(parents=True, exist_ok=True)

    for index, stem in enumerate(stems):
        mask = mask_to_evaluation_ids(masks[index])
        if save_npy:
            np.save(depth_dir / f"{stem}.npy", depth[index])
            if confidence is not None:
                np.save(confidence_dir / f"{stem}.npy", confidence[index])
            np.save(feature_dir / f"{stem}.npy", features[index])
            np.save(mask_dir / f"{stem}.npy", mask)
        if visualize:
            cv2.imwrite(
                str(output_dir / "depth_vis" / f"{stem}.png"),
                visualize_depth(depth[index]),
            )
            Image.fromarray(feature_rgb[index]).save(
                output_dir / "ins_features_vis" / f"{stem}.png"
            )
            Image.fromarray(mask_to_rgb(mask)).save(
                output_dir / "ins_masks_vis" / f"{stem}.png"
            )

    if save_npy:
        camera_dir = output_dir / "cams"
        camera_dir.mkdir(parents=True, exist_ok=True)
        np.save(camera_dir / "extrinsics.npy", np.asarray(prediction.extrinsics))
        np.save(camera_dir / "intrinsics.npy", np.asarray(prediction.intrinsics))

    if save_ply:
        if prediction.processed_images is None:
            raise RuntimeError("Processed RGB images are required for point-cloud export")
        rgb_ply, ins_ply, point_count = export_inference_pointclouds(
            output_dir,
            depth=depth,
            rgb_images=prediction.processed_images,
            instance_colors=feature_rgb,
            extrinsics=prediction.extrinsics,
            intrinsics=prediction.intrinsics,
        )
        logger.info(
            "Exported %d points to %s and %s",
            point_count,
            rgb_ply,
            ins_ply,
        )


def run_inference(
    model: IGGT4D,
    image_paths: list[Path],
    output_dir: Path,
    extrinsics: np.ndarray | None,
    intrinsics: np.ndarray | None,
    mode: str,
    cluster_mode: str,
    match_threshold: float,
    grow_threshold: float,
    min_pixels: int,
    visualize: bool,
    save_npy: bool,
    save_ply: bool,
) -> None:
    images, ext_cpu, int_cpu = model._preprocess_inputs(
        [str(path) for path in image_paths],
        extrinsics,
        intrinsics,
        process_res=PROCESS_RESOLUTION,
        process_res_method=PROCESS_RESOLUTION_METHOD,
    )
    image_tensor, ext_tensor, int_tensor = model._prepare_model_inputs(
        images, ext_cpu, int_cpu, streaming=mode == "streaming"
    )
    raw_output = model._run_model_forward(
        image_tensor,
        model._normalize_extrinsics(
            ext_tensor.clone() if ext_tensor is not None else None
        ),
        int_tensor,
        streaming=mode == "streaming",
        run_instance=True,
        rewrite_history_on_merge=cluster_mode == "rewrite",
        match_threshold=match_threshold,
        grow_threshold=grow_threshold,
        min_pixels=min_pixels,
    )
    if raw_output.get("ins_feature") is None or raw_output.get("ins_mask") is None:
        raise RuntimeError("Model output must contain both ins_feature and ins_mask")

    prediction = model._convert_to_prediction(raw_output)
    prediction = model._align_to_input_extrinsics_intrinsics(
        ext_cpu, int_cpu, prediction, align_to_input_ext_scale=True
    )
    if save_ply:
        prediction = model._add_processed_images(prediction, images)
    save_outputs(
        output_dir,
        [path.stem for path in image_paths],
        prediction,
        raw_output["ins_feature"][0],
        raw_output["ins_mask"][0],
        visualize,
        save_npy,
        save_ply,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="IGGT4D checkpoint; defaults to checkpoints/model.safetensors")
    parser.add_argument("--image-dir", default="demo/images", type=Path)
    parser.add_argument("--camera-dir", default="demo/cams", type=Path)
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Read extrinsics.npy and intrinsics.npy from --camera-dir.",
    )
    parser.add_argument("--output-dir", default="outputs", type=Path)
    parser.add_argument(
        "--mode",
        choices=("streaming", "full"),
        default="streaming",
        help="Frame-by-frame KV-cache inference or full-sequence inference.",
    )
    parser.add_argument(
        "--cluster-mode",
        choices=("rewrite", "fixed"),
        default="rewrite",
        help="Rewrite historical masks after center merges, or keep them fixed.",
    )
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=CLUSTERING_CONFIG["match_threshold"],
    )
    parser.add_argument(
        "--grow-threshold",
        type=float,
        default=CLUSTERING_CONFIG["grow_threshold"],
    )
    parser.add_argument(
        "--min-pixels", type=int, default=CLUSTERING_CONFIG["min_pixels"]
    )
    parser.add_argument(
        "--visualize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export depth, INS-feature, and INS-mask PNG visualizations.",
    )
    parser.add_argument(
        "--save-npy",
        action="store_true",
        help="Save depth, confidence, INS features, masks, and cameras as NPY files.",
    )
    parser.add_argument(
        "--save-ply",
        action="store_true",
        help="Save RGB and instance-visualization point clouds as PLY files.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not -1.0 <= args.grow_threshold <= args.match_threshold <= 1.0:
        raise SystemExit(
            "Thresholds must satisfy -1 <= grow-threshold <= match-threshold <= 1"
        )
    if args.min_pixels <= 0:
        raise SystemExit("--min-pixels must be positive")


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)

    image_dir = args.image_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not image_dir.is_dir():
        raise SystemExit(f"Image directory does not exist: {image_dir}")
    image_paths = list_images(image_dir)
    if not image_paths:
        raise SystemExit(f"No RGB images found in: {image_dir}")

    extrinsics = intrinsics = None
    if args.camera:
        camera_dir = args.camera_dir.expanduser().resolve()
        if not camera_dir.is_dir():
            raise SystemExit(f"Camera directory does not exist: {camera_dir}")
        extrinsics, intrinsics = load_cameras(camera_dir, len(image_paths))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "frames=%d mode=%s cameras=%s cluster=%s thresholds=(%.3f, %.3f) min_pixels=%d",
        len(image_paths),
        args.mode,
        args.camera,
        args.cluster_mode,
        args.match_threshold,
        args.grow_threshold,
        args.min_pixels,
    )
    logger.info("device=%s output=%s", device, output_dir)

    model = build_model(device, args.weights)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        run_inference(
            model,
            image_paths,
            output_dir,
            extrinsics,
            intrinsics,
            args.mode,
            args.cluster_mode,
            args.match_threshold,
            args.grow_threshold,
            args.min_pixels,
            args.visualize,
            args.save_npy,
            args.save_ply,
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

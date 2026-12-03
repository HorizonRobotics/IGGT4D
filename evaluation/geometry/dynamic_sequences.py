# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic benchmark scene and GT readers shared by Full and Stream."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

SINTEL_SEQUENCES = (
    "alley_2",
    "ambush_4",
    "ambush_5",
    "ambush_6",
    "cave_2",
    "cave_4",
    "market_2",
    "market_5",
    "market_6",
    "shaman_3",
    "sleeping_1",
    "sleeping_2",
    "temple_2",
    "temple_3",
)

BONN_SEQUENCES = (
    "balloon2",
    "crowd2",
    "crowd3",
    "person_tracking2",
    "synchronous",
)

# Motion-capture calibration published with the Bonn RGB-D Dynamic dataset.
BONN_ROS_TRANSFORM = np.array(
    [[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    dtype=np.float64,
)
BONN_CAMERA_TO_MARKER_RAW = np.array(
    [
        [1.0157, 0.1828, -0.2389, 0.0113],
        [0.0009, -0.8431, -0.6413, -0.0098],
        [-0.3009, 0.6147, -0.8085, 0.0111],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

TUM_SEQUENCES = (
    "rgbd_dataset_freiburg3_sitting_halfsphere",
    "rgbd_dataset_freiburg3_sitting_rpy",
    "rgbd_dataset_freiburg3_sitting_static",
    "rgbd_dataset_freiburg3_sitting_xyz",
    "rgbd_dataset_freiburg3_walking_halfsphere",
    "rgbd_dataset_freiburg3_walking_rpy",
    "rgbd_dataset_freiburg3_walking_static",
    "rgbd_dataset_freiburg3_walking_xyz",
)


@dataclass
class Scene:
    scene_id: str
    source_dataset: str
    image_paths: list[Path]
    depth_paths: list[Path]
    depth_format: str
    gt_c2w: np.ndarray


def _read_text_rows(path: Path, expected_columns: int | None = None) -> np.ndarray:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values = [float(value) for value in line.split()]
            if expected_columns is None or len(values) >= expected_columns:
                rows.append(values)
    if not rows:
        raise ValueError(f"No numeric rows found in {path}")
    return np.asarray(rows, dtype=np.float64)


def _tum_rows_to_c2w(rows: np.ndarray) -> np.ndarray:
    translations = rows[:, 1:4]
    rotations = Rotation.from_quat(rows[:, 4:8]).as_matrix()
    poses = np.zeros((len(rows), 3, 4), dtype=np.float32)
    poses[:, :3, :3] = rotations.astype(np.float32)
    poses[:, :3, 3] = translations.astype(np.float32)
    return poses


def _bonn_camera_to_marker() -> np.ndarray:
    """Convert the published similarity calibration to a rigid camera pose."""
    transform = BONN_CAMERA_TO_MARKER_RAW.copy()
    left_vectors, _, right_vectors = np.linalg.svd(transform[:3, :3])
    handedness = np.diag([1.0, 1.0, np.linalg.det(left_vectors @ right_vectors)])
    transform[:3, :3] = left_vectors @ handedness @ right_vectors
    return transform


def _bonn_rows_to_c2w(rows: np.ndarray) -> np.ndarray:
    """Apply the official inv(T_ROS) @ T_pose @ T_ROS @ T_m conversion."""
    marker_poses = np.tile(np.eye(4, dtype=np.float64), (len(rows), 1, 1))
    marker_poses[:, :3, :] = _tum_rows_to_c2w(rows)
    camera_poses = (
        np.linalg.inv(BONN_ROS_TRANSFORM) @ marker_poses @ BONN_ROS_TRANSFORM @ _bonn_camera_to_marker()
    )
    return camera_poses[:, :3, :].astype(np.float32)


def _invert_w2c(w2c: np.ndarray) -> np.ndarray:
    matrices = np.asarray(w2c, dtype=np.float64)
    if matrices.shape[-2:] == (3, 4):
        full = np.tile(np.eye(4, dtype=np.float64), (len(matrices), 1, 1))
        full[:, :3, :] = matrices
        matrices = full
    return np.linalg.inv(matrices)[:, :3, :].astype(np.float32)


def _read_sintel_depth(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        tag = np.fromfile(handle, dtype=np.float32, count=1)[0]
        if tag != 202021.25:
            raise ValueError(f"Invalid Sintel depth tag in {path}: {tag}")
        width = int(np.fromfile(handle, dtype=np.int32, count=1)[0])
        height = int(np.fromfile(handle, dtype=np.int32, count=1)[0])
        return np.fromfile(handle, dtype=np.float32, count=width * height).reshape(height, width)


def _read_sintel_cam(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        tag = np.fromfile(handle, dtype=np.float32, count=1)[0]
        if tag != 202021.25:
            raise ValueError(f"Invalid Sintel camera tag in {path}: {tag}")
        np.fromfile(handle, dtype=np.float64, count=9)
        w2c = np.fromfile(handle, dtype=np.float64, count=12).reshape(3, 4)
    return _invert_w2c(w2c[None])[0]


def _read_png_depth(path: Path, scale: float) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(path)
    return depth.astype(np.float32) / scale


def _resize_depth(depth: np.ndarray, image_path: Path) -> np.ndarray:
    with Image.open(image_path) as image:
        width, height = image.size
    if depth.shape == (height, width):
        return depth.astype(np.float32)
    return cv2.resize(depth.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)


def _stack_depths(depths: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    array = np.stack(list(depths)).astype(np.float32)
    valid = np.isfinite(array) & (array > 0)
    array[~valid] = 0
    return array, valid


def load_sintel(root: Path, scene_id: str | None = None) -> list[Scene]:
    scenes = []
    training = root / "sintel" / "training"
    for sequence in SINTEL_SEQUENCES:
        if scene_id and sequence != scene_id:
            continue
        image_paths = sorted((training / "final" / sequence).glob("frame_*.png"))
        depth_paths = sorted((training / "depth" / sequence).glob("frame_*.dpt"))
        camera_paths = sorted((training / "camdata_left" / sequence).glob("frame_*.cam"))
        if not image_paths or not (len(image_paths) == len(depth_paths) == len(camera_paths)):
            raise ValueError(f"Incomplete Sintel sequence: {sequence}")
        if (
            not [p.stem for p in image_paths]
            == [p.stem for p in depth_paths]
            == [p.stem for p in camera_paths]
        ):
            raise ValueError(f"Misaligned Sintel frames: {sequence}")
        poses = np.stack([_read_sintel_cam(path) for path in camera_paths])
        scenes.append(
            Scene(
                sequence, "sintel", image_paths, depth_paths, "sintel", poses
            )
        )
    return scenes


def load_bonn(root: Path, scene_id: str | None = None) -> list[Scene]:
    scenes = []
    bonn_root = root / "rgbd_bonn_dataset"
    for sequence in BONN_SEQUENCES:
        if scene_id and sequence != scene_id:
            continue
        scene_root = bonn_root / f"rgbd_bonn_{sequence}"
        image_paths = sorted((scene_root / "rgb_110").glob("*.png"))
        depth_paths = sorted((scene_root / "depth_110").glob("*.png"))
        pose_rows = _read_text_rows(scene_root / "groundtruth_110.txt", 8)
        count = len(image_paths)
        if not count == len(depth_paths) == len(pose_rows) == 110:
            raise ValueError(f"Incomplete Bonn sequence: {sequence}")
        scenes.append(
            Scene(
                sequence,
                "bonn",
                image_paths,
                depth_paths,
                "png_5000",
                _bonn_rows_to_c2w(pose_rows),
            )
        )
    return scenes


def _read_timestamp_index(path: Path) -> tuple[np.ndarray, list[Path]]:
    timestamps = []
    paths = []
    for row in _read_text_rows_with_paths(path):
        timestamps.append(row[0])
        paths.append(path.parent / row[1])
    return np.asarray(timestamps, dtype=np.float64), paths


def _read_text_rows_with_paths(path: Path) -> list[tuple[float, str]]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            timestamp, relative_path = line.split(maxsplit=1)
            rows.append((float(timestamp), relative_path))
    return rows


def load_tum(root: Path, scene_id: str | None = None) -> list[Scene]:
    scenes = []
    tum_root = root / "tum"
    for sequence in TUM_SEQUENCES:
        if scene_id and sequence != scene_id:
            continue
        scene_root = tum_root / sequence
        image_paths = sorted((scene_root / "rgb_90").glob("*.png"), key=lambda path: float(path.stem))
        pose_rows = _read_text_rows(scene_root / "groundtruth_90.txt", 8)
        depth_timestamps, depth_paths = _read_timestamp_index(scene_root / "depth.txt")
        count = len(image_paths)
        if not count == len(pose_rows) == 90:
            raise ValueError(f"Incomplete TUM sequence: {sequence}")
        matched_depth_paths = []
        for image_path in image_paths:
            timestamp = float(image_path.stem)
            nearest = int(np.argmin(np.abs(depth_timestamps - timestamp)))
            matched_depth_paths.append(depth_paths[nearest])
        scenes.append(
            Scene(
                sequence,
                "tum",
                image_paths,
                matched_depth_paths,
                "png_5000",
                _tum_rows_to_c2w(pose_rows),
            )
        )
    return scenes


def shared_scenes(root, ds, manifest):
    """Use the exact ordered Long RGB list also used by instance segmentation."""
    result = []
    for scene, frames in manifest.items():
        source = root / scene
        images = [source / "image" / f for f in frames]
        suffix = ".npy" if ds == "waymo" else ".png"
        depths = [source / "depth" / (p.stem + suffix) for p in images]
        if not all(p.is_file() for p in images + depths):
            raise FileNotFoundError(f"Incomplete image/depth data in {source}")
        poses = []
        for p in images:
            with np.load(source / "cam" / (p.stem + ".npz")) as camera:
                key = "w2c_opencv" if "w2c_opencv" in camera else "extrinsics"
                poses.append(camera[key])
        fmt = "npy" if ds == "waymo" else "pointodyssey_png"
        result.append(Scene(scene, ds, images, depths, fmt, _invert_w2c(np.stack(poses))))
    return result


def _resize_prediction(prediction: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if prediction.shape[1:] == shape:
        return prediction.astype(np.float32)
    height, width = shape
    return np.stack(
        [
            cv2.resize(frame.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
            for frame in prediction
        ]
    )


def _load_scene_depth(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    depths = []
    for image_path, depth_path in zip(scene.image_paths, scene.depth_paths):
        if scene.depth_format == "sintel":
            depth = _read_sintel_depth(depth_path)
            depth[depth >= 1e9] = 0.0
        elif scene.depth_format == "png_5000":
            depth = _read_png_depth(depth_path, 5000.0)
        elif scene.depth_format == "npy":
            depth = np.load(depth_path).astype(np.float32)
        elif scene.depth_format == "pointodyssey_png":
            depth = _read_png_depth(depth_path, 65535.0) * 1000.0
        else:
            raise ValueError(f"Unsupported depth format: {scene.depth_format}")
        depths.append(_resize_depth(depth, image_path))
    return _stack_depths(depths)

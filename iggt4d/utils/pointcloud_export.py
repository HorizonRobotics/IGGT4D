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

"""Point-cloud export utilities for IGGT4D inference results."""

from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np


def to_homogeneous_extrinsics(extrinsics: np.ndarray) -> np.ndarray:
    extrinsics = np.asarray(extrinsics, dtype=np.float32)
    if extrinsics.shape[-2:] == (4, 4):
        return extrinsics
    if extrinsics.shape[-2:] != (3, 4):
        raise ValueError(
            f"Expected extrinsics [...,3,4] or [...,4,4], got {extrinsics.shape}"
        )
    homogeneous = np.broadcast_to(
        np.eye(4, dtype=np.float32), (*extrinsics.shape[:-2], 4, 4)
    ).copy()
    homogeneous[..., :3, :4] = extrinsics
    return homogeneous


def invert_w2c_batch(extrinsics: np.ndarray) -> np.ndarray:
    extrinsics = to_homogeneous_extrinsics(extrinsics)
    c2w = np.broadcast_to(np.eye(4, dtype=np.float32), extrinsics.shape).copy()
    rotation = extrinsics[..., :3, :3]
    translation = extrinsics[..., :3, 3]
    rotation_t = np.swapaxes(rotation, -1, -2)
    c2w[..., :3, :3] = rotation_t
    c2w[..., :3, 3] = -(rotation_t @ translation[..., None])[..., 0]
    return c2w


def depth_to_world_points(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    c2w = invert_w2c_batch(extrinsics)
    if depth.ndim != 3:
        raise ValueError(f"Expected depth shape (N,H,W), got {depth.shape}")
    if intrinsics.shape != (depth.shape[0], 3, 3):
        raise ValueError(
            f"Expected intrinsics shape ({depth.shape[0]},3,3), got {intrinsics.shape}"
        )
    if c2w.shape != (depth.shape[0], 4, 4):
        raise ValueError(
            f"Expected extrinsics shape ({depth.shape[0]},3,4) or "
            f"({depth.shape[0]},4,4), got {np.asarray(extrinsics).shape}"
        )

    height, width = depth.shape[1:]
    pixel_x, pixel_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
        indexing="xy",
    )
    world_points = np.empty((*depth.shape, 3), dtype=np.float32)
    for frame_index in range(depth.shape[0]):
        intrinsic = intrinsics[frame_index]
        frame_depth = depth[frame_index]
        camera_points = np.stack(
            (
                (pixel_x - intrinsic[0, 2]) / intrinsic[0, 0] * frame_depth,
                (pixel_y - intrinsic[1, 2]) / intrinsic[1, 1] * frame_depth,
                frame_depth,
            ),
            axis=-1,
        )
        pose = c2w[frame_index]
        world_points[frame_index] = (
            camera_points @ pose[:3, :3].T + pose[:3, 3]
        )
    return world_points


def camera_color(index: int, count: int) -> np.ndarray:
    hue = 0.0 if count <= 1 else float(index) / float(count)
    rgb = colorsys.hsv_to_rgb(hue, 0.9, 1.0)
    return np.asarray([int(channel * 255.0) for channel in rgb], dtype=np.uint8)


def infer_camera_size(points: np.ndarray, c2w: np.ndarray) -> float:
    if len(points) > 0:
        sample = points
        if len(sample) > 100_000:
            indices = np.linspace(0, len(sample) - 1, 100_000).astype(np.int64)
            sample = sample[indices]
        lower = np.percentile(sample, 5.0, axis=0)
        upper = np.percentile(sample, 95.0, axis=0)
        extent = float(np.linalg.norm(upper - lower))
    elif len(c2w) > 1:
        extent = float(np.linalg.norm(np.ptp(c2w[:, :3, 3], axis=0)))
    else:
        extent = 1.0
    return max(min(extent, 70.0) * 0.035, 0.05)


def camera_vertices_edges(
    c2w: np.ndarray,
    intrinsic: np.ndarray,
    image_hw: tuple[int, int],
    *,
    size: float,
    color: np.ndarray,
    vertex_offset: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, np.ndarray]]]:
    height, width = image_hw
    fx = max(float(intrinsic[0, 0]), 1e-6)
    fy = max(float(intrinsic[1, 1]), 1e-6)
    cx = float(intrinsic[0, 2])
    cy = float(intrinsic[1, 2])
    corners_px = np.asarray(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ],
        dtype=np.float32,
    )
    corners_camera = np.stack(
        (
            (corners_px[:, 0] - cx) / fx * size,
            (corners_px[:, 1] - cy) / fy * size,
            np.full(4, size, dtype=np.float32),
        ),
        axis=-1,
    )
    center_world = c2w[:3, 3]
    corners_world = corners_camera @ c2w[:3, :3].T + center_world
    vertices = np.concatenate((center_world[None], corners_world), axis=0).astype(
        np.float32
    )
    colors = np.broadcast_to(color[None], (5, 3)).copy()
    edge_pairs = (
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 1),
    )
    edges = [
        (vertex_offset + start, vertex_offset + end, color)
        for start, end in edge_pairs
    ]
    return vertices, colors, edges


def write_binary_ply(
    path: Path,
    vertices: np.ndarray,
    colors: np.ndarray,
    edges: list[tuple[int, int, np.ndarray]],
) -> None:
    vertices = np.asarray(vertices, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    if vertices.shape != (len(vertices), 3):
        raise ValueError(f"Expected vertices shape (N,3), got {vertices.shape}")
    if colors.shape != vertices.shape:
        raise ValueError(
            f"Expected colors shape {vertices.shape}, got {colors.shape}"
        )

    vertex_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    vertex_data = np.empty(len(vertices), dtype=vertex_dtype)
    vertex_data["x"] = vertices[:, 0]
    vertex_data["y"] = vertices[:, 1]
    vertex_data["z"] = vertices[:, 2]
    vertex_data["red"] = colors[:, 0]
    vertex_data["green"] = colors[:, 1]
    vertex_data["blue"] = colors[:, 2]

    edge_dtype = np.dtype(
        [
            ("vertex1", "<i4"),
            ("vertex2", "<i4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    edge_data = np.empty(len(edges), dtype=edge_dtype)
    for edge_index, (vertex1, vertex2, color) in enumerate(edges):
        edge_data[edge_index] = (
            int(vertex1),
            int(vertex2),
            int(color[0]),
            int(color[1]),
            int(color[2]),
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {len(vertex_data)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            f"element edge {len(edge_data)}\n"
            "property int vertex1\n"
            "property int vertex2\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        handle.write(header.encode("ascii"))
        vertex_data.tofile(handle)
        edge_data.tofile(handle)


def export_colored_pointcloud(
    path: Path,
    *,
    world_points: np.ndarray,
    colors: np.ndarray,
    valid_points: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
) -> int:
    world_points = np.asarray(world_points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    valid_points = np.asarray(valid_points, dtype=bool)
    if colors.shape != world_points.shape[:-1] + (3,):
        raise ValueError(
            f"Expected colors shape {world_points.shape[:-1] + (3,)}, got {colors.shape}"
        )
    if valid_points.shape != world_points.shape[:-1]:
        raise ValueError(
            f"Expected valid-point shape {world_points.shape[:-1]}, "
            f"got {valid_points.shape}"
        )

    cloud_points = world_points[valid_points]
    cloud_colors = colors[valid_points]
    c2w = invert_w2c_batch(extrinsics)
    camera_size = infer_camera_size(cloud_points, c2w)
    image_hw = tuple(int(value) for value in world_points.shape[1:3])

    vertices = [cloud_points]
    vertex_colors = [cloud_colors]
    edges: list[tuple[int, int, np.ndarray]] = []
    vertex_offset = len(cloud_points)
    for camera_index, pose_c2w in enumerate(c2w):
        camera_vertices, camera_colors, camera_edges = camera_vertices_edges(
            pose_c2w,
            intrinsics[camera_index],
            image_hw,
            size=camera_size,
            color=camera_color(camera_index, len(c2w)),
            vertex_offset=vertex_offset,
        )
        vertices.append(camera_vertices)
        vertex_colors.append(camera_colors)
        edges.extend(camera_edges)
        vertex_offset += len(camera_vertices)

    write_binary_ply(
        path,
        np.concatenate(vertices, axis=0),
        np.concatenate(vertex_colors, axis=0),
        edges,
    )
    return len(cloud_points)


def export_inference_pointclouds(
    output_dir: Path,
    *,
    depth: np.ndarray,
    rgb_images: np.ndarray,
    instance_colors: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[Path, Path, int]:
    depth = np.asarray(depth, dtype=np.float32)
    rgb_images = np.asarray(rgb_images, dtype=np.uint8)
    instance_colors = np.asarray(instance_colors, dtype=np.uint8)
    if rgb_images.shape != depth.shape + (3,):
        raise ValueError(
            f"Expected RGB shape {depth.shape + (3,)}, got {rgb_images.shape}"
        )
    if instance_colors.shape != depth.shape + (3,):
        raise ValueError(
            f"Expected instance-color shape {depth.shape + (3,)}, "
            f"got {instance_colors.shape}"
        )

    valid_points = np.isfinite(depth) & (depth > 0)
    world_points = depth_to_world_points(depth, intrinsics, extrinsics)
    valid_points &= np.isfinite(world_points).all(axis=-1)

    output_dir = Path(output_dir)
    rgb_path = output_dir / "pointcloud_rgb.ply"
    instance_path = output_dir / "pointcloud_ins_vis.ply"
    point_count = export_colored_pointcloud(
        rgb_path,
        world_points=world_points,
        colors=rgb_images,
        valid_points=valid_points,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
    )
    export_colored_pointcloud(
        instance_path,
        world_points=world_points,
        colors=instance_colors,
        valid_points=valid_points,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
    )
    return rgb_path, instance_path, point_count

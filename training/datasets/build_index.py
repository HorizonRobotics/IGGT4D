# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Build the portable training index from the files in an InsScene4D release."""

import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np


SCENE_PATTERNS = {"re10k": "*", "hoi4d": "*/*/*/*/*/*/*", "robotwin": "*/*/*/*"}
GEOMETRY = {
    "depth": "geometry/depths.npy",
    "intrinsics": "geometry/intrinsics.npy",
    "extrinsics": "geometry/extrinsics.npy",
}
ROBOT_ARRAYS = {
    "depth": "depth.npy",
    "intrinsics": "intrinsic_cv.npy",
    "extrinsics": "extrinsic_cv.npy",
    "instances": "mesh_segmentation.npy",
}


def save_index(path, header, scenes):
    if path.suffix != ".joblib":
        raise ValueError(f"Expected a .joblib index path, got {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        joblib.dump({"header": header, "scenes": scenes}, temporary, protocol=5)
        temporary.chmod(0o644)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def frames_in(folder, suffix):
    entries = {}
    for path in folder.iterdir():
        if path.name.endswith(suffix):
            frame = int(path.name.removesuffix(suffix))
            if frame in entries:
                raise ValueError(f"Duplicate frame {frame} in {folder}")
            entries[frame] = path.name
    if not entries:
        raise ValueError(f"No {suffix} frames in {folder}")
    return entries


def index_scene(root, dataset, relative, index_dir):
    scene = root / dataset / "scenes" / relative
    robot = dataset == "robotwin"
    rgbs = frames_in(scene / "rgb", ".jpg" if robot else ".png")
    # RE10K pairs sorted mask rows with lexicographically sorted timestamp filenames.
    # Timestamp strings do not all have the same width.
    rgb_files = (
        sorted(rgbs.values()) if dataset == "re10k" else [rgbs[i] for i in sorted(rgbs)]
    )
    arrays = ROBOT_ARRAYS if robot else GEOMETRY
    if robot:
        frame_ids = sorted(rgbs)
    else:
        suffix = ".png" if dataset == "hoi4d" else "_mask.npy"
        masks = frames_in(scene / "instances", suffix)
        frame_ids = sorted(masks)
        if len(rgbs) != len(masks) or (
            dataset == "hoi4d" and rgbs.keys() != masks.keys()
        ):
            raise ValueError(f"RGB and instance frames disagree at {scene}")

    shapes = {}
    for key, name in arrays.items():
        arr = np.load(scene / name, mmap_mode="r", allow_pickle=False)
        shapes[key] = arr.shape
        if key == "intrinsics" and arr.shape == (3, 3):
            continue
        if arr.ndim < 3 or len(arr) <= frame_ids[-1] or frame_ids[0] < 0:
            raise ValueError(
                f"Frame rows out of bounds for {scene / name} with shape {arr.shape}"
            )
    if shapes["intrinsics"][-2:] != (3, 3) or shapes["extrinsics"][-2:] not in (
        (3, 4),
        (4, 4),
    ):
        raise ValueError(f"Invalid camera shape at {scene}")
    if robot and shapes["instances"][1:3] != shapes["depth"][1:3]:
        raise ValueError(f"Depth and instance grids disagree at {scene}")

    parts = relative.parts
    if robot:
        source = {
            "clean_background": "RoboTwin",
            "random_background": "RoboTwin_random_background",
        }[parts[0]]
        name = "_".join([source, *parts[1:], "head_camera"])
    else:
        name = "_".join(parts)
    modalities = {
        key: os.path.relpath(scene / file, index_dir) for key, file in arrays.items()
    }
    modalities["rgb"] = os.path.relpath(scene / "rgb", index_dir)
    if not robot:
        modalities["instances"] = os.path.relpath(scene / "instances", index_dir)
    record = dict(
        scene_id=name,
        frame_ids=frame_ids,
        array_rows=frame_ids,
        rgb_files=rgb_files,
        modalities=modalities,
        depth_shape=list(shapes["depth"][1:3]),
    )
    return record


def build(root, dataset, output, scenes=None, workers=8):
    scene_root = root / dataset / "scenes"
    if scenes:
        paths = [Path(s) for s in scenes]
    else:
        paths = sorted(
            p.relative_to(scene_root)
            for p in scene_root.glob(SCENE_PATTERNS[dataset])
            if p.is_dir()
        )
    if not paths or any(p.is_absolute() or ".." in p.parts for p in paths):
        raise ValueError("Expected at least one relative scene path")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate scenes in index")
    output.parent.mkdir(exist_ok=True, parents=True)
    header = dict(
        version=1,
        path_base="index_directory",
        dataset=dataset,
        split="train",
        extrinsics="world_to_camera_opencv",
        intrinsics="pixel_coordinates",
        depth_unit="millimetres" if dataset == "robotwin" else "relative",
    )
    scenes = []
    total = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = pool.map(
            lambda p: index_scene(root, dataset, p, output.parent), paths
        )
        for record in records:
            count = len(record["frame_ids"])
            scenes.append(record)
            total += count
    save_index(output, header, scenes)
    print(f"{dataset}: {len(paths)} scenes, {total} frames -> {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SCENE_PATTERNS)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--scene",
        action="append",
        help="Restrict a validation index to selected scene paths",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.scene and args.output is None:
        parser.error("--scene requires a separate --output for the subset index")
    build(
        args.root,
        args.dataset,
        args.output or args.root / args.dataset / "train.joblib",
        args.scene,
        args.workers,
    )

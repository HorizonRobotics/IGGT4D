# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The three public IGGT4D training datasets."""

from pathlib import Path

import yaml
from torch.utils.data import default_collate as collate_sequences

from .common.mixture import TrainingMixture
from .hoi4d import HOI4DDataset
from .re10k import RE10KDataset
from .robotwin import RoboTwin


def preset_datasets():
    path = Path(__file__).resolve().parents[1] / "configs" / "dataset.yaml"
    return yaml.safe_load(path.read_text())["datasets"]


def reader_class(name):
    # Only reader types are fixed; paths, sampling and scene counts come from YAML.
    readers = {"robotwin": RoboTwin, "hoi4d": HOI4DDataset, "re10k": RE10KDataset}
    if name not in readers:
        raise ValueError(f"Unknown dataset: {name}")
    return readers[name]


def select_datasets(recipe, *, root=None, indices=None, scene_slots=None):
    """Apply path overrides and preserve the configured order of scene slots."""
    indices = indices or {}
    scene_slots = scene_slots or {}
    unknown = (indices.keys() | scene_slots.keys()) - recipe.keys()
    if unknown:
        raise ValueError(f"Unknown dataset entries: {sorted(unknown)}")
    selected = {}
    for name, entry in recipe.items():
        if indices and root is None and name not in indices:
            continue
        values = entry.copy()
        if root is not None:
            values["index"] = str(Path(root) / name / "train.joblib")
        if name in indices:
            values["index"] = str(indices[name])
        if name in scene_slots:
            values["scene_slots"] = scene_slots[name]
        selected[name] = values
    return selected


def build_training_dataset(
    *, datasets=None, root=None, indices=None, scene_slots=None, **options
):
    """Instantiate the readers and weights in the dataset YAML recipe."""
    recipe = preset_datasets() if datasets is None else datasets
    # Existing Python callers can pass per-reader options under the dataset name.
    per_reader = {name: options.pop(name) or {} for name in recipe if name in options}
    if root is None and indices is None and per_reader:
        indices = {n: v["index"] for n, v in per_reader.items() if "index" in v} or None
    recipe = select_datasets(recipe, root=root, indices=indices, scene_slots=scene_slots)
    weighted = []
    for name, entry in recipe.items():
        slots = entry["scene_slots"]
        if type(slots) is not int or slots < 1:
            raise ValueError(f"{name}.scene_slots must be a positive integer")
        # Reader-specific YAML values override shared defaults; explicit Python options win last.
        reader_options = {key: value for key, value in entry.items() if key != "scene_slots"}
        kwargs = options | reader_options | per_reader.get(name, {})
        weighted.append((slots, reader_class(name)(root=root, **kwargs)))
    if not weighted:
        raise ValueError("Configure at least one entry under datasets")
    return TrainingMixture(weighted)

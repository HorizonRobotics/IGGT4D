# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Load frame embeddings on demand and cache the matching CLIP text bank."""

from pathlib import Path

import numpy as np
from ..third_party.lseg.extractor import lseg_extractor
from ..third_party.openseg.extractor import openseg_extractor
from ..benchmark_io import dataset_root, save_array, write


DEFAULT_ENCODER = {"waymo": "lseg", "scannetpp": "openseg"}


def text_bank(source, dest, ds, encoder):
    import torch
    import clip

    waymo = ds == "waymo"
    labels = (source / ("semantic_classes.txt" if waymo else "top100.txt")).read_text().splitlines()
    ignored = {"undefined", "dynamic", "static"} if waymo else set()
    names = {
        i: label.strip()
        for i, label in enumerate(labels)
        if label.strip() and label.strip().lower() not in ignored
    }
    model, _ = clip.load("ViT-B/32" if encoder == "lseg" else "ViT-L/14@336px", device="cuda")
    with torch.inference_mode():
        text = model.encode_text(clip.tokenize(list(names.values())).cuda())
        text = text / text.norm(dim=-1, keepdim=True)
        save_array(dest / "text.npy", (text.half() if encoder == "lseg" else text.float()).cpu().numpy())
    write(dest / "classes.json", names)


def prepare_features(args, ds):
    """Return the text bank directory and a shared, lazy visual encoder for this dataset."""
    source = dataset_root(args, ds)
    default = DEFAULT_ENCODER[ds]
    encoder = args.encoder or default
    cache_path = Path(ds) if encoder == default else Path(encoder) / ds
    dest = args.output / "ins_sem" / "semantic" / "features" / cache_path
    dest.mkdir(parents=True, exist_ok=True)
    if not all((dest / name).is_file() for name in ("classes.json", "text.npy")):
        text_bank(source, dest, ds, encoder)

    extract = None

    def frame_feature(scene, filename):
        nonlocal extract
        relative = Path(scene) / (Path(filename).stem + ".npy")
        file = dest / relative
        if file.is_file():
            return np.load(file)
        if extract is None:
            checkpoint = args.lseg_checkpoint if encoder == "lseg" else args.openseg_model
            if not checkpoint.exists():
                raise FileNotFoundError(f"Missing {encoder} checkpoint: {checkpoint}")
            extract = lseg_extractor(checkpoint) if encoder == "lseg" else openseg_extractor(checkpoint)
        feature = extract(source / scene / "image" / filename)
        if args.keep_intermediates:
            file.parent.mkdir(parents=True, exist_ok=True)
            save_array(file, feature)
        return feature

    return dest, frame_feature

# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Fuse per-instance semantic votes and score them with each frame's GT vocabulary."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from ..benchmark_io import dataset_root, ins_sem_output, scenes, summary, write
from .semantic_features import prepare_features


def evidence(feature, mask, text, ids, selected):
    """Pool visual embeddings on the mask grid and return (class, confidence, area) per ID."""
    raw = torch.from_numpy(feature).cuda().permute(2, 0, 1)[None]
    aligned = (
        torch.cat(
            [
                F.interpolate(chunk.float(), size=mask.shape, mode="bilinear", align_corners=False)
                for chunk in raw.split(32, dim=1)
            ],
            dim=1,
        )[0]
        .permute(1, 2, 0)
        .contiguous()
    )
    labels, inv, areas = np.unique(mask, return_inverse=True, return_counts=True)
    pixels = aligned.reshape(-1, aligned.shape[-1])
    indices = torch.from_numpy(np.argsort(inv.ravel(), kind="stable")).cuda().split(areas.tolist())
    pooled = torch.stack([pixels.index_select(0, idx).mean(0) for idx in indices]).half()
    logits = (pooled.to(text.dtype) @ text.T).float()[:, selected]
    probs = logits.softmax(-1)
    probs -= probs.amin(dim=0)
    norm = (2 * probs / (probs.amax(dim=0) + 1e-9) - 1).clamp(0, 1)
    confidence, cls = norm.max(dim=-1)
    return dict(zip(labels, zip(ids[selected][cls.cpu().numpy()], confidence.tolist(), areas)))


def resolve(records):
    """Choose the class with the largest sum of confidence times mask area."""
    votes = {}
    for label, conf, area in records:
        weight, count, size = votes.get(label, (0.0, 0, 0))
        votes[label] = weight + conf * area, count + 1, size + area
    best = max(votes, key=lambda label: votes[label][:2])
    weight, _, area = votes[best]
    return (best, weight / area) if weight else records[0][:2]


def score(mask, gt, state, ids):
    """Accumulate IoU and peak-confidence localization hits over classes present in GT."""
    labels, indices = np.unique(mask, return_inverse=True)
    predictions = [resolve(state[i]) for i in labels]
    cls, conf = np.array(predictions).T
    cls = cls[indices].reshape(gt.shape)
    conf = conf.astype(np.float32)[indices].reshape(gt.shape)
    counts = np.zeros(3)
    for label in np.intersect1d(gt, ids):
        pred, target = cls == label, gt == label
        both = pred & target
        hit = both.any() and conf[both].max() == conf[pred].max()
        counts += [both.sum() / (pred | target).sum(), hit, 1]
    return counts


@torch.inference_mode()
def run(args):
    root = ins_sem_output(args, "semantic")
    if args.encoder:
        root = root / args.encoder
    scores = {}
    for ds in args.datasets:
        scene_frames = scenes(args, ds)
        mask_root = ins_sem_output(args, "instance") / ds
        for scene in scene_frames:
            masks = mask_root / scene
            if not (masks / "scene.json").is_file():
                raise FileNotFoundError(
                    f"Missing masks for {ds}/{scene}. Run instance with the same split, mode and output."
                )
        bank, frame_feature = prepare_features(args, ds)
        ids = np.array([int(k) for k in json.loads((bank / "classes.json").read_text())])
        text = torch.from_numpy(np.load(bank / "text.npy")).cuda()
        total = np.zeros(3)
        for scene, frames in scene_frames.items():
            masks = mask_root / scene
            metadata = json.loads((masks / "scene.json").read_text())
            if frames != metadata["frames"]:
                raise ValueError(f"Mask split differs for {scene}")
            counts = np.zeros(3)
            state, pending = {}, []
            for i, filename in enumerate(frames):
                stem = Path(filename).stem
                mask = np.load(masks / (stem + ".npy"))
                folder = "sem" if ds == "waymo" else "sem_top100"
                gt = np.load(dataset_root(args, ds) / scene / folder / ("sem_" + stem + ".npy"))
                gt = cv2.resize(gt.astype("int32"), mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
                selected = np.flatnonzero(np.isin(ids, np.unique(gt)))
                event = metadata["events"].get(str(i), {})
                # A cluster merge transfers the earlier votes to the surviving ID.
                if event:
                    previous, state = state, {}
                    for label, records in previous.items():
                        state.setdefault(event.get(str(label), label), []).extend(records)
                if not len(selected):
                    if args.keep_intermediates:
                        frame_feature(scene, filename)
                    continue
                feat = frame_feature(scene, filename)
                for label, record in evidence(feat, mask, text, ids, selected).items():
                    state.setdefault(label, []).append(record)
                del feat
                if args.mode == "online":
                    counts += score(mask, gt, state, ids)
                else:
                    pending.append((mask, gt))
            # Offline predictions use votes from the entire scene.
            for mask, gt in pending:
                counts += score(mask, gt, state, ids)
            write(root / ds / scene / "counts.json", counts.tolist())
            total += counts
        del frame_feature, text
        scores[ds] = dict(zip(("mIoU", "mAcc"), 100 * total[:2] / total[2]))
    summary(root, args, scores)

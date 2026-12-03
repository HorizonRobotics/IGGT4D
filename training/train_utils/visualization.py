# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Small, deterministic TensorBoard previews; never alter training RNG state."""

import numpy as np
import torch
from PIL import Image, ImageDraw
import torch.nn.functional as F

from iggt4d.utils.depth_visualization import visualize_depth


def instance_pca(features):
    """Use one PCA basis and color range for all displayed frames in a clip."""
    frames, channels, height, width = features.shape
    pixels = features.permute(0, 2, 3, 1).reshape(-1, channels).float()
    sample = pixels[::max(1, len(pixels) // 20_000)]
    center = sample.mean(0)
    centered = sample - center
    _, vectors = torch.linalg.eigh(centered.T @ centered / max(1, len(sample)))
    basis = vectors[:, -min(3, channels):]
    # Fix eigenvector sign so repeated previews do not flip colors arbitrarily.
    sign = basis.gather(0, basis.abs().argmax(0, keepdim=True)).sign()
    colors = (pixels - center) @ (basis * sign)
    low, high = torch.quantile(colors, torch.tensor([0.01, 0.99]), dim=0)
    colors = ((colors - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
    colors = F.pad(colors, (0, 3 - colors.shape[-1]))
    return colors.reshape(frames, height, width, 3).permute(0, 3, 1, 2)


@torch.no_grad()
def log_images(writer, batch, pred, step, settings):
    """Log the first sequence as rows of RGB, GT instances, PCA and predicted depth."""
    rgb = batch["images"][0].detach().float().cpu()
    mean = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    rgb = (rgb * std + mean).clamp(0, 1)
    height, width = rgb.shape[-2:]
    ratio = min(1.0, settings["max_image_size"] / max(height, width))
    size = (max(1, round(height * ratio)), max(1, round(width * ratio)))

    def resize(images, mode="bilinear"):
        return F.interpolate(images, size=size, mode=mode,
                             **({"align_corners": False} if mode == "bilinear" else {}))

    rgb = resize(rgb)
    labels = batch["ins_mask"][0].detach().cpu().long()
    valid = (labels > 0) & ~batch["ignore_mask"][0].detach().cpu()
    # Hash the full ID; reserve black exclusively for ignored pixels.
    hashed = (labels ^ (labels >> 16)) * 0x45D9F3B
    hashed = (hashed ^ (hashed >> 16)) * 0x45D9F3B
    hashed = hashed ^ (hashed >> 16)
    colors = torch.stack([32 + ((hashed >> shift) & 255) * 223 / 255
                          for shift in (0, 8, 16)], dim=1) / 255
    gt_instances = resize(colors * valid[:, None], mode="nearest")
    predicted_instances = torch.zeros_like(rgb)
    if "ins_feature" in pred:
        features = resize(pred["ins_feature"][0].detach().float().cpu())
        predicted_instances = instance_pca(features)

    depth = resize(pred["depth"][0].detach().float().cpu()[:, None])[:, 0]
    # Near depths are red and far depths blue; convert the renderer's BGR to RGB.
    depth_rgb = np.stack([visualize_depth(frame.numpy(), inverse=True)[..., ::-1] for frame in depth])
    # Assemble uint8 tiles directly, avoiding several full-size float collage copies.
    canvas = Image.new("RGB", (4 * size[1], len(rgb) * size[0] + 24))
    for frame in range(len(rgb)):
        for column, panel in enumerate((rgb, gt_instances, predicted_instances)):
            pixels = (panel[frame].clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            canvas.paste(Image.fromarray(pixels), (column * size[1], 24 + frame * size[0]))
        canvas.paste(Image.fromarray(depth_rgb[frame]), (3 * size[1], 24 + frame * size[0]))
    draw = ImageDraw.Draw(canvas)
    for column, title in enumerate(("RGB", "GT instances", "Instance PCA", "Predicted depth")):
        draw.text((column * size[1] + 4, 5), title, fill="white")
    writer.add_image("visualization/collage", np.asarray(canvas), step, dataformats="HWC")

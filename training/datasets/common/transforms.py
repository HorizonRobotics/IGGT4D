# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
# https://creativecommons.org/licenses/by-nc-sa/4.0/
# Adapted for IGGT4D training by Beijing Horizon Information Technology Co., Ltd. in 2026.
#
# --------------------------------------------------------
# DUST3R default transforms
# --------------------------------------------------------
import random

import torch
import torchvision.transforms.functional as F
from torchvision import transforms

from .augmentation import get_image_augmentation

ImgNorm = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def prepare_transform_for_sequence(transform):
    """Call before processing each multi-view sequence (for cojitter support)."""
    if hasattr(transform, "reset_for_sequence") and callable(
        transform.reset_for_sequence
    ):
        transform.reset_for_sequence()


# define the standard image transforms
ColorJitter = get_image_augmentation(to_tensor=True)


def _check_input(value, center=1, bound=(0, float("inf")), clip_first_on_zero=True):
    """Check and normalize jitter input (from CUT3R/dust3r)."""
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError("If single number, must be non-negative.")
        value = [center - float(value), center + float(value)]
        if clip_first_on_zero:
            value[0] = max(value[0], 0.0)
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        value = [float(value[0]), float(value[1])]
    else:
        raise TypeError("Should be single number or list/tuple of length 2.")
    if not bound[0] <= value[0] <= value[1] <= bound[1]:
        raise ValueError(f"Values should be between {bound}, got {value}.")
    if value[0] == value[1] == center:
        return None
    return tuple(value)


def make_vggt_sequence_augment(color_jitter, gray_scale=True, gau_blur=False):
    """
    Same augmentation for every frame in a sequence, matching VGGT
    ``composed_dataset.py`` when ``images = self.image_aug(images)``:
    one draw for RandomApply(ColorJitter, p), one for RandomGrayscale, one for
    RandomApply(GaussianBlur, p), then identical ops on each frame.
    """
    default = {
        "brightness": 0.5,
        "contrast": 0.5,
        "saturation": 0.5,
        "hue": 0.1,
        "p": 0.9,
    }
    cj = {**default, **(color_jitter or {})}
    p_color = float(cj.get("p", 0.9))
    apply_color = p_color > 0 and random.random() < p_color

    brightness = _check_input(cj.get("brightness", 0.5))
    contrast = _check_input(cj.get("contrast", 0.5))
    saturation = _check_input(cj.get("saturation", 0.5))
    hue = _check_input(
        cj.get("hue", 0.1), center=0, bound=(-0.5, 0.5), clip_first_on_zero=False
    )

    fn_idx = None
    brightness_factor = contrast_factor = saturation_factor = hue_factor = None
    if apply_color:
        fn_idx = torch.randperm(4)
        brightness_factor = (
            None
            if brightness is None
            else float(torch.empty(1).uniform_(brightness[0], brightness[1]))
        )
        contrast_factor = (
            None
            if contrast is None
            else float(torch.empty(1).uniform_(contrast[0], contrast[1]))
        )
        saturation_factor = (
            None
            if saturation is None
            else float(torch.empty(1).uniform_(saturation[0], saturation[1]))
        )
        hue_factor = (
            None if hue is None else float(torch.empty(1).uniform_(hue[0], hue[1]))
        )

    do_gray = bool(gray_scale) and random.random() < 0.05
    do_blur = bool(gau_blur) and random.random() < 0.07
    sigma = float(torch.empty(1).uniform_(0.1, 1.0)) if do_blur else None

    def _forward(img):
        if not isinstance(img, torch.Tensor):
            img = transforms.ToTensor()(img)
        if apply_color and fn_idx is not None:
            for fn_id in fn_idx:
                if fn_id == 0 and brightness_factor is not None:
                    img = F.adjust_brightness(img, brightness_factor)
                elif fn_id == 1 and contrast_factor is not None:
                    img = F.adjust_contrast(img, contrast_factor)
                elif fn_id == 2 and saturation_factor is not None:
                    img = F.adjust_saturation(img, saturation_factor)
                elif fn_id == 3 and hue_factor is not None:
                    img = F.adjust_hue(img, hue_factor)
        if do_gray:
            img = F.rgb_to_grayscale(img, num_output_channels=3)
        if do_blur:
            img = F.gaussian_blur(img, kernel_size=5, sigma=[sigma, sigma])
        return transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )(img)

    return _forward


class ColorJitterWithCojitter:
    """
    Same cojitter split as VGGT ``composed_dataset``: with prob (1 - cojitter_ratio)
    apply one sampled pipeline to all frames (color p + grayscale + optional blur);
    else per-frame ``get_image_augmentation`` (independent random each frame).

    If ``normalize_only=True``, skip all augmentation and only apply ``ImgNorm``
    (ToTensor + ImageNet mean/std), same as inference-style preprocessing.
    """

    def __init__(
        self,
        cojitter=True,
        cojitter_ratio=0.3,
        color_jitter=None,
        independent_color_jitter=None,
        gray_scale=True,
        gau_blur=False,
        normalize_only=False,
    ):
        self.normalize_only = normalize_only
        self.cojitter = cojitter
        self.cojitter_ratio = cojitter_ratio
        self.gray_scale = gray_scale
        self.gau_blur = gau_blur
        default = {
            "brightness": 0.5,
            "contrast": 0.5,
            "saturation": 0.5,
            "hue": 0.1,
            "p": 0.9,
        }
        self.color_jitter = {**default, **(color_jitter or {})}
        self.independent_color_jitter = {
            **self.color_jitter,
            **(independent_color_jitter or {}),
        }
        self._seq_transform = None
        self._use_same = False

    def reset_for_sequence(self):
        """Call at start of each sample (multi-view sequence)."""
        self._seq_transform = None
        if self.normalize_only:
            self._use_same = False
            return
        self._use_same = (
            self.cojitter
            and random.random() > self.cojitter_ratio
            and self.color_jitter.get("p", 0) > 0
        )

    def __call__(self, img):
        if self.normalize_only:
            return ImgNorm(img)
        if self.color_jitter.get("p", 0) <= 0:
            return ImgNorm(img)
        if self._seq_transform is not None:
            return self._seq_transform(img)
        if self._use_same:
            self._seq_transform = make_vggt_sequence_augment(
                self.color_jitter,
                gray_scale=self.gray_scale,
                gau_blur=self.gau_blur,
            )
            return self._seq_transform(img)
        # Per-frame jitter (different augmentation per view)
        aug = get_image_augmentation(
            color_jitter=self.independent_color_jitter,
            gray_scale=self.gray_scale,
            gau_blur=self.gau_blur,
            to_tensor=True,
        )
        return aug(img)

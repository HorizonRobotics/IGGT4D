# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Adapted for IGGT4D training by Beijing Horizon Information Technology Co., Ltd.
# Added optional tensor conversion and ImageNet normalization, updated color jitter
# handling, and set the Gaussian blur probability to 0.07.

from typing import Dict, Optional

from torchvision import transforms


def get_image_augmentation(
    color_jitter: Optional[Dict[str, float]] = None,
    gray_scale: bool = True,
    gau_blur: bool = False,
    to_tensor: bool = True,
) -> Optional[transforms.Compose]:
    """Create a composition of image augmentations (aligned with VGGT).

    Args:
        color_jitter: Dictionary containing color jitter parameters:
            - brightness: float (default: 0.5)
            - contrast: float (default: 0.5)
            - saturation: float (default: 0.5)
            - hue: float (default: 0.1)
            - p: probability of applying (default: 0.9)
            If None, uses VGGT-aligned defaults
        gray_scale: Whether to apply random grayscale (default: True, p=0.05)
        gau_blur: Whether to apply gaussian blur (default: False)

    Returns:
        A Compose object of transforms or None if no transforms are added
    """
    transform_list = []
    # Aligned with VGGT: brightness/contrast/saturation=0.5, hue=0.1, p=0.9
    default_jitter = {
        "brightness": 0.5,
        "contrast": 0.5,
        "saturation": 0.5,
        "hue": 0.1,
        "p": 0.9,
    }

    # Handle color jitter
    if color_jitter is not None:
        if not isinstance(color_jitter, dict):
            raise ValueError("color_jitter must be a dictionary or None")
        # Merge with defaults for missing keys
        effective_jitter = {**default_jitter, **color_jitter}
    else:
        effective_jitter = default_jitter

    # Add color jitter when p > 0 (VGGT always has it with p=0.9)
    if effective_jitter.get("p", 0) > 0:
        transform_list.append(
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=effective_jitter["brightness"],
                        contrast=effective_jitter["contrast"],
                        saturation=effective_jitter["saturation"],
                        hue=effective_jitter["hue"],
                    )
                ],
                p=effective_jitter["p"],
            )
        )

    if gray_scale:
        transform_list.append(transforms.RandomGrayscale(p=0.05))

    if gau_blur:
        transform_list.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.07
            )
        )

    if to_tensor:
        transform_list.append(transforms.ToTensor())
        transform_list.append(
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )

    return transforms.Compose(transform_list) if transform_list else None

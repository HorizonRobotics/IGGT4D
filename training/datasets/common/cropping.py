# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
# https://creativecommons.org/licenses/by-nc-sa/4.0/
# Adapted for IGGT4D training by Beijing Horizon Information Technology Co., Ltd. in 2026.
#
# --------------------------------------------------------
# croppping utilities
# --------------------------------------------------------
import cv2
import numpy as np
import PIL.Image


def colmap_to_opencv_intrinsics(K):
    """
    Modify camera intrinsics to follow a different convention.
    Coordinates of the center of the top-left pixels are by default:
    - (0.5, 0.5) in Colmap
    - (0,0) in OpenCV
    """
    K = K.copy()
    K[0, 2] -= 0.5
    K[1, 2] -= 0.5
    return K


def opencv_to_colmap_intrinsics(K):
    """
    Modify camera intrinsics to follow a different convention.
    Coordinates of the center of the top-left pixels are by default:
    - (0.5, 0.5) in Colmap
    - (0,0) in OpenCV
    """
    K = K.copy()
    K[0, 2] += 0.5
    K[1, 2] += 0.5
    return K


def resize_pil_cv2(img: PIL.Image.Image, size: tuple[int, int]) -> PIL.Image.Image:
    """
    Resize a PIL RGB image using OpenCV with the same policy as inference `InputProcessor`:
      - downsample: cv2.INTER_AREA
      - upsample:   cv2.INTER_CUBIC

    Args:
        img: PIL image (assumed RGB-like)
        size: (width, height)
    """
    target_w, target_h = int(size[0]), int(size[1])
    w, h = img.size
    if w == target_w and h == target_h:
        return img
    scale_w = target_w / float(w)
    scale_h = target_h / float(h)
    upscale = (scale_w > 1.0) or (scale_h > 1.0)
    interpolation = cv2.INTER_CUBIC if upscale else cv2.INTER_AREA
    arr = cv2.resize(np.asarray(img), (target_w, target_h), interpolation=interpolation)
    return PIL.Image.fromarray(arr)


class ImageList:
    """Convenience class to aply the same operation to a whole set of images."""

    def __init__(self, images):
        if not isinstance(images, (tuple, list, set)):
            images = [images]
        self.images = []
        for image in images:
            if not isinstance(image, PIL.Image.Image):
                image = PIL.Image.fromarray(image)
            self.images.append(image)

    def __len__(self):
        return len(self.images)

    def to_pil(self):
        return tuple(self.images) if len(self.images) > 1 else self.images[0]

    @property
    def size(self):
        sizes = [im.size for im in self.images]
        assert all(sizes[0] == s for s in sizes)
        return sizes[0]

    def resize(self, size):
        return ImageList([resize_pil_cv2(image, size) for image in self.images])

    def crop(self, *args, **kwargs):
        return ImageList(self._dispatch("crop", *args, **kwargs))

    def _dispatch(self, func, *args, **kwargs):
        return [getattr(im, func)(*args, **kwargs) for im in self.images]


def camera_matrix_of_crop(
    input_camera_matrix,
    input_resolution,
    output_resolution,
    scaling=1,
    offset_factor=0.5,
    offset=None,
):
    # Margins to offset the origin
    margins = np.asarray(input_resolution) * scaling - output_resolution
    assert np.all(margins >= 0.0)
    if offset is None:
        offset = offset_factor * margins

    # Generate new camera parameters
    output_camera_matrix_colmap = opencv_to_colmap_intrinsics(input_camera_matrix)
    output_camera_matrix_colmap[:2, :] *= scaling
    output_camera_matrix_colmap[:2, 2] -= offset
    output_camera_matrix = colmap_to_opencv_intrinsics(output_camera_matrix_colmap)

    return output_camera_matrix


def bbox_from_intrinsics_in_out(
    input_camera_matrix, output_camera_matrix, output_resolution
):
    out_width, out_height = output_resolution
    left, top = np.int32(
        np.round(input_camera_matrix[:2, 2] - output_camera_matrix[:2, 2])
    )
    crop_bbox = (left, top, left + out_width, top + out_height)
    return crop_bbox

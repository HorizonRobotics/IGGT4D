# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""IGGT4D adapter for the OpenSeg CLIP SavedModel serving signature."""

import logging


def openseg_extractor(model_dir):
    import tensorflow as tf

    devices = tf.config.get_visible_devices("GPU")
    if not devices:
        logging.getLogger(__name__).warning(
            "OpenSeg: TensorFlow has no visible GPU. Using CPU; semantic scores may differ "
            "from the GPU benchmark. Check CUDA_VISIBLE_DEVICES and the TensorFlow CUDA library path."
        )
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    model = tf.saved_model.load(str(model_dir), tags=["serve"])

    def extract(path):
        outputs = model.signatures["serving_default"](
            inp_image_bytes=tf.constant(path.read_bytes()), inp_text_emb=tf.zeros([1, 1, 768])
        )
        # Remove the padding introduced by the SavedModel input canvas.
        info = outputs["image_info"]
        h, w = (info[0, :2] * info[2, :2]).numpy().astype(int)
        return tf.cast(outputs["image_embedding_feat"][0, :h, :w], tf.float16).numpy()

    return extract

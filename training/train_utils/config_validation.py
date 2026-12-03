# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reject obsolete or misspelled configuration fields before model construction."""

FIELDS = {
    "": "output_dir experiment_name resume seed size initialization pretrained_checkpoint freeze_backbone_before_alternating gradient_checkpointing causal_mask mixed_precision stage_epochs gradient_accumulation_steps pose_probability first_frame_scale first_frame_quantile lr_geometry lr_instance weight_decay betas eps clip_norm warmup_ratio min_lr_factor loss logging checkpoint_interval datasets dataset_seed workers frames_per_batch batch_sampling resolutions aug_crop aug_focal augmentation",
    "stage_epochs": "geometry geometry_instance",
    "logging": "scalar_interval image_interval max_image_size",
    "batch_sampling": "single_clip_probability max_clips_per_batch",
    "loss": "depth ray point camera instance",
    "loss.depth": "weight l1_weight confidence_weight confidence_alpha gradient_weight valid_quantile",
    "loss.ray": "weight direction_weight origin_weight",
    "loss.point": "weight valid_quantile bad_sample_threshold",
    "loss.camera": "weight translation_weight rotation_weight focal_weight",
    "loss.instance": "weight intra_pull intra_push cross_pull cross_push min_pixels",
    "augmentation": "cojitter cojitter_ratio color_jitter independent_color_jitter gray_scale gau_blur normalize_only",
}
READER_FIELDS = "scene_slots index root max_open_scenes resolution frame_gap transform augmentation seed aug_crop aug_focal max_depth".split()
JITTER_FIELDS = "brightness contrast saturation hue p".split()


def check_fields(value, allowed, path):
    if not isinstance(value, dict):
        raise ValueError(f"{path or 'configuration'} must be a mapping")
    unknown = value.keys() - set(allowed)
    if unknown:
        raise ValueError(f"Unknown configuration fields: {[f'{path}.{k}'.lstrip('.') for k in sorted(unknown)]}")


def validate_config(cfg):
    frames = cfg["frames_per_batch"]
    if isinstance(frames, dict):
        if set(frames) != {"large", "giant"}:
            raise ValueError("frames_per_batch must contain large and giant")
        frames = list(frames.values())
    else:
        frames = [frames]
    if any(type(n) is not int or n < 2 for n in frames):
        raise ValueError("frames_per_batch must be an integer >= 2 for each model size")
    for path, names in FIELDS.items():
        value = cfg
        for part in path.split('.') if path else []:
            value = value[part]
        check_fields(value, names.split(), path)
    for name in ("intra_pull", "intra_push", "cross_pull", "cross_push"):
        check_fields(cfg["loss"]["instance"][name], ("weight", "margin"), f"loss.instance.{name}")
    for name in ("color_jitter", "independent_color_jitter"):
        check_fields(cfg["augmentation"][name], JITTER_FIELDS, f"augmentation.{name}")
    check_fields(cfg["datasets"], ("robotwin", "hoi4d", "re10k"), "datasets")
    for name, entry in cfg["datasets"].items():
        check_fields(entry, READER_FIELDS, f"datasets.{name}")
    if cfg["pretrained_checkpoint"] is not None and not isinstance(cfg["pretrained_checkpoint"], str):
        raise ValueError("pretrained_checkpoint must be a single checkpoint file path, not a model-size mapping")
    sampling = cfg["batch_sampling"]
    if not 0 <= sampling["single_clip_probability"] <= 1:
        raise ValueError("single_clip_probability must be in [0, 1]")
    if type(sampling["max_clips_per_batch"]) is not int or sampling["max_clips_per_batch"] < 2:
        raise ValueError("max_clips_per_batch must be an integer >= 2")

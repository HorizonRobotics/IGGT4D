# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Initialize and train the public IGGT4D architecture at DA3 Large or Giant scale."""

from collections import defaultdict
from pathlib import Path

from safetensors import safe_open

from iggt4d.cfg import create_object
from iggt4d.utils.model_loading import model_config


def make_model(size, *, gradient_checkpointing=True):
    config = model_config(size)
    config.net.use_gradient_checkpointing = gradient_checkpointing
    config.head.instance_output_dim = 8
    config.head.use_geo_prior = True
    config.head.use_gradient_checkpointing = gradient_checkpointing
    return create_object(config)


def load_initial_weights(model, path, source):
    """Load DA3 geometry or a complete IGGT4D, checking every destination tensor."""
    if source == "random":
        return dict(source=source, path=None, inherited={}, initialized=list(model.state_dict()),
                    missing=[], unused=[])
    if source not in {"da3", "iggt4d"}:
        raise ValueError(f"Unknown weight source: {source}")
    path = Path(path)
    source_names = {}
    targets = model.state_dict()
    inherited = {}
    ignored = []
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        for stored in checkpoint.keys():
            name = stored.removeprefix("model.")
            if source == "da3" and name.startswith("head."):
                name = "head.depth_ray." + name.removeprefix("head.")
            if source == "da3" and name.startswith(
                ("gs_head.", "gs_adapter.", "gaussian_param_head.")
            ):
                ignored.append(stored)
                continue
            if name not in targets or name in inherited:
                raise ValueError(f"Incompatible {source} tensor {stored} in {path}")
            shape = tuple(checkpoint.get_slice(stored).get_shape())
            if shape != tuple(targets[name].shape):
                raise ValueError(
                    f"Weight shape mismatch for {stored}: checkpoint {shape}, "
                    f"model {tuple(targets[name].shape)}. Check size and pretrained_checkpoint: {path}"
                )
            source_names[name] = stored
            inherited[name] = checkpoint.get_tensor(stored)

        # DA3 stores shared layer-normalization weights only once.
        aliases = defaultdict(list)
        for name, param in model.named_parameters(remove_duplicate=False):
            aliases[id(param)].append(name)
        for group in aliases.values():
            present = next((name for name in group if name in inherited), None)
            if present:
                for name in group:
                    if name not in inherited:
                        inherited[name] = inherited[present]
                        source_names[name] = source_names[present]

        missing = sorted(targets.keys() - inherited.keys())
        new = [
            name
            for name in missing
            if source == "da3" and name.startswith("head.instance.")
        ]
        required = sorted(set(missing) - set(new))
        if required:
            raise ValueError(
                f"Incompatible {source} weights at {path}. Missing {required}."
            )
        model.load_state_dict(inherited, strict=source == "iggt4d")
    return dict(
        source=source,
        path=str(path),
        inherited=source_names,
        initialized=new,
        missing=required,
        unused=ignored,
    )


def configure_stage(model, stage, *, freeze_backbone_before_alternating=True):
    if stage not in {"geometry", "geometry_instance"}:
        raise ValueError(f"Unknown training stage: {stage}")
    for name, param in model.named_parameters():
        instance = name.startswith("head.instance.")
        trainable = stage == "geometry_instance" or not instance
        param.requires_grad_(trainable)
    if freeze_backbone_before_alternating:
        vit = model.backbone.pretrained
        vit.patch_embed.requires_grad_(False)
        for name in ("cls_token", "pos_embed", "register_tokens", "mask_token"):
            token = getattr(vit, name, None)
            if token is not None:
                token.requires_grad_(False)
        for block in vit.blocks[: max(0, vit.alt_start)]:
            block.requires_grad_(False)

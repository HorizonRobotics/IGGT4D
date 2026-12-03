# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Epoch-boundary checkpoints with independent model and optimizer state."""

import os
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_model


def random_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
    )


def restore_random(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def save_epoch(
    folder, model, optimizer, scheduler, scaler, config, epoch, step, random_states, *,
    next_micro=0, instance_start_step=None,
):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (f"checkpoint-step-{step}" if next_micro else f"checkpoint-epoch-{epoch}")
    if dest.exists():
        raise FileExistsError(f"Checkpoint already exists at {dest}")
    stage = Path(tempfile.mkdtemp(prefix=f".epoch-{epoch}-", dir=folder))
    try:
        save_model(model, str(stage / "model.safetensors"))
        torch.save(
            dict(
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                config=config,
                epoch=epoch,
                global_step=step,
                instance_start_step=instance_start_step,
                next_micro=next_micro,
                random=random_states,
            ),
            stage / "training.pt",
        )
        os.rename(stage, dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return dest


def inherit_geometry_optimizer(optimizer, previous):
    """Preserve geometry AdamW moments when adding the instance parameter groups."""
    current = optimizer.state_dict()
    groups = {group["name"]: group for group in previous["param_groups"]}
    for group in current["param_groups"]:
        if group["name"].startswith("instance"):
            continue
        old = groups[group["name"]]
        if len(group["params"]) != len(old["params"]):
            raise ValueError(f"Geometry optimizer group changed: {group['name']}")
        for new_id, old_id in zip(group["params"], old["params"]):
            if old_id in previous["state"]:
                current["state"][new_id] = previous["state"][old_id]
    optimizer.load_state_dict(current)

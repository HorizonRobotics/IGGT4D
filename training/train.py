# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Train streaming geometry or geometry and instances on the InsScene4D release."""

import argparse
import json
import math
import os
import random
import re
import signal
import copy
import gc
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from iggt4d.utils.geometry import normalize_extrinsics
from .train_utils.config_validation import validate_config
from .train_utils.checkpoint import random_state, restore_random, save_epoch, inherit_geometry_optimizer
from .datasets import build_training_dataset, collate_sequences, select_datasets
from .train_utils.losses import geometry_loss, geometry_targets, instance_loss
from .train_utils.model import configure_stage, load_initial_weights, make_model
from .train_utils.visualization import log_images


CONFIGS = Path(__file__).with_name("configs")


class ConfigLoader(yaml.SafeLoader):
    """Accept familiar scientific notation such as 1e-5 as a YAML float."""


ConfigLoader.add_implicit_resolver("tag:yaml.org,2002:float",
    re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][+-]?[0-9]+$"),
    list("-+0123456789."))


def merge_config(base, values):
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_config(base[key], value)
        else:
            base[key] = value
    return base


def config_from_args(path, overrides):
    path = Path(path)
    cfg = yaml.load((CONFIGS / "train.yaml").read_text(), Loader=ConfigLoader)
    supplied = yaml.load(path.read_text(), Loader=ConfigLoader) or {}
    dataset_overrides = []
    for item in overrides:
        key, value = item.split("=", 1)
        if key.startswith("datasets."):
            dataset_overrides.append((key.split(".")[1:], yaml.load(value, Loader=ConfigLoader)))
            continue
        node = supplied
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.load(value, Loader=ConfigLoader)
    data_path = Path(supplied.get("dataset_config", cfg["dataset_config"]))
    if not data_path.is_absolute():
        data_path = path.parent / data_path
    data = yaml.load(data_path.read_text(), Loader=ConfigLoader)
    # Dataset entries are a recipe, not a recursive patch: omitted datasets stay disabled.
    datasets = supplied.pop("datasets", data["datasets"])
    allowed = cfg.keys() | data.keys()
    unknown = supplied.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown configuration fields {sorted(unknown)}")
    cfg = merge_config(data | cfg, supplied)
    cfg["datasets"] = datasets
    for parts, value in dataset_overrides:
        node = cfg["datasets"]
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    cfg.pop("dataset_config")
    validate_config(cfg)
    if cfg["size"] not in ("large", "giant"):
        raise ValueError(f"Unsupported model size: {cfg['size']}")
    if isinstance(cfg["frames_per_batch"], dict):
        cfg["frames_per_batch"] = cfg["frames_per_batch"][cfg["size"]]
    if set(cfg["stage_epochs"]) != {"geometry", "geometry_instance"}:
        raise ValueError("stage_epochs must contain only geometry and geometry_instance")
    if any(type(n) is not int or n < 1 for n in cfg["stage_epochs"].values()):
        raise ValueError("Both stages need a positive integer epoch count")
    if cfg["mixed_precision"] not in ("bf16", "fp16", "fp32"):
        raise ValueError("mixed_precision must be bf16, fp16 or fp32")
    if not 0 <= cfg["warmup_ratio"] < 1:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if cfg["gradient_accumulation_steps"] < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    if cfg["logging"]["scalar_interval"] < 1 or cfg["logging"]["image_interval"] < 0:
        raise ValueError("Invalid logging intervals")
    if cfg["logging"]["max_image_size"] < 1:
        raise ValueError("Image limits must be positive")
    if cfg["checkpoint_interval"] < 0:
        raise ValueError("checkpoint_interval cannot be negative")
    cfg.setdefault("stage", "geometry")
    cfg.setdefault("epochs", cfg["stage_epochs"].get(cfg["stage"], 1))
    return cfg


def build_optimizer(model, cfg):
    groups = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            group = (
                "instance" if name.startswith("head.instance.") else name.split(".")[0]
            )
            # beta learns the ray contribution without AdamW weight decay.
            if group == "instance" and name.endswith(".beta"):
                group = "instance_beta"
            groups.setdefault(group, []).append(param)
    settings = [
        dict(
            params=params,
            name=name,
            weight_decay=0.0 if name == "instance_beta" else cfg["weight_decay"],
            lr=cfg["lr_instance"]
            if name.startswith("instance")
            else cfg["lr_geometry"],
        )
        for name, params in groups.items()
    ]
    return torch.optim.AdamW(
        settings,
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
        weight_decay=cfg["weight_decay"],
        foreach=False,
    )


def optimizer_step(model, optimizer, scaler, scheduler, clip_norm):
    """Skip overflowing FP16 updates without advancing the learning-rate schedule."""
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), clip_norm, error_if_nonfinite=not scaler.is_enabled()
    )
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    updated = scaler.get_scale() >= previous_scale
    if updated:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return norm, updated


def scheduler_for(optimizer, cfg, steps_per_epoch, *, step=0, instance_start_step=None):
    """Schedule geometry over both stages and instances from their first update."""
    def factor(step, total):
        warmup = math.ceil(total * cfg["warmup_ratio"])
        if step < warmup:
            return max(0, step) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return (
            cfg["min_lr_factor"]
            + (1 - cfg["min_lr_factor"]) * (1 + math.cos(math.pi * progress)) / 2
        )

    total = steps_per_epoch * sum(cfg["stage_epochs"].values())
    instance_total = steps_per_epoch * cfg["stage_epochs"]["geometry_instance"]
    factors = []
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
        if group["name"].startswith("instance"):
            if instance_start_step is None:
                raise ValueError("Instance scheduling requires its start step")
            factors.append(lambda n: factor(n - instance_start_step, instance_total))
        else:
            factors.append(lambda n: factor(n, total))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factors, last_epoch=step - 1)


def training_loss(model, batch, cfg, *, return_predictions=False):
    stage = cfg["stage"]
    if stage not in {"geometry", "geometry_instance"}:
        raise ValueError(f"Unknown training stage: {stage}")
    pose_input = (
        normalize_extrinsics(batch["extrinsic"])
        if torch.rand(()).item() < cfg["pose_probability"]
        else None
    )
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        cfg["mixed_precision"]
    ]
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        pred = model(
            batch["images"],
            extrinsics=pose_input,
            intrinsics=batch["intrinsic"],
            causal_mask=cfg["causal_mask"],
            run_instance=stage != "geometry",
            run_camera_head=True,
            cluster_instances=False,
        )
    target = geometry_targets(
        batch, cfg["first_frame_scale"], cfg["first_frame_quantile"]
    )
    terms, good = geometry_loss(
        pred,
        target,
        config=cfg["loss"],
    )
    if stage != "geometry":
        ins_cfg = cfg["loss"]["instance"]
        keys = ("intra_pull", "intra_push", "cross_pull", "cross_push")
        ins = instance_loss(
            pred["ins_feature"],
            batch,
            margins=[ins_cfg[k]["margin"] for k in keys],
            weights=[ins_cfg[k]["weight"] for k in keys],
            min_pixels=ins_cfg["min_pixels"],
            sample_weights=good,
        )
        terms.update({k: v * ins_cfg["weight"] for k, v in ins.items()})
    result = (sum(terms.values()), terms)
    return (*result, pred) if return_predictions else result


def load_training_state(path):
    state = torch.load(path / "training.pt", map_location="cpu", weights_only=False)
    if "instance_start_step" not in state:
        raise ValueError("This checkpoint uses the old per-stage schedule. Resume it with its original training code.")
    return state


def run_stage(args):
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", 0)))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    cfg = copy.deepcopy(args.stage_config)
    cli_indices = {
        name: str(path) for name in cfg["datasets"]
        if (path := getattr(args, f"{name}_index", None)) is not None
    }
    cfg["datasets"] = select_datasets(cfg["datasets"], root=args.root, indices=cli_indices)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    out = args.output / cfg["stage"]
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    # A new run cannot mix its events with a failed attempt or another experiment.
    tb_dir = args.output / "tensorboard"
    if not args.resume and (
        next(out.glob("checkpoint-epoch-*"), None)
        or (args.stage_checkpoint is None and next(tb_dir.glob("events.*"), None))
    ):
        raise FileExistsError(
            f"Existing training run at {out}. Choose a fresh output or pass --resume."
        )
    source = args.source or cfg["initialization"]
    weights = args.pretrained_checkpoint or cfg["pretrained_checkpoint"]
    if args.resume:
        weights, source = args.resume / "model.safetensors", "iggt4d"
    if source != "random" and (not weights or not Path(weights).is_file()):
        raise FileNotFoundError(f"Set pretrained_checkpoint for {cfg['size']} {source} initialization: {weights}")
    if source == "random":
        cfg["freeze_backbone_before_alternating"] = False
        weights = None
    saved = load_training_state(args.resume) if args.resume else None
    transition = load_training_state(args.stage_checkpoint) if args.stage_checkpoint else None
    if saved:
        resume_config = saved["config"]
        if resume_config.get("initialization") == "random":
            cfg["freeze_backbone_before_alternating"] = False
    cfg["initialization"], cfg["pretrained_checkpoint"] = source, str(weights) if weights else None
    model = make_model(
        cfg["size"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
    )
    model.head.training_instance_dtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[cfg["mixed_precision"]]
    report = load_initial_weights(model, weights, source)
    if rank == 0:
        (
            out / ("resume-weights.json" if args.resume else "initial-weights.json")
        ).write_text(json.dumps(report, indent=2))
        print(
            f"Loaded {len(report['inherited'])} tensors from {weights}, initialized {len(report['initialized'])}",
            flush=True,
        )
    configure_stage(model, cfg["stage"], freeze_backbone_before_alternating=cfg["freeze_backbone_before_alternating"])
    net = model.cuda().train()
    wrapped = (
        DistributedDataParallel(
            net, device_ids=[torch.cuda.current_device()], find_unused_parameters=True
        )
        if world > 1
        else net
    )
    if saved:
        for key in ("initialization", "pretrained_checkpoint"):
            cfg[key] = saved["config"][key]
    data = build_training_dataset(
        datasets=cfg["datasets"],
        resolution=[tuple(x) for x in cfg["resolutions"]],
        seed=cfg["dataset_seed"],
        aug_crop=cfg["aug_crop"],
        aug_focal=cfg["aug_focal"],
        augmentation=cfg["augmentation"],
    )
    sampler = data.make_sampler(cfg["frames_per_batch"], world, **cfg["batch_sampling"])
    accum = cfg["gradient_accumulation_steps"]
    local_batches = len(sampler) // world
    if accum < 1 or local_batches < 1:
        raise ValueError(
            "An epoch must have at least one batch and one accumulation step"
        )
    steps_per_epoch = math.ceil(local_batches / accum)
    optimizer = build_optimizer(net, cfg)
    global_step = (saved or transition or {}).get("global_step", 0)
    instance_start_step = saved["instance_start_step"] if saved else (global_step if transition else None)
    if transition:
        inherit_geometry_optimizer(optimizer, transition["optimizer"])
    scheduler = scheduler_for(optimizer, cfg, steps_per_epoch, step=global_step,
                              instance_start_step=instance_start_step)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["mixed_precision"] == "fp16")
    start_epoch, start_micro = 0, 0
    if transition:
        scaler.load_state_dict(transition["scaler"])
        restore_random(transition["random"][rank])
        del transition
    if args.resume:
        # Logging/output paths may change, but training semantics and world size must match.
        runtime_keys = {"output_dir", "experiment_name", "resume", "logging", "checkpoint_interval"}
        original = {k: v for k, v in saved["config"].items() if k not in runtime_keys}
        current = {k: v for k, v in cfg.items() if k not in runtime_keys}
        if original != current or len(saved["random"]) != world:
            changed = [k for k in original.keys() | current.keys() if original.get(k) != current.get(k)]
            raise ValueError(f"Resume requires matching training settings and world size; changed: {changed}")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch, global_step = saved["epoch"], saved["global_step"]
        start_micro = saved.get("next_micro", 0)
        restore_random(saved["random"][rank])
    if rank == 0:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        metrics_log = (out / "metrics.jsonl").open("a", encoding="utf-8", buffering=1)
        writer = SummaryWriter(
            str(tb_dir),
            purge_step=global_step + 1 if args.resume else None,
        )
    interrupted = False
    stop_requested = [False]
    previous_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[sig] = signal.signal(sig, lambda *_: stop_requested.__setitem__(0, True))
    last_checkpoint = args.resume

    def checkpoint_at(epoch, next_micro=0):
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, random_state())
        else:
            states[0] = random_state()
        dest = out / (f"checkpoint-step-{global_step}" if next_micro else f"checkpoint-epoch-{epoch}")
        if rank == 0:
            writer.flush()
            save_epoch(out, net, optimizer, scheduler, scaler, cfg, epoch, global_step, states,
                       next_micro=next_micro, instance_start_step=instance_start_step)
            tqdm.write(f"Saved {dest}")
        if world > 1:
            dist.barrier()
        return dest

    for epoch in range(start_epoch, cfg["epochs"]):
        data.set_epoch(epoch)
        sampler.set_epoch(epoch)
        local = islice(iter(sampler), rank, world * local_batches, world)
        loader = DataLoader(
            data,
            batch_size=None,
            sampler=local,
            num_workers=cfg["workers"],
            collate_fn=collate_sequences,
            pin_memory=True,
            generator=torch.Generator().manual_seed(seed + epoch * world + rank),
        )
        optimizer.zero_grad(set_to_none=True)
        summary = {}
        batch_ids = []
        iterator = iter(loader)
        if epoch == start_epoch and start_micro:
            # Replay data loading only. Restore the training RNG afterwards, so pose injection
            # and dropout resume from the exact optimizer boundary saved in the checkpoint.
            for _ in range(start_micro):
                next(iterator)
            restore_random(saved["random"][rank])
        else:
            start_micro = 0
        # Count optimizer updates, not microbatches; resume starts at the saved boundary.
        with tqdm(total=steps_per_epoch, initial=start_micro // accum,
                  desc=f"{cfg['stage']} | epoch {epoch + 1}/{cfg['epochs']}",
                  unit="step", dynamic_ncols=True, disable=rank != 0) as progress:
            for micro, cpu in enumerate(iterator, start=start_micro):
                batch_ids.append(
                    dict(
                        dataset=cpu["dataset"],
                        scene=cpu["scene_name"],
                        frames=[x.tolist() for x in cpu["sampling_id"]],
                    )
                )
                batch = {
                    k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in cpu.items()
                }
                image_interval = cfg["logging"]["image_interval"]
                log_image = rank == 0 and image_interval > 0 and (global_step + 1) % image_interval == 0
                update_boundary = (micro + 1) % accum == 0 or micro + 1 == local_batches
                # Synchronize only the final microbatch, including a partial final window.
                context = wrapped.no_sync() if world > 1 and not update_boundary else nullcontext()
                with context:
                    result = training_loss(wrapped, batch, cfg, return_predictions=log_image)
                    loss, terms = result[:2]
                    predictions = result[2] if log_image else None
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Non-finite loss at epoch {epoch + 1}, batch {micro + 1}"
                        )
                    window = min(accum, local_batches - (micro // accum) * accum)
                    scaler.scale(loss / window).backward()
                for k, val in dict(terms, total=loss).items():
                    summary[k] = summary.get(k, 0.0) + val.detach() / window
                if (micro + 1) % accum and micro + 1 != local_batches:
                    continue
                # Geometry groups share one schedule; instance and beta share the other.
                rates = {
                    "lr/instance" if group["name"].startswith("instance") else "lr/geometry": group["lr"]
                    for group in optimizer.param_groups
                }
                norm, updated = optimizer_step(net, optimizer, scaler, scheduler, cfg["clip_norm"])
                global_step += int(updated)
                if world > 1:
                    for val in summary.values():
                        dist.all_reduce(val, op=dist.ReduceOp.AVG)
                if updated and rank == 0 and global_step % cfg["logging"]["scalar_interval"] == 0:
                    metrics = {k: v.item() for k, v in summary.items()}
                    metrics["geometry/total"] = sum(v for k, v in metrics.items() if k.startswith("geometry/"))
                    # Display weighted module sums only; training_loss already sums the leaf terms.
                    metrics.update({
                        f"geometry/{module}_total": sum(
                            value for key, value in metrics.items()
                            if key == f"geometry/{module}" or key.startswith(f"geometry/{module}_")
                        )
                        for module in ("depth", "ray", "point", "camera")
                    })
                    if cfg["stage"] == "geometry_instance":
                        metrics["instance/total"] = sum(v for k, v in metrics.items() if k.startswith("instance/"))
                    else:
                        metrics = {k: v for k, v in metrics.items() if not k.startswith("instance/")}
                    for key, val in dict(
                        metrics, **rates, grad_norm=norm.item(),
                        epoch=epoch + 1 + (cfg["stage_epochs"]["geometry"] if cfg["stage"] == "geometry_instance" else 0),
                    ).items():
                        writer.add_scalar(key, val, global_step)
                    print(
                        json.dumps(
                            dict(
                                stage=cfg["stage"],
                                epoch=epoch + 1,
                                step=global_step,
                                batches=batch_ids,
                                loss=metrics,
                                lr=rates,
                                grad_norm=norm.item(),
                                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                            )
                        ),
                        file=metrics_log,
                        flush=True,
                    )
                    progress.set_postfix(
                        loss=f"{metrics['total']:.4f}", geo=f"{metrics['geometry/total']:.4f}",
                        **({"ins": f"{metrics['instance/total']:.4f}"} if "instance/total" in metrics else {}),
                        lr_geo=f"{rates['lr/geometry']:.2e}",
                        **({"lr_ins": f"{rates['lr/instance']:.2e}"} if "lr/instance" in rates else {}),
                        refresh=False,
                    )
                progress.update(1)
                if log_image and updated:
                    log_images(writer, batch, predictions, global_step, cfg["logging"])
                del predictions, result
                summary, batch_ids = {}, []
                stop = torch.tensor(int(stop_requested[0]), device="cuda")
                if world > 1:
                    dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                interrupted = bool(stop.item())
                every = cfg["checkpoint_interval"]
                if micro + 1 < local_batches and (interrupted or (updated and every and global_step % every == 0)):
                    last_checkpoint = checkpoint_at(epoch, micro + 1)
                if interrupted:
                    break
        if not interrupted or micro + 1 == local_batches:
            last_checkpoint = checkpoint_at(epoch + 1)
        start_micro = 0
        if interrupted:
            break
    for sig, handler in previous_handlers.items():
        signal.signal(sig, handler)
    if rank == 0:
        writer.close()
        metrics_log.close()
    complete = not interrupted
    return last_checkpoint, complete


def run(args):
    """One invocation runs geometry then geometry_instance; resume knows which stage to continue."""
    try:
        cfg = config_from_args(args.config, args.set)
        args.output = args.output or Path(cfg["output_dir"]) / cfg["experiment_name"]
        args.resume = args.resume or (Path(cfg["resume"]) if cfg["resume"] else None)
        stages = ("geometry", "geometry_instance")
        args.stage_checkpoint = None
        resume_stage = None
        if args.resume:
            state = load_training_state(args.resume)
            resume_stage = state["config"]["stage"]
            cfg["freeze_backbone_before_alternating"] = state["config"]["freeze_backbone_before_alternating"]
            cfg["initialization"] = state["config"]["initialization"]
            if resume_stage not in stages:
                raise ValueError("Only geometry and geometry_instance checkpoints belong to this training pipeline")
            del state
        if not args.resume and (args.source or cfg["initialization"]) == "random":
            cfg["freeze_backbone_before_alternating"] = False
        for stage in stages[stages.index(resume_stage) if resume_stage else 0:]:
            args.stage_config = copy.deepcopy(cfg)
            args.stage_config.update(stage=stage, epochs=cfg["stage_epochs"][stage])
            checkpoint, complete = run_stage(args)
            if not complete:
                print(f"Training paused; resume from {checkpoint}", flush=True)
                return
            if stage == "geometry":
                args.stage_checkpoint = checkpoint
                args.pretrained_checkpoint, args.source = checkpoint / "model.safetensors", "iggt4d"
                args.resume = None
                # A randomly initialized backbone must remain trainable in stage two.
                if args.stage_config["initialization"] == "random":
                    cfg["freeze_backbone_before_alternating"] = False
            gc.collect()
            torch.cuda.empty_cache()
        print(f"Both stages completed: {args.output}", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="Release root for the default three-dataset mixture")
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=CONFIGS / "train.yaml")
    config_args, _ = config_parser.parse_known_args()
    for name in config_from_args(config_args.config, [])["datasets"]:
        parser.add_argument(f"--{name}-index", type=Path, help=f"Path to the {name} training index")
    parser.add_argument("--output", type=Path, help="Override output_dir/experiment_name")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--pretrained-checkpoint", type=Path)
    init.add_argument(
        "--resume", type=Path, help="Epoch or optimizer-step checkpoint directory"
    )
    parser.add_argument("--source", choices=("random", "da3", "iggt4d"))
    parser.add_argument("--set", action="append", default=[], metavar="KEY=YAML_VALUE")
    run(parser.parse_args())

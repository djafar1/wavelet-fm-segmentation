"""Shared single-device training, native-grid evaluation and measured execution."""
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from config import experiment_settings, external_output, relocate_config, require_inputs, require_intensity, saved_config
from data import ManifestDataset, collate_samples, load_image, prepare_sample, restore_logits
from metrics import (FOREGROUND_METRICS, FOREGROUND_SUPPORT, METRIC_CONVENTIONS, METRIC_SCHEMA_VERSION,
                     aggregate_case_metrics, boundary_loss, logits_to_labels, per_case_metrics, segmentation_loss)
from models.backbone import Backbone
from models.distillation import feature_cosine_loss, feature_hf_loss
from models import build_segmenter


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class TrainingProgress:
    """Atomic progress from completed work in the training thread, never a timer."""

    def __init__(self, run, source_sha256, enabled=False):
        self.path = Path(run) / "progress.json"
        self.enabled = enabled
        self.source = source_sha256
        self.last_write = -math.inf
        self.recent = []

    def update(self, stage, epoch, step, batch=0, force=True):
        now = time.time()
        if not self.enabled or (not force and now - self.last_write < 60):
            return
        value = dict(format_version=1, stage=stage, time_unix=now,
                     utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
                     pid=os.getpid(), epoch=epoch, step=step, batch=batch,
                     recent_epoch_seconds=self.recent[-20:], run_source_sha256=self.source)
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.path)
        self.last_write = now


def setup(config, device_override=None):
    settings = config["training"]
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This runner supports one device per run; schedule independent runs per GPU")
    torch.set_num_threads(settings["cpu_threads"])
    if settings["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings["seed"])
    torch.use_deterministic_algorithms(settings["deterministic"])
    device = device_override or settings["device"]
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("Invalid execution device")
    device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device == "cuda" and settings["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 requested but unsupported on this GPU; select fp16 or fp32")
    return torch.device(device)


def autocast(config, device):
    precision = config["training"]["precision"]
    if device.type == "cpu" or precision == "fp32":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


def runtime_source_sha256():
    source = Path(__file__).parent
    fingerprint = hashlib.sha256()
    for path in sorted([*source.glob("*.py"), *source.glob("models/*.py"), *source.glob("third_party/**/*.py")]):
        fingerprint.update(path.relative_to(source).as_posix().encode())
        fingerprint.update(path.read_bytes())
    return fingerprint.hexdigest()


def runtime_metadata(device):
    source = Path(__file__).parent
    def git(*args):
        result = subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    packages = {}
    for name in ("torch", "torchvision", "timm", "peft", "transformers", "numpy", "Pillow", "PyYAML"):
        packages[name] = importlib.metadata.version(name)
    hardware = dict(platform=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                    device=str(device), cpu_threads=torch.get_num_threads())
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        hardware.update(gpu=properties.name, cuda=torch.version.cuda,
                        capability=list(torch.cuda.get_device_capability(device)), total_memory=properties.total_memory)
    return dict(git_revision=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")),
                runtime_source_sha256=runtime_source_sha256(),
                packages=packages, python=platform.python_version(), hardware=hardware)


def dataset(config, split, training=False):
    settings = config["data"]
    distillation = config.get("distillation") or {"enabled": False}
    extra = {}
    if training and distillation["enabled"]:
        if not distillation["cache_manifest"] or not distillation["cache_binding"]:
            raise ValueError("Distillation TRAIN requires an admitted immutable teacher cache binding")
        extra = dict(teacher_cache_manifest=distillation["cache_manifest"],
                     teacher_cache_binding=distillation["cache_binding"])
    return ManifestDataset(settings["root"], settings["manifest"], split, config["working_size"],
                           config["task"], config["image_channels"],
                           normalization={"scale": settings["scale"], "offset": settings["offset"]},
                           augment=settings["augment"] if training else None, training=training,
                           augmentation_seed=config["training"]["seed"] if training else None,
                           input_convention=settings["input_convention"], **extra)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def loader(config, samples, training=False, epoch=0, batch_size=None):
    generator = torch.Generator().manual_seed(config["training"]["seed"] + epoch)
    return DataLoader(samples, batch_size=batch_size or config["training"]["batch_size"], shuffle=training,
                      num_workers=config["data"]["workers"], collate_fn=collate_samples,
                      generator=generator, worker_init_fn=seed_worker, persistent_workers=False)


def optimizer_for(model, config):
    groups = []
    for name in ("backbone", "lf_projection", "detail_encoder", "fusion", "decoder"):
        module = getattr(model, name)
        parameters = [p for p in module.parameters() if p.requires_grad] if module is not None else []
        if name == "detail_encoder" and getattr(model, "detail_readout", None) is not None:
            parameters += [p for p in model.detail_readout.parameters() if p.requires_grad]
        if name == "decoder" and getattr(model, "distillation_head", None) is not None:
            parameters += [p for p in model.distillation_head.parameters() if p.requires_grad]
        if parameters:
            group = dict(params=parameters, name=name)
            if config["training"]["component_lrs"][name] is not None:
                group["lr"] = config["training"]["component_lrs"][name]
            groups.append(group)
    included = {id(p) for group in groups for p in group["params"]}
    intended = {id(p) for p in model.parameters() if p.requires_grad}
    if not groups or included != intended or len(included) != sum(len(group["params"]) for group in groups):
        raise ValueError("Optimizer groups must cover exactly all intended trainable parameters")
    return torch.optim.AdamW(groups, lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])


def scheduler_for(optimizer, config):
    settings = config["training"]
    epochs, warmup = settings["epochs"], settings["warmup_epochs"]
    if not warmup and all(value is None for value in settings["component_lrs"].values()):
        # Keep the legacy absolute eta_min and epoch indexing unchanged.
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=settings["min_lr"])
    floor = settings["min_lr"] / settings["lr"]

    def factor(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup + int(warmup > 0)) / (epochs - warmup)
        return floor + (1 - floor) * (1 + math.cos(math.pi * min(progress, 1))) / 2

    # Every group's floor is its own initial LR times the common floor factor.
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def validation_due(epoch, config):
    settings = config["training"]
    return epoch == 0 or (epoch + 1) % settings["validation_every"] == 0 or epoch + 1 == settings["epochs"]


def rng_state():
    numpy_state = np.random.get_state()
    return dict(python=random.getstate(), numpy=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), *value[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA resume RNG state cannot be restored on CPU")
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, model, config, optimizer, scheduler, scaler, epoch, step, best, splits,
                    presentations=None, source_sha256=None, epoch_record=None):
    checkpoint = dict(format_version=3, config=config, model=model.state_dict(),
                      model_metadata=model.metadata(), optimizer=optimizer.state_dict(),
                      scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                      step=step, image_presentations=presentations, best=best, rng=rng_state(), splits=splits,
                      runtime_source_sha256=source_sha256 or runtime_source_sha256())
    if config.get("head", "legacy") == "segdino_v2" and epoch_record is not None:
        checkpoint["epoch_record"] = dict(epoch_record)
    temporary = Path(path).with_suffix(".tmp")
    if config.get("head", "legacy") == "segdino_v2":
        with temporary.open("wb") as stream:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        torch.save(checkpoint, temporary)
    temporary.replace(path)


def checkpoint_state(path):
    """Load a full experiment, never a partially compatible base checkpoint."""
    state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format_version") not in (1, 2, 3):
        raise ValueError("Unsupported run checkpoint format")
    required = {"config", "model", "model_metadata", "optimizer", "scheduler", "scaler",
                "epoch", "step", "best", "rng", "splits"}
    if required - state.keys():
        raise ValueError(f"Incomplete experiment checkpoint: {sorted(required - state.keys())}")
    if state["format_version"] == 3 and {"runtime_source_sha256", "image_presentations"} - state.keys():
        raise ValueError("Incomplete format-3 experiment identity or presentation count")
    state["config"] = saved_config(state["config"], legacy=state["format_version"] == 1)
    return state


def read_checkpoint(path, model, config=None, state=None):
    state = checkpoint_state(path) if state is None else state
    # HF28 deliberately retains many HF14 tensor shapes. Configuration and
    # explicit model metadata must both identify the new forward topology;
    # matching tensor names alone cannot establish checkpoint compatibility.
    current_metadata = model.metadata()
    if any(x.get("study_version") in {"mostafa_direct_hf_ag_v1", "mostafa_direct_hf_ag_frozen_v1"} for x in
           (current_metadata, state["model_metadata"], state["config"])):
        for key in ("study_version", "architecture_id", "normalization_policy", "hf_input_policy"):
            if current_metadata.get(key) is None or any(
                    x.get(key) != current_metadata[key] for x in (state["model_metadata"], state["config"])):
                raise ValueError("Direct HF A-G checkpoint identity mismatch: " + key)
        if state.get("format_version") != 3 or state.get("runtime_source_sha256") != runtime_source_sha256():
            raise ValueError("Direct HF A-G requires exact runtime source and full state")
    if any(x.get("study_version") == "fgrf28_multiscale_v1" for x in
           (current_metadata, state["model_metadata"], state["config"])):
        for key in ("study_version", "architecture_id", "normalization_policy"):
            if any(x.get(key) != current_metadata.get(key) for x in (state["model_metadata"], state["config"])):
                raise ValueError("Multiscale checkpoint identity mismatch: " + key)
        if state.get("runtime_source_sha256") != runtime_source_sha256():
            raise ValueError("Multiscale checkpoint requires exact runtime source")
    centered = "mostafa_hf_centered_v1"
    identities = (current_metadata, state["model_metadata"], state["config"])
    if any(value.get("study_version") == centered or value.get("hf_input_policy") == "centered_raw_over4_v1" for value in identities):
        if current_metadata.get("study_version") != centered:
            raise ValueError("Centered HF checkpoints require the explicit centered constructor")
        for name in ("study_version", "architecture_id", "normalization_policy", "hf_input_policy"):
            expected_identity = current_metadata.get(name)
            if expected_identity is None or any(value.get(name) != expected_identity for value in identities[1:]):
                raise ValueError(f"Centered HF checkpoint {name} differs from its explicit model")
        if state.get("format_version") != 3 or state.get("runtime_source_sha256") != runtime_source_sha256():
            raise ValueError("Centered HF checkpoints require the same runtime source identity")
    if "mostafa_hf28_v1" in (current_metadata.get("study_version"),
                             state["model_metadata"].get("study_version"),
                             state["config"].get("study_version")):
        if current_metadata.get("study_version") != "mostafa_hf28_v1":
            raise ValueError("HF28 checkpoints require the explicit HF28 model constructor")
        for name in ("study_version", "architecture_id", "normalization_policy"):
            expected_identity = current_metadata[name]
            if (state["model_metadata"].get(name) != expected_identity
                    or state["config"].get(name) != expected_identity):
                raise ValueError(f"HF28 checkpoint {name} differs from the explicit saved architecture")
    expected = model.backbone.metadata()
    saved = state["model_metadata"]["backbone"]
    if model.metadata().get("head", "legacy") != state["config"].get("head", "legacy"):
        raise ValueError("Head version differs from the saved run")
    identity_keys = ("profile", "test_fixture", "architecture", "feature_layers", "adapter", "lora",
                     "runtime_source_revision", "profile_source_revision", "normalization", "targets")
    def identity(value):
        return {k: v for k, v in (value or {}).items() if k != "path"}
    if (any(expected.get(key) != saved.get(key) for key in identity_keys)
            or identity(expected["checkpoint"]) != identity(saved["checkpoint"])):
        raise ValueError("Base checkpoint identity or backbone profile differs from the saved run")
    protocol = experiment_settings(config) if config is not None else None
    saved_protocol = experiment_settings(state["config"])
    if model.boundary_aux != state["config"]["boundary_aux"]:
        raise ValueError("Boundary auxiliary configuration differs from the saved run")
    if getattr(model.decoder, "grid_policy", "backbone_relative") != state["config"].get(
            "decoder_grid_policy", "backbone_relative"):
        raise ValueError("Decoder grid policy differs from the saved run")
    if getattr(model, "detail_readout_kind", "none") != state["config"].get("detail_readout", "none"):
        raise ValueError("Detail readout differs from the saved run")
    if (getattr(model, "distillation_head", None) is not None) != state["config"].get(
            "distillation", {}).get("enabled", False):
        raise ValueError("Distillation head differs from the saved run")
    # Format 1 had a fixed numeric transform but no input-type declaration.
    if state["format_version"] == 1 and saved_protocol["data"]["input_convention"] is None and protocol is not None:
        saved_protocol["data"]["input_convention"] = protocol["data"]["input_convention"]
    if config is not None and protocol != saved_protocol:
        raise ValueError("Resume requires the same resolved configuration, including epoch schedule")
    if not isinstance(state["model"], dict) or any(
            not isinstance(value, torch.Tensor) or (value.is_floating_point() and not bool(torch.isfinite(value).all()))
            for value in state["model"].values()):
        raise ValueError("Experiment model state must contain finite tensors and required buffers")
    model.load_state_dict(state["model"], strict=True)
    return state


def split_identity(splits):
    """The manifest and explicit split membership survive storage relocation."""
    return {name: {key: value for key, value in metadata.items() if key != "input_range"}
            for name, metadata in splits.items()}


def training_step(model, batch, config, device, optimizer, scaler):
    images, targets, valid = (batch[name].to(device) for name in ("image", "mask", "valid"))
    if not bool((valid & (targets != config["task"]["ignore_index"])).any()):
        return None, len(images)  # Avoid AdamW decay and mutable BN updates.
    optimizer.zero_grad(set_to_none=True)
    boundary = config.get("boundary_aux") or {"coefficient": 0.0, "pos_weight": None}
    distillation = config.get("distillation") or {"enabled": False}
    with autocast(config, device):
        if distillation["enabled"]:
            output, projected, admitted = model(images, valid, return_boundary=bool(boundary["coefficient"]),
                                                return_distillation=True)
            logits, contour_logits = output if boundary["coefficient"] else (output, None)
        elif boundary["coefficient"]:
            logits, contour_logits = model(images, valid, return_boundary=True)
        else:
            logits = model(images, valid)
        task_loss = segmentation_loss(logits, targets, config["task"], valid,
                                      config["task"]["bce_weight"], config["task"]["dice_weight"])
        loss = task_loss
        contour_loss = task_loss.new_zeros(())
        if boundary["coefficient"]:
            contour_loss = boundary_loss(contour_logits, targets, valid, boundary["pos_weight"],
                                         config["task"]["ignore_index"])
            loss = loss + boundary["coefficient"] * contour_loss
        cosine_loss = task_loss.new_zeros(())
        hf_loss = task_loss.new_zeros(())
        support = dict(valid_blocks=task_loss.new_zeros(()), admitted_samples=task_loss.new_zeros(()),
                       omitted_samples=task_loss.new_zeros(()))
        if distillation["enabled"]:
            cosine_loss = feature_cosine_loss(
                projected, batch["teacher_feature"].to(device), admitted, batch["teacher_valid"].to(device))
            loss = loss + distillation["coefficient"] * cosine_loss
            if distillation.get("loss", "cosine") == "cosine_hf":
                hf_loss, support = feature_hf_loss(projected, batch["teacher_feature"].to(device),
                    admitted, batch["teacher_valid"].to(device), energy_floor=distillation["hf_energy_floor"])
                loss = loss + distillation["hf_coefficient"] * hf_loss
        # Scalars stay on the device; train() reads them once per completed epoch.
        model.step_loss_diagnostics = torch.stack([task_loss.detach(), contour_loss.detach(),
            cosine_loss.detach(), hf_loss.detach(), support["valid_blocks"].float(),
            support["admitted_samples"].float(), support["omitted_samples"].float()])
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    if getattr(model, "capture_distillation_gradient", False) and model.distillation_head is not None:
        gradient = model.distillation_head.projection.weight.grad
        model.first_projection_gradient_norm = gradient.detach().float().norm() if gradient is not None else None
    if config["training"]["grad_clip"] > 0:
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config["training"]["grad_clip"])
    if hasattr(model, "record_skip_gradients"):
        model.record_skip_gradients()
    scaler.step(optimizer)
    scaler.update()
    return loss.item(), len(images)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measured_peak(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def evaluate_loader(model, batches, config, device, progress=None):
    model.eval()
    total_loss, total_images, cases = 0., 0, []
    with torch.no_grad():
        for batch in batches:
            images, targets, valid = (batch[name].to(device) for name in ("image", "mask", "valid"))
            with autocast(config, device):
                logits = model(images, valid)
                loss = segmentation_loss(logits, targets, config["task"], valid,
                                         config["task"]["bce_weight"], config["task"]["dice_weight"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite evaluation loss")
            total_loss += loss.item() * len(images)
            total_images += len(images)
            for i, geometry in enumerate(batch["geometry"]):
                restored = restore_logits(logits[i].float().cpu(), geometry)
                result = per_case_metrics(restored, batch["original_masks"][i], config["task"])
                cases.append(dict(sample_id=batch["sample_id"][i], **result))
            if progress is not None:
                progress(total_images)
    return dict(loss=total_loss / total_images if total_images else None,
                **aggregate_case_metrics(cases, config["task"])), cases


def train(config, model=None, resume=None, stop_after_epochs=None):
    """A supplied model is an explicit synthetic test fixture, unavailable through CLI."""
    invocation_started = time.perf_counter()
    state = checkpoint_state(resume) if resume else None
    require_inputs(config, checkpoint=model is None and state is None)
    device = setup(config)
    if model is None:
        model = build_segmenter(config, Backbone.from_metadata(state["model_metadata"]["backbone"])) if state else build_segmenter(config)
    model = model.to(device)
    run = external_output(config["output"]["root"])
    run.mkdir(parents=True, exist_ok=True)
    if not resume and any(run.iterdir()):
        raise ValueError("New run directory must be empty; use resume for an existing run")
    source_sha256 = runtime_source_sha256()
    progress = TrainingProgress(run, source_sha256, enabled=config.get("head", "legacy") == "segdino_v2")
    progress.update("initializing", -1, 0)
    train_data = dataset(config, config["data"]["train_split"], training=True)
    val_data = dataset(config, config["data"]["val_split"])
    splits = dict(train=train_data.metadata, validation=val_data.metadata)
    optimizer = optimizer_for(model, config)
    scheduler = scheduler_for(optimizer, config)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["training"]["precision"] == "fp16")
    start, step, presentations, best = 0, 0, 0, None
    if resume:
        resume = Path(resume).expanduser().resolve()
        if resume.parent != run:
            raise ValueError("Resume checkpoint must belong to the configured run directory")
        state = read_checkpoint(resume, model, config, state)
        if state["format_version"] == 3 and state["runtime_source_sha256"] != source_sha256:
            raise ValueError("Resume requires the same runtime source identity")
        if split_identity(state["splits"]) != split_identity(splits):
            raise ValueError("Dataset split identity differs from saved training run")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"])
        start, step, best = state["epoch"] + 1, state["step"], state["best"]
        presentations = state.get("image_presentations")  # Historical counts are unavailable, not inferred.
    (run / "resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    metadata = dict(**runtime_metadata(device), seed=config["training"]["seed"], splits=splits,
                    intensity={key: config["data"][key] for key in ("input_convention", "scale", "offset")},
                    metric_schema_version=METRIC_SCHEMA_VERSION, empty_policy=config["task"]["empty_policy"],
                    metric_conventions=METRIC_CONVENTIONS if config["task"]["kind"] == "binary" else None,
                    selection_metric=config["training"]["selection_metric"],
                    precision="fp32" if device.type == "cpu" else config["training"]["precision"],
                    synthetic_test=model.backbone.test_fixture, model=model.metadata())
    metadata["schedule"] = dict(kind=type(scheduler).__name__, warmup_epochs=config["training"]["warmup_epochs"],
        floor_policy="absolute min_lr" if isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        else "each group initial LR multiplied by min_lr / training.lr")
    metadata["timing_scopes"] = dict(train_seconds="loader startup/fetch, preprocessing, transfer, training and CUDA sync",
        validation_seconds="loader, forward/loss, native restoration, metrics and CUDA sync; null when not scheduled",
        checkpoint_seconds="atomic best/last serialization and replacement",
        complete_epoch_seconds="epoch start through first history/metadata flush; excludes final timing-record rewrite and stdout",
        seconds="legacy train/validation/scheduler scope; excludes checkpoint and reporting writes")
    write_json(run / "metadata.json", metadata)
    metric_fields = ["dice", "iou", "boundary_f1", *[f"{score}_{view}" for view in ("nonempty", "include_empty")
                    for score in ("dice", "iou", "boundary_f1")], "eligible_pairs", "excluded_both_empty_pairs",
                    "negative_case_pairs", "false_positive_negative_pairs", "negative_case_fp_rate", "ignored_pairs",
                    "boundary_eligible_pairs", "boundary_unobservable_pairs", *FOREGROUND_METRICS, *FOREGROUND_SUPPORT]
    lr_fields = [f"lr_{name}" for name in config["training"]["component_lrs"]]
    diagnostic_fields = ["train_task_loss", "train_boundary_loss", "train_cosine_loss", "train_hf_loss",
                         "hf_valid_blocks", "hf_admitted_samples", "hf_omitted_samples"]
    fields = ["epoch", "step", "optimizer_steps", "image_presentations", "epoch_image_presentations", "lr", *lr_fields,
              "train_loss", "val_loss", *metric_fields, "selection_metric", "seconds", "train_seconds",
              "validation_seconds", "checkpoint_seconds", "complete_epoch_seconds", "peak_memory_bytes",
              *diagnostic_fields, "first_projection_gradient_norm"]
    history_path = run / "metrics.csv"
    if resume and (history_path.exists() or config.get("head", "legacy") == "segdino_v2"):
        previous = []
        recovered_row = False
        if history_path.exists():
            with history_path.open(newline="", encoding="utf-8") as stream:
                previous = [row for row in csv.DictReader(stream) if int(row["epoch"]) < start]
        if config.get("head", "legacy") == "segdino_v2" and len(previous) == start - 1:
            recovered = state.get("epoch_record")
            if not isinstance(recovered, dict) or recovered.get("epoch") != start - 1 or recovered.get("step") != step:
                raise ValueError("LAST is missing a recoverable exact epoch record")
            previous.append(recovered)
            recovered_row = True
            with (run / "recovered-epoch-records.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(epoch=start - 1, step=step, source_sha256=source_sha256,
                    last_sha256=checksum(resume), epoch_record_sha256=hashlib.sha256(json.dumps(
                        recovered, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                    reason="LAST preceded curve flush; checkpoint timing unavailable")) + "\n")
        if config.get("head", "legacy") == "segdino_v2" and [int(r["epoch"]) for r in previous] != list(range(start)):
            raise ValueError("Resume curves must cover each exact completed epoch")
        if config.get("head", "legacy") == "segdino_v2" and previous:
            record = state.get("epoch_record")
            if not isinstance(record, dict):
                raise ValueError("New-head LAST must contain its exact epoch record")
            for key, expected in record.items():
                if key in {"checkpoint_seconds", "complete_epoch_seconds"}:
                    continue
                actual = previous[-1].get(key)
                if expected is None:
                    equal = actual is None or actual == ""
                elif isinstance(expected, (int, float)):
                    equal = actual is not None and actual != "" and float(actual) == expected
                else:
                    equal = actual == expected
                if not equal:
                    raise ValueError("The LAST curve row differs from its checkpoint: " + key)
            if not recovered_row and any(previous[-1].get(key) in (None, "")
                    for key in ("checkpoint_seconds", "complete_epoch_seconds")):
                with (run / "recovered-epoch-records.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(dict(epoch=start - 1, step=step, source_sha256=source_sha256,
                        last_sha256=checksum(resume), epoch_record_sha256=hashlib.sha256(json.dumps(
                            record, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                        reason="Interrupted timing-row rewrite; unavailable timing stays null")) + "\n")
        with history_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row.get(key, "") for key in fields} for row in previous)
    finish = min(config["training"]["epochs"], stop_after_epochs or config["training"]["epochs"])
    paused = False
    final_epoch = start - 1
    for epoch in range(start, finish):
        final_epoch = epoch
        train_data.epoch = epoch
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync(device)
        started, total_loss, seen, presented, epoch_steps = time.perf_counter(), 0., 0, 0, 0
        used_lr = optimizer.param_groups[0]["lr"]
        used_lrs = {f"lr_{group['name']}": group["lr"] for group in optimizer.param_groups}
        diagnostic_sum = torch.zeros(7, device=device)
        model.first_projection_gradient_norm = None
        progress.update("training", epoch, step)
        for batch_index, batch in enumerate(loader(config, train_data, training=True, epoch=epoch)):
            scale_before = scaler.get_scale()
            model.capture_distillation_gradient = epoch_steps == 0 and config["distillation"]["enabled"]
            loss, count = training_step(model, batch, config, device, optimizer, scaler)
            presented += count
            if loss is None:
                progress.update("training", epoch, step, batch_index + 1, force=False)
                continue
            total_loss += loss * count
            values = model.step_loss_diagnostics
            diagnostic_sum[:4] += values[:4] * count
            diagnostic_sum[4:] += values[4:]
            seen += count
            updated = int(not scaler.is_enabled() or scaler.get_scale() >= scale_before)
            step += updated
            epoch_steps += updated
            progress.update("training", epoch, step, batch_index + 1, force=False)
        if not seen:
            raise ValueError("Training epoch has no supervised pixels; all batches are ignored")
        sync(device)
        train_seconds = time.perf_counter() - started
        diagnostic_values = diagnostic_sum.cpu().tolist()
        diagnostic_values[:4] = [value / seen for value in diagnostic_values[:4]]
        gradient = model.first_projection_gradient_norm
        validation, validation_seconds = None, None
        if validation_due(epoch, config):
            validation_started = time.perf_counter()
            progress.update("validation", epoch, step)
            validation, _ = evaluate_loader(model, loader(config, val_data), config, device,
                progress=lambda count: progress.update("validation", epoch, step, count, force=False))
            sync(device)
            validation_seconds = time.perf_counter() - validation_started
        scheduler.step()
        sync(device)
        presentations = presentations + presented if presentations is not None else None
        row = dict(epoch=epoch, step=step, optimizer_steps=epoch_steps, image_presentations=presentations,
                   epoch_image_presentations=presented, lr=used_lr, **{key: used_lrs.get(key) for key in lr_fields},
                   train_loss=total_loss / seen, val_loss=validation["loss"] if validation is not None else None,
                   **{key: validation.get(key) if validation is not None else None for key in metric_fields},
                   selection_metric=config["training"]["selection_metric"],
                   seconds=time.perf_counter() - started, train_seconds=train_seconds,
                   validation_seconds=validation_seconds, complete_epoch_seconds=None, peak_memory_bytes=measured_peak(device))
        row.update(zip(diagnostic_fields, diagnostic_values))
        row["first_projection_gradient_norm"] = float(gradient) if gradient is not None else None
        selection = validation[config["training"]["selection_metric"]] if validation is not None else None
        new_best = selection is not None and (best is None or selection > best)
        checkpoint_started = time.perf_counter()
        progress.update("checkpointing", epoch, step)
        if new_best:
            best = selection
            save_checkpoint(run / "best.pt", model, config, optimizer, scheduler, scaler, epoch, step, best, splits,
                            presentations, source_sha256)
        save_checkpoint(run / "last.pt", model, config, optimizer, scheduler, scaler, epoch, step, best, splits,
                        presentations, source_sha256, epoch_record=row)
        row["checkpoint_seconds"] = time.perf_counter() - checkpoint_started
        metadata["model"] = model.metadata()
        metadata["last_epoch"] = epoch
        metadata["best_selection_value"] = best
        metadata["optimizer_steps"] = step
        metadata["image_presentations"] = presentations
        write_json(run / "metadata.json", metadata)
        with history_path.open("r+" if history_path.exists() else "w+", newline="", encoding="utf-8") as stream:
            stream.seek(0, 2)
            writer = csv.DictWriter(stream, fieldnames=fields)
            if stream.tell() == 0:
                writer.writeheader()
            position = stream.tell()
            writer.writerow(row)
            stream.flush()
            row["complete_epoch_seconds"] = time.perf_counter() - started
            stream.seek(position)
            writer.writerow(row)
            stream.truncate()
        print(json.dumps(row), flush=True)
        progress.recent.append(row["complete_epoch_seconds"])
        progress.update("training", epoch, step, epoch_steps)
        stop_file = os.environ.get("SEG_DINO_STOP_FILE") if progress.enabled else None
        if stop_file and Path(stop_file).is_file() and epoch + 1 < config["training"]["epochs"]:
            paused = True
            break
    progress.update("paused" if paused or final_epoch + 1 < config["training"]["epochs"] else "complete",
                    final_epoch, step)
    if progress.enabled:
        # Distinct from cached model-step benchmarks and the sum of epoch scopes.
        record = dict(start_epoch=start, final_epoch=final_epoch, resumed=bool(resume),
                      seconds=time.perf_counter() - invocation_started,
                      scope="TRAIN function entry through final checkpoint/history/progress; excludes Python import",
                      pid=os.getpid())
        with (run / "invocation-times.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return run


def load_run(run, checkpoint="best", model=None, paths=None, device_override=None):
    run = external_output(run)
    if checkpoint not in ("best", "last"):
        raise ValueError("Run checkpoint must be best or last")
    state = checkpoint_state(run / f"{checkpoint}.pt")
    config = relocate_config(state["config"], paths)
    config["output"]["root"] = str(run)
    device = setup(config, device_override)
    if model is None:
        model = build_segmenter(config, Backbone.from_metadata(state["model_metadata"]["backbone"]))
    model = model.to(device)
    read_checkpoint(run / f"{checkpoint}.pt", model, config, state)
    model.eval()
    return model, config, device


def evaluate(run, split="test", checkpoint="best", model=None, paths=None, device_override=None):
    if not split or Path(split).name != split or "/" in split or "\\" in split:
        raise ValueError("Split name must be a plain directory name")
    run = external_output(run)
    model, config, device = load_run(run, checkpoint, model, paths, device_override)
    if config.get("head", "legacy") == "segdino_v2" and split != config["data"]["val_split"]:
        raise ValueError("The bounded SegDINO-v2 study permits validation evaluation only; test is sealed")
    require_inputs(config, checkpoint=False)
    samples = dataset(config, split)
    state = checkpoint_state(run / f"{checkpoint}.pt")
    if samples.metadata["manifest_sha256"] != state["splits"]["train"]["manifest_sha256"]:
        raise ValueError("Evaluation manifest differs from saved training split identity")
    sync(device)
    started = time.perf_counter()
    aggregate, cases = evaluate_loader(model, loader(config, samples), config, device)
    sync(device)
    record = dict(metrics=aggregate, split=samples.metadata, checkpoint=checkpoint,
                  checkpoint_sha256=checksum(run / f"{checkpoint}.pt"), model=model.metadata(),
                  intensity={key: config["data"][key] for key in ("input_convention", "scale", "offset")},
                  precision="fp32" if device.type == "cpu" else config["training"]["precision"],
                  seconds=time.perf_counter() - started, synthetic_test=model.backbone.test_fixture,
                  **runtime_metadata(device))
    destination = run / "evaluations" / split
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / f"{checkpoint}.json", record)
    with (destination / f"{checkpoint}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]) if cases else ["sample_id"])
        writer.writeheader()
        for case in cases:
            writer.writerow({**case, "by_class": json.dumps(case["by_class"])})
    return record


def predict(run, image, output, checkpoint="best", model=None, paths=None, device_override=None):
    output = external_output(output)
    model, config, device = load_run(run, checkpoint, model, paths, device_override)
    require_intensity(config)
    tensor, summary = load_image(image, config["image_channels"],
                                {"scale": config["data"]["scale"], "offset": config["data"]["offset"]},
                                input_convention=config["data"]["input_convention"], return_summary=True)
    sample = prepare_sample(tensor, None, config["working_size"], ignore_index=config["task"]["ignore_index"])
    with torch.no_grad(), autocast(config, device):
        logits = model(sample["image"][None].to(device), sample["valid"][None].to(device))[0]
    restored = restore_logits(logits.float().cpu(), sample["geometry"])
    labels = logits_to_labels(restored, config["task"]).numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".npy":
        np.save(output, labels, allow_pickle=False)
    elif output.suffix.lower() == ".png" and config["task"]["num_classes"] <= 65536:
        Image.fromarray(labels.astype(np.uint8 if config["task"]["num_classes"] <= 256 else np.uint16)).save(output)
    else:
        raise ValueError("Prediction output must be a label .png (up to 65536 classes) or .npy")
    write_json(output.with_suffix(output.suffix + ".json"), dict(input_range=summary,
               backbone_normalization=model.metadata()["preprocessing"]))
    return restored


def benchmark(config, model=None):
    settings = config["benchmark"]
    scope = settings["scope"]
    require_inputs(config, dataset=scope != "model_step", checkpoint=model is None)
    device = setup(config)
    model = (build_segmenter(config) if model is None else model).to(device)
    backward = settings["backward"]
    model.train(backward)
    optimizer = optimizer_for(model, config) if backward else None
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["training"]["precision"] == "fp16")
    samples = None
    if scope == "model_step":
        image = torch.randn(settings["batch_size"], config["image_channels"], *config["working_size"], device=device)
        valid = torch.ones(image.shape[0], *image.shape[-2:], dtype=torch.bool, device=device)
        batch = dict(image=image, valid=valid, mask=torch.zeros_like(valid, dtype=torch.long))
    else:
        split = config["data"]["train_split"] if backward else config["data"]["val_split"]
        samples = dataset(config, split, training=backward)

    def batches(count):
        # Loader creation/startup, fetch and preprocessing are inside end-to-end timing.
        remaining, cycle = count, 0
        while remaining:
            if samples is not None:
                samples.epoch = cycle
            current = [batch] if samples is None else loader(config, samples, backward, epoch=cycle,
                                                           batch_size=settings["batch_size"])
            for value in current:
                yield value
                remaining -= 1
                if not remaining:
                    break
            cycle += 1

    def steps(count):
        if scope == "end_to_end_evaluate":
            aggregate, _ = evaluate_loader(model, batches(count), config, device)
            return aggregate["cases"], 0
        images, optimized = 0, 0
        for value in batches(count):
            if backward:
                loss, size = training_step(model, value, config, device, optimizer, scaler)
                optimized += int(loss is not None)
            else:
                size = len(value["image"])
                with torch.no_grad(), autocast(config, device):
                    model(value["image"].to(device), value["valid"].to(device))
            images += size
        return images, optimized
    sync(device)
    started = time.perf_counter()
    if settings["warmup"]:
        steps(settings["warmup"])
    sync(device)
    warmup_seconds = time.perf_counter() - started
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    images, optimized = steps(settings["steps"])
    sync(device)
    seconds = time.perf_counter() - started
    if backward and not optimized:
        raise ValueError("Training benchmark has no supervised optimizer steps")
    record = dict(config=config, model=model.metadata(), **runtime_metadata(device), synthetic_timing_input=scope == "model_step",
                  timing_scope=scope, batch_size=settings["batch_size"], measured_steps=settings["steps"],
                  measured_images=images, optimizer_steps=optimized, warmup_steps=settings["warmup"],
                  working_size=config["working_size"], backbone_size=config["backbone_size"],
                  detail_size=list(model.detail_size) if model.detail_encoder is not None else None,
                  loader_settings=None if samples is None else dict(workers=config["data"]["workers"], shuffle=backward,
                      augmentation=config["data"]["augment"] if backward else None, persistent_workers=False),
                  split=None if samples is None else samples.metadata,
                  included_operations=("forward, masked loss, backward, clip, optimizer" if backward else "forward")
                      if scope == "model_step" else "loader startup/fetch, decode, paired preprocessing, device transfer, "
                      + ("forward, masked loss, backward, clip, optimizer" if backward else
                         "forward, masked loss, native-grid logit restoration, per-case metrics and aggregation"),
                  excluded_operations=["model initialization", "dataset validation/range scan", "result writing", "checkpoint writing"],
                  synthetic_test=model.backbone.test_fixture, warmup_seconds=warmup_seconds, seconds=seconds,
                  seconds_per_step=seconds / settings["steps"], images_per_second=images / seconds,
                  precision="fp32" if device.type == "cpu" else config["training"]["precision"],
                  peak_memory_bytes=measured_peak(device))
    destination = external_output(config["output"]["root"])
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "benchmark.json", record)
    return record

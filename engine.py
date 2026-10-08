"""Shared single-device training, native-grid evaluation and measured execution."""
import csv
import hashlib
import importlib.metadata
import json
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
from metrics import aggregate_case_metrics, logits_to_labels, per_case_metrics, segmentation_loss
from models.backbone import Backbone
from models.segmenter import Segmenter


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
    fingerprint = hashlib.sha256()
    for path in sorted([*source.glob("*.py"), *source.glob("models/*.py"), *source.glob("third_party/**/*.py")]):
        fingerprint.update(path.relative_to(source).as_posix().encode())
        fingerprint.update(path.read_bytes())
    return dict(git_revision=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")),
                runtime_source_sha256=fingerprint.hexdigest(),
                packages=packages, python=platform.python_version(), hardware=hardware)


def dataset(config, split, training=False):
    settings = config["data"]
    return ManifestDataset(settings["root"], settings["manifest"], split, config["working_size"],
                           config["task"], config["image_channels"],
                           normalization={"scale": settings["scale"], "offset": settings["offset"]},
                           augment=settings["augment"] if training else None, training=training,
                           augmentation_seed=config["training"]["seed"] if training else None,
                           input_convention=settings["input_convention"])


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
        if parameters:
            groups.append(dict(params=parameters, name=name))
    included = {id(p) for group in groups for p in group["params"]}
    intended = {id(p) for p in model.parameters() if p.requires_grad}
    if not groups or included != intended:
        raise ValueError("Optimizer groups must cover exactly all intended trainable parameters")
    return torch.optim.AdamW(groups, lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])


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


def save_checkpoint(path, model, config, optimizer, scheduler, scaler, epoch, step, best, splits):
    checkpoint = dict(format_version=2, config=config, model=model.state_dict(),
                      model_metadata=model.metadata(), optimizer=optimizer.state_dict(),
                      scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                      step=step, best=best, rng=rng_state(), splits=splits)
    temporary = Path(path).with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def checkpoint_state(path):
    """Load a full experiment, never a partially compatible base checkpoint."""
    state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format_version") not in (1, 2):
        raise ValueError("Unsupported run checkpoint format")
    required = {"config", "model", "model_metadata", "optimizer", "scheduler", "scaler",
                "epoch", "step", "best", "rng", "splits"}
    if required - state.keys():
        raise ValueError(f"Incomplete experiment checkpoint: {sorted(required - state.keys())}")
    state["config"] = saved_config(state["config"], legacy=state["format_version"] == 1)
    return state


def read_checkpoint(path, model, config=None, state=None):
    state = checkpoint_state(path) if state is None else state
    expected = model.backbone.metadata()
    saved = state["model_metadata"]["backbone"]
    identity_keys = ("profile", "test_fixture", "architecture", "feature_layers", "adapter", "lora",
                     "runtime_source_revision", "profile_source_revision", "normalization", "targets")
    def identity(value):
        return {k: v for k, v in (value or {}).items() if k != "path"}
    if (any(expected.get(key) != saved.get(key) for key in identity_keys)
            or identity(expected["checkpoint"]) != identity(saved["checkpoint"])):
        raise ValueError("Base checkpoint identity or backbone profile differs from the saved run")
    protocol = experiment_settings(config) if config is not None else None
    saved_protocol = experiment_settings(state["config"])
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
    with autocast(config, device):
        logits = model(images, valid)
        loss = segmentation_loss(logits, targets, config["task"], valid,
                                 config["task"]["bce_weight"], config["task"]["dice_weight"])
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    if config["training"]["grad_clip"] > 0:
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config["training"]["grad_clip"])
    scaler.step(optimizer)
    scaler.update()
    return loss.item(), len(images)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measured_peak(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def evaluate_loader(model, batches, config, device):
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
    return dict(loss=total_loss / total_images if total_images else None,
                **aggregate_case_metrics(cases, config["task"])), cases


def train(config, model=None, resume=None, stop_after_epochs=None):
    """A supplied model is an explicit synthetic test fixture, unavailable through CLI."""
    state = checkpoint_state(resume) if resume else None
    require_inputs(config, checkpoint=model is None and state is None)
    device = setup(config)
    if model is None:
        model = Segmenter(config, Backbone.from_metadata(state["model_metadata"]["backbone"])) if state else Segmenter(config)
    model = model.to(device)
    run = external_output(config["output"]["root"])
    run.mkdir(parents=True, exist_ok=True)
    if not resume and any(run.iterdir()):
        raise ValueError("New run directory must be empty; use resume for an existing run")
    train_data = dataset(config, config["data"]["train_split"], training=True)
    val_data = dataset(config, config["data"]["val_split"])
    splits = dict(train=train_data.metadata, validation=val_data.metadata)
    optimizer = optimizer_for(model, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["training"]["epochs"], eta_min=config["training"]["min_lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config["training"]["precision"] == "fp16")
    start, step, best = 0, 0, None
    if resume:
        resume = Path(resume).expanduser().resolve()
        if resume.parent != run:
            raise ValueError("Resume checkpoint must belong to the configured run directory")
        state = read_checkpoint(resume, model, config, state)
        if split_identity(state["splits"]) != split_identity(splits):
            raise ValueError("Dataset split identity differs from saved training run")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"])
        start, step, best = state["epoch"] + 1, state["step"], state["best"]
    (run / "resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    metadata = dict(**runtime_metadata(device), seed=config["training"]["seed"], splits=splits,
                    intensity={key: config["data"][key] for key in ("input_convention", "scale", "offset")},
                    metric_schema_version=2, empty_policy=config["task"]["empty_policy"],
                    selection_metric=config["training"]["selection_metric"],
                    precision="fp32" if device.type == "cpu" else config["training"]["precision"],
                    synthetic_test=model.backbone.test_fixture, model=model.metadata())
    write_json(run / "metadata.json", metadata)
    metric_fields = ["dice", "iou", "boundary_f1", *[f"{score}_{view}" for view in ("nonempty", "include_empty")
                    for score in ("dice", "iou", "boundary_f1")], "eligible_pairs", "excluded_both_empty_pairs",
                    "negative_case_pairs", "false_positive_negative_pairs", "negative_case_fp_rate", "ignored_pairs"]
    fields = ["epoch", "step", "lr", "train_loss", "val_loss", *metric_fields, "selection_metric", "seconds", "peak_memory_bytes"]
    history_path = run / "metrics.csv"
    if resume and history_path.exists():
        with history_path.open(newline="", encoding="utf-8") as stream:
            previous = [row for row in csv.DictReader(stream) if int(row["epoch"]) < start]
        with history_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row.get(key, "") for key in fields} for row in previous)
    finish = min(config["training"]["epochs"], stop_after_epochs or config["training"]["epochs"])
    for epoch in range(start, finish):
        train_data.epoch = epoch
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync(device)
        started, total_loss, seen = time.perf_counter(), 0., 0
        used_lr = optimizer.param_groups[0]["lr"]
        for batch in loader(config, train_data, training=True, epoch=epoch):
            loss, count = training_step(model, batch, config, device, optimizer, scaler)
            if loss is None:
                continue
            total_loss += loss * count
            seen += count
            step += 1
        if not seen:
            raise ValueError("Training epoch has no supervised pixels; all batches are ignored")
        validation, _ = evaluate_loader(model, loader(config, val_data), config, device)
        scheduler.step()
        sync(device)
        row = dict(epoch=epoch, step=step, lr=used_lr, train_loss=total_loss / seen,
                   val_loss=validation["loss"], **{key: validation[key] for key in metric_fields},
                   selection_metric=config["training"]["selection_metric"],
                   seconds=time.perf_counter() - started, peak_memory_bytes=measured_peak(device))
        selection = validation[config["training"]["selection_metric"]]
        new_best = selection is not None and (best is None or selection > best)
        if new_best:
            best = selection
            save_checkpoint(run / "best.pt", model, config, optimizer, scheduler, scaler, epoch, step, best, splits)
        save_checkpoint(run / "last.pt", model, config, optimizer, scheduler, scaler, epoch, step, best, splits)
        with history_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        metadata["model"] = model.metadata()
        metadata["last_epoch"] = epoch
        metadata["best_selection_value"] = best
        write_json(run / "metadata.json", metadata)
        print(json.dumps(row), flush=True)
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
        model = Segmenter(config, Backbone.from_metadata(state["model_metadata"]["backbone"]))
    model = model.to(device)
    read_checkpoint(run / f"{checkpoint}.pt", model, config, state)
    model.eval()
    return model, config, device


def evaluate(run, split="test", checkpoint="best", model=None, paths=None, device_override=None):
    if not split or Path(split).name != split or "/" in split or "\\" in split:
        raise ValueError("Split name must be a plain directory name")
    run = external_output(run)
    model, config, device = load_run(run, checkpoint, model, paths, device_override)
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
    model = (Segmenter(config) if model is None else model).to(device)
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

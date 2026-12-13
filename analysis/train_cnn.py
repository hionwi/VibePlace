#!/usr/bin/env python3
"""Train grouped, shared-prefix VibePlace CNNs on the laboratory Linux GPU.

Source feature files are read-only. All normalization is fitted on training groups.
The mobile candidate is fixed in advance as fusion/fold_0; test scores never choose it.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import socket
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from torch_mobile_model import ARCHITECTURE_VERSION, TinyVibePlace


CLASSES = ["bed", "desk", "shelf", "sofa"]
PREFIX_SECONDS = [0.5, 1.0, 2.0, 3.0]
AUDIO_FRAMES = [48, 98, 198, 298]
ACCEL_SAMPLES = [100, 200, 400, 600]
INPUT_FILES = ["audio.npy", "accel.npy", "level.npy", "y.npy", "group.npy", "records.json", "manifest.json"]
CHECKPOINT_MIN_DELTA = 1e-6


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def signature(value):
    return hashlib.sha256(json_text(value).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def save_checkpoint(path, checkpoint):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as stream:
        torch.save(checkpoint, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_features(directory):
    missing = [name for name in INPUT_FILES if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"Missing feature-cache files: {missing}")
    manifest = load_json(directory / "manifest.json")
    records = load_json(directory / "records.json")
    arrays = {key: np.load(directory / (key + ".npy"), mmap_mode="r", allow_pickle=False)
              for key in ("audio", "accel", "level", "y", "group")}
    count = len(arrays["y"])
    expected_shapes = {"audio": (count, 64, 298), "accel": (count, 600, 4),
                       "level": (count, 4), "y": (count,), "group": (count,)}
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{name}.npy shape {arrays[name].shape} does not match {shape}")
    for name in ("audio", "accel", "level"):
        if arrays[name].dtype != np.float32:
            raise ValueError(f"{name}.npy must be float32")
        for start in range(0, count, 256):
            if not np.isfinite(arrays[name][start:start + 256]).all():
                raise ValueError(f"Nonfinite values in {name}.npy at rows {start}..{start + 256}")
    if not np.issubdtype(arrays["y"].dtype, np.integer) or not np.issubdtype(arrays["group"].dtype, np.integer):
        raise ValueError("y.npy and group.npy must be integer arrays")
    y, groups = np.asarray(arrays["y"]), np.asarray(arrays["group"])
    if not isinstance(records, list) or len(records) != count:
        raise ValueError("records.json must contain one provenance object per feature row")
    if set(np.unique(y).tolist()) != set(range(4)):
        raise ValueError("Expected all four integer classes 0..3")
    declared_classes = manifest.get("class_order", manifest.get("classes", CLASSES))
    if declared_classes != CLASSES:
        raise ValueError(f"Unexpected class order: {declared_classes}")
    batches = manifest.get("batches")
    if not isinstance(batches, list) or len(batches) != 16:
        raise ValueError("manifest.batches must describe exactly 16 independent holdout groups")
    lookup = {}
    for batch in batches:
        index = int(batch["batch_index"])
        if index in lookup:
            raise ValueError("Duplicate batch_index in manifest")
        if batch["surface"] not in CLASSES:
            raise ValueError("Unrecognized surface in manifest")
        if int(batch["within_surface_utc_rank"]) not in range(4):
            raise ValueError("Each surface needs UTC ranks 0..3")
        positions = groups == index
        if positions.sum() < 2 or set(y[positions].tolist()) != {CLASSES.index(batch["surface"])}:
            raise ValueError(f"Missing data or label disagreement for batch {batch['batch_id']}")
        lookup[index] = batch
    if set(lookup) != set(np.unique(groups).tolist()):
        raise ValueError("group.npy and manifest batch indices disagree")
    for surface in CLASSES:
        ranks = sorted(int(batch["within_surface_utc_rank"]) for batch in batches if batch["surface"] == surface)
        if ranks != [0, 1, 2, 3]:
            raise ValueError(f"Invalid batch ranks for {surface}")
    record_ids = [record.get("record_id") for record in records]
    if any(not value for value in record_ids) or len(set(record_ids)) != count:
        raise ValueError("Record IDs must be nonempty and unique")
    for index, record in enumerate(records):
        if record.get("batch_id") != lookup[int(groups[index])]["batch_id"]:
            raise ValueError(f"Provenance batch mismatch at row {index}")
        if record.get("surface", CLASSES[int(y[index])]) != CLASSES[int(y[index])]:
            raise ValueError(f"Provenance label mismatch at row {index}")
    print(f"Read-only feature cache validated: {count} records, 16 groups", flush=True)
    hashes = {name: sha256_file(directory / name) for name in INPUT_FILES}
    return arrays, records, manifest, lookup, hashes


def split_indices(groups, lookup, fold):
    rank = np.asarray([int(lookup[int(group)]["within_surface_utc_rank"]) for group in groups])
    test = np.flatnonzero(rank == fold)
    validation = np.flatnonzero(rank == (fold + 1) % 4)
    train = np.flatnonzero((rank != fold) & (rank != (fold + 1) % 4))
    train_groups, val_groups, test_groups = map(lambda index: set(groups[index].tolist()), (train, validation, test))
    if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
        raise RuntimeError("Group leakage in split")
    if (len(train_groups), len(val_groups), len(test_groups)) != (8, 4, 4):
        raise RuntimeError("Expected 8 train, 4 validation, 4 test groups")
    return train, validation, test


def fit_normalization(arrays, train_indices):
    """Equal weight per training batch, using its full 3 s feature representation."""
    groups = np.asarray(arrays["group"])
    moments = {"audio": [], "accel": [], "level": []}
    for group in np.unique(groups[train_indices]):
        members = train_indices[groups[train_indices] == group]
        sums = {"audio": np.zeros(64), "accel": np.zeros(4), "level": np.zeros(1)}
        squares = {name: np.zeros_like(value) for name, value in sums.items()}
        counts = {"audio": 0, "accel": 0, "level": 0}
        for start in range(0, len(members), 128):
            selected = members[start:start + 128]
            audio = np.asarray(arrays["audio"][selected], dtype=np.float64)
            accel = np.asarray(arrays["accel"][selected], dtype=np.float64)
            level = np.asarray(arrays["level"][selected], dtype=np.float64)
            sums["audio"] += audio.sum(axis=(0, 2))
            squares["audio"] += (audio ** 2).sum(axis=(0, 2))
            counts["audio"] += audio.shape[0] * audio.shape[2]
            sums["accel"] += accel.sum(axis=(0, 1))
            squares["accel"] += (accel ** 2).sum(axis=(0, 1))
            counts["accel"] += accel.shape[0] * accel.shape[1]
            sums["level"] += level.sum()
            squares["level"] += (level ** 2).sum()
            counts["level"] += level.size
        for name in moments:
            moments[name].append((sums[name] / counts[name], squares[name] / counts[name]))
    norm = {}
    for name, batch_moments in moments.items():
        mean = np.mean([first for first, _ in batch_moments], axis=0)
        second = np.mean([second for _, second in batch_moments], axis=0)
        std = np.sqrt(np.maximum(second - mean ** 2, 0.0))
        norm[name + "_mean"] = mean.astype(np.float32)
        norm[name + "_std"] = np.maximum(std, 1e-6).astype(np.float32)
    return norm


class FeatureBank:
    """Small dataset kept in GPU memory; source memmaps stay read-only on the host."""

    def __init__(self, arrays, device):
        self.device = device
        self.tensors = {}
        raw_bytes = sum(arrays[name].nbytes for name in ("audio", "accel", "level"))
        if device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(device)
            if raw_bytes + 2 * 1024 ** 3 > free_bytes:
                raise RuntimeError("Insufficient free GPU memory for this feature cache plus training workspace")
        print(f"Loading {raw_bytes / 1024**3:.2f} GiB of features onto {device}", flush=True)
        for name in ("audio", "accel", "level"):
            source = arrays[name]
            target = torch.empty(source.shape, dtype=torch.float32, device=device)
            for start in range(0, len(source), 512):
                chunk = torch.from_numpy(np.array(source[start:start + 512], copy=True))
                target[start:start + len(chunk)].copy_(chunk)
            self.tensors[name] = target
        self.targets = torch.as_tensor(np.array(arrays["y"], copy=True), dtype=torch.long, device=device)

    def batch(self, indices, prefix, norm, *, fusion=True, augment=False):
        indices = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        audio = self.tensors["audio"][indices, :, :AUDIO_FRAMES[prefix]]
        level = self.tensors["level"][indices, prefix:prefix + 1]
        if augment:
            # A +/-3 dB amplitude change: log10(amplitude gain)=dB/20.
            log_gain = (torch.rand((len(indices), 1), device=self.device) * 6.0 - 3.0) / 20.0
            audio = audio + 2.0 * log_gain[:, :, None]
            level = level + log_gain
        audio = (audio - norm["audio_mean"][None, :, None]) / norm["audio_std"][None, :, None]
        level = (level - norm["level_mean"]) / norm["level_std"]
        accel = None
        if fusion:
            accel = self.tensors["accel"][indices, :ACCEL_SAMPLES[prefix], :]
            accel = (accel - norm["accel_mean"][None, None, :]) / norm["accel_std"][None, None, :]
        return audio, accel, level, self.targets[indices]


def balanced_epoch_indices(train_indices, groups, rng):
    members = [train_indices[groups[train_indices] == group] for group in np.unique(groups[train_indices])]
    per_group = max(len(group) for group in members)
    selected = []
    for group in members:
        repetitions, remainder = divmod(per_group, len(group))
        parts = [rng.permutation(group) for _ in range(repetitions)]
        if remainder:
            parts.append(rng.permutation(group)[:remainder])
        selected.append(np.concatenate(parts))
    return rng.permutation(np.concatenate(selected)), per_group


def chunks(indices, batch_size):
    values = [indices[start:start + batch_size] for start in range(0, len(indices), batch_size)]
    if len(values) > 1 and len(values[-1]) == 1:
        values[-2] = np.concatenate([values[-2], values[-1]])
        values.pop()
    return values


def batch_weights(groups):
    unique, counts = np.unique(groups, return_counts=True)
    sizes = dict(zip(unique.tolist(), counts.tolist()))
    return np.asarray([len(groups) / (len(unique) * sizes[int(group)]) for group in groups])


def classification_metrics(target, prediction, weights=None):
    if weights is None:
        weights = np.ones(len(target))
    confusion = np.zeros((4, 4), dtype=np.float64)
    np.add.at(confusion, (target, prediction), weights)
    support = confusion.sum(axis=1)
    positive = np.diag(confusion)
    recall = np.divide(positive, support, out=np.zeros(4), where=support > 0)
    predicted = confusion.sum(axis=0)
    precision = np.divide(positive, predicted, out=np.zeros(4), where=predicted > 0)
    f1 = np.divide(2 * recall * precision, recall + precision, out=np.zeros(4), where=recall + precision > 0)
    return {"n_records": len(target), "accuracy": float(positive.sum() / max(weights.sum(), 1e-12)),
            "balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean()),
            "class_order": CLASSES, "class_accuracy": dict(zip(CLASSES, recall.tolist())),
            "class_precision": dict(zip(CLASSES, precision.tolist())),
            "class_f1": dict(zip(CLASSES, f1.tolist())), "support": support.tolist(),
            "confusion_matrix": confusion.tolist()}


@torch.inference_mode()
def evaluate(model, bank, indices, norm, y, groups, batch_size):
    model.eval()
    outputs = np.empty((4, len(indices), 4), dtype=np.float32)
    losses = np.empty((4, len(indices)), dtype=np.float32)
    rows = []
    for prefix in range(4):
        offset = 0
        for selected in chunks(indices, batch_size):
            audio, accel, level, target = bank.batch(selected, prefix, norm, fusion=model.fusion)
            logits = model(audio, accel, level)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Nonfinite evaluation logits")
            outputs[prefix, offset:offset + len(selected)] = logits.cpu().numpy()
            losses[prefix, offset:offset + len(selected)] = F.cross_entropy(logits, target, reduction="none").cpu().numpy()
            offset += len(selected)
        prediction = np.argmax(outputs[prefix], axis=1)
        weights = batch_weights(groups[indices])
        rows.append({"prefix_seconds": PREFIX_SECONDS[prefix],
                     "cross_entropy": float(losses[prefix].mean()),
                     "batch_balanced_cross_entropy": float(np.average(losses[prefix], weights=weights)),
                     "metrics": classification_metrics(y[indices], prediction),
                     "batch_balanced_metrics": classification_metrics(y[indices], prediction, weights)})
    return rows, outputs


def weighted_validation_loss(rows):
    return float(np.mean([row["batch_balanced_cross_entropy"] for row in rows]))


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def preserve_incomplete_attempt(directory):
    known = ["best.pt", "history.json", "norm.npz", "norm.json", "split.json", "result.json",
             "test_outputs.npz", "predictions.csv", "failure.json", "run.json"]
    existing = [directory / name for name in known if (directory / name).exists()]
    if not existing:
        return
    archive = directory / ("interrupted_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    archive.mkdir()
    for path in existing:
        path.rename(archive / path.name)


def save_predictions(directory, branch, fold, indices, logits, records, y):
    fields = ["branch", "fold", "prefix_seconds", "feature_row", "batch_id", "record_id", "sample_index",
              "true_surface", "predicted_surface", *["logit_" + label for label in CLASSES]]
    with open(directory / "predictions.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for prefix, seconds in enumerate(PREFIX_SECONDS):
            prediction = logits[prefix].argmax(axis=1)
            for position, index in enumerate(indices):
                record = records[int(index)]
                row = {"branch": branch, "fold": fold, "prefix_seconds": seconds, "feature_row": int(index),
                       "batch_id": record["batch_id"], "record_id": record["record_id"],
                       "sample_index": record.get("sample_index"), "true_surface": CLASSES[int(y[index])],
                       "predicted_surface": CLASSES[int(prediction[position])]}
                row.update({"logit_" + label: float(logits[prefix, position, column]) for column, label in enumerate(CLASSES)})
                writer.writerow(row)


def run_fold(args, branch, fold, arrays, records, manifest, lookup, hashes, bank,
             environment, source_hashes, config, run_signature):
    directory = args.output / branch / f"fold_{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    completed_path = directory / "COMPLETED.json"
    if completed_path.is_file():
        marker = load_json(completed_path)
        if marker.get("run_signature") != run_signature:
            raise ValueError(f"Completed fold uses a different configuration/cache/source: {directory}; use a new output directory")
        if not (directory / "result.json").is_file() or not (directory / "test_outputs.npz").is_file():
            raise ValueError(f"Incomplete completed-fold artifacts: {directory}")
        if sha256_file(directory / "best.pt") != marker.get("checkpoint_sha256"):
            raise ValueError(f"Completed checkpoint hash mismatch: {directory}")
        print(f"RESUME: verified completed {branch} fold {fold}; skipping training/test evaluation", flush=True)
        return load_json(directory / "result.json")
    preserve_incomplete_attempt(directory)
    fold_seed = args.seed + fold * 1009 + (100000 if branch == "fusion" else 0)
    set_seed(fold_seed)
    rng = np.random.default_rng(fold_seed)
    y, groups = np.asarray(arrays["y"]), np.asarray(arrays["group"])
    train, validation, test = split_indices(groups, lookup, fold)
    split = {"fold_id": fold, "class_order": CLASSES, "train_indices": train.tolist(),
             "val_indices": validation.tolist(), "test_indices": test.tolist(),
             "train_groups": np.unique(groups[train]).tolist(), "val_groups": np.unique(groups[validation]).tolist(),
             "test_groups": np.unique(groups[test]).tolist(),
             "train_batches": [lookup[int(group)]["batch_id"] for group in np.unique(groups[train])],
             "val_batches": [lookup[int(group)]["batch_id"] for group in np.unique(groups[validation])],
             "test_batches": [lookup[int(group)]["batch_id"] for group in np.unique(groups[test])],
             "validation_subset": "full validation set at every epoch", "test_rule": "evaluate after selecting best checkpoint only"}
    write_json(directory / "split.json", split)
    normalization = fit_normalization(arrays, train)
    np.savez(directory / "norm.npz", **normalization)
    norm_json = {key: value.tolist() for key, value in normalization.items()}
    norm_json.update({"fitted_on": "training_batches_only", "training_groups": split["train_groups"],
                      "weighting": "equal total weight per training batch",
                      "audio_statistics": "per-frequency population moments over training 3-second time frames",
                      "accel_statistics": "per-channel population moments over training 3-second causal features",
                      "level_statistics": "one common scalar mean/std across all four training prefixes",
                      "audio_log_base": 10, "level_log_base": 10, "minimum_std": 1e-6})
    write_json(directory / "norm.json", norm_json)
    norm_device = {key: torch.as_tensor(value, device=bank.device) for key, value in normalization.items()}
    model = TinyVibePlace(fusion=branch == "fusion").to(bank.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                                         patience=2, threshold=1e-4, min_lr=1e-6)
    started = time.monotonic()
    base = {"trained": True, "architecture": model.configuration(), "config": config,
            "state_dict_format": "torch_named_layers", "branch": branch, "fusion": model.fusion,
            "fold_id": fold, "class_order": CLASSES, "classes": CLASSES,
            "seed": fold_seed, "base_seed": args.seed, "precision": "float32",
            "train_indices": train.tolist(), "val_indices": validation.tolist(), "test_indices": test.tolist(),
            "train_groups": split["train_groups"], "val_groups": split["val_groups"], "test_groups": split["test_groups"],
            "norm": norm_json, "norm_path": str((directory / "norm.npz").resolve()),
            "norm_json_path": str((directory / "norm.json").resolve()),
            "split_path": str((directory / "split.json").resolve()),
            "features_directory": str(args.features.resolve()), "feature_hashes": hashes,
            "cache_manifest": manifest, "source_hashes": source_hashes, "environment": environment,
            "run_signature": run_signature, "selection_criterion": "minimum full-validation mean batch-balanced cross-entropy over four prefixes",
            "mobile_candidate_fixed_in_advance": branch == "fusion" and fold == 0,
            "test_used_for_selection": False}
    write_json(directory / "run.json", {key: value for key, value in base.items() if key not in ("norm", "cache_manifest", "train_indices", "val_indices", "test_indices")})
    history = []
    best_loss, best_epoch, waiting = float("inf"), 0, 0
    print(f"START {branch} fold {fold}: train={len(train)}, val={len(validation)}, test={len(test)}, seed={fold_seed}", flush=True)
    try:
        for epoch in range(1, args.max_epochs + 1):
            epoch_start = time.monotonic()
            model.train()
            epoch_indices, per_group = balanced_epoch_indices(train, groups, rng)
            total_loss, correct, observed = 0.0, 0, 0
            prefix_batches = collections.Counter()
            prefix_records = collections.Counter()
            for selected in chunks(epoch_indices, args.batch_size):
                prefix = int(rng.integers(0, 4))
                prefix_batches[str(PREFIX_SECONDS[prefix])] += 1
                prefix_records[str(PREFIX_SECONDS[prefix])] += len(selected)
                audio, accel, level, target = bank.batch(selected, prefix, norm_device, fusion=model.fusion, augment=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(audio, accel, level)
                loss = F.cross_entropy(logits, target)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
                optimizer.step()
                total_loss += float(loss.detach()) * len(selected)
                correct += int((logits.argmax(dim=1) == target).sum())
                observed += len(selected)
            validation_rows, _ = evaluate(model, bank, validation, norm_device, y, groups, args.batch_size)
            validation_loss = weighted_validation_loss(validation_rows)
            validation_macro_f1 = float(np.mean([row["batch_balanced_metrics"]["macro_f1"] for row in validation_rows]))
            learning_rate_before_step = optimizer.param_groups[0]["lr"]
            scheduler.step(validation_loss)
            improved = validation_loss < best_loss - CHECKPOINT_MIN_DELTA
            if improved:
                best_loss, best_epoch, waiting = validation_loss, epoch, 0
                checkpoint = dict(base, state_dict=cpu_state(model), selected_epoch=epoch,
                                  epochs_completed=epoch, best_validation_loss=best_loss,
                                  best_validation=validation_rows, completed_at_utc=None,
                                  training_complete=False)
                save_checkpoint(directory / "best.pt", checkpoint)
            else:
                waiting += 1
            row = {"epoch": epoch, "train_cross_entropy": total_loss / observed,
                   "train_accuracy_augmented": correct / observed, "train_records_including_resampling": observed,
                   "records_per_training_batch": per_group, "prefix_minibatch_counts": dict(prefix_batches),
                   "prefix_record_counts": dict(prefix_records), "validation_mean_cross_entropy": validation_loss,
                   "validation_mean_macro_f1": validation_macro_f1, "validation_by_prefix": validation_rows,
                   "learning_rate_used": learning_rate_before_step, "learning_rate_next": optimizer.param_groups[0]["lr"],
                   "selected_as_best": improved, "best_epoch": best_epoch, "early_stop_wait": waiting,
                   "elapsed_epoch_seconds": time.monotonic() - epoch_start}
            history.append(row)
            write_json(directory / "history.json", history)
            print(f"{branch} fold={fold} epoch={epoch:02d}/{args.max_epochs} "
                  f"train_ce={row['train_cross_entropy']:.5f} val_ce={validation_loss:.5f} "
                  f"val_mF1={validation_macro_f1:.4f} best={best_epoch} lr={learning_rate_before_step:.3g} "
                  f"seconds={row['elapsed_epoch_seconds']:.1f}", flush=True)
            if waiting >= args.patience:
                break
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        # Test data are first evaluated only after the validation-selected model is fixed.
        test_metrics, test_logits = evaluate(model, bank, test, norm_device, y, groups, args.batch_size)
        checkpoint["epochs_completed"] = len(history)
        checkpoint["training_complete"] = True
        checkpoint["completed_at_utc"] = now()
        checkpoint["early_stopped"] = len(history) < args.max_epochs
        save_checkpoint(directory / "best.pt", checkpoint)
        np.savez_compressed(directory / "test_outputs.npz", indices=test, y=y[test], groups=groups[test],
                            logits=test_logits, prefix_seconds=np.asarray(PREFIX_SECONDS), class_order=np.asarray(CLASSES))
        save_predictions(directory, branch, fold, test, test_logits, records, y)
        held_out_batches = []
        for group in np.unique(groups[test]):
            mask = groups[test] == group
            batch = lookup[int(group)]
            held_out_batches.append({"group": int(group), "batch_id": batch["batch_id"], "surface": batch["surface"],
                                     "n_records": int(mask.sum()),
                                     "prefix_accuracy": {str(seconds): float(np.mean(test_logits[prefix, mask].argmax(axis=1) == y[test][mask]))
                                                         for prefix, seconds in enumerate(PREFIX_SECONDS)},
                                     "prefix_predicted_counts": {str(seconds): {label: int(np.sum(test_logits[prefix, mask].argmax(axis=1) == index))
                                                                                 for index, label in enumerate(CLASSES)}
                                                                 for prefix, seconds in enumerate(PREFIX_SECONDS)}})
        result = {"branch": branch, "fold_id": fold, "class_order": CLASSES, "seed": fold_seed,
                  "run_signature": run_signature, "trained": True, "training_complete": True,
                  "selected_epoch": best_epoch, "epochs_completed": len(history),
                  "early_stopped": len(history) < args.max_epochs, "best_validation_loss": best_loss,
                  "best_validation": checkpoint["best_validation"], "test_by_prefix": test_metrics,
                  "held_out_batches": held_out_batches, "split": split,
                  "mobile_candidate_fixed_in_advance": branch == "fusion" and fold == 0,
                  "checkpoint_path": str((directory / "best.pt").resolve()),
                  "checkpoint_sha256": sha256_file(directory / "best.pt"),
                  "feature_hashes": hashes, "source_hashes": source_hashes,
                  "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                  "elapsed_fold_seconds": time.monotonic() - started, "finished_at_utc": now()}
        write_json(directory / "result.json", result)
        # This is the final commit marker. Consumers must wait for it before export.
        write_json(completed_path, {"branch": branch, "fold_id": fold, "run_signature": run_signature,
                                    "checkpoint_sha256": result["checkpoint_sha256"],
                                    "result_sha256": sha256_file(directory / "result.json"),
                                    "test_outputs_sha256": sha256_file(directory / "test_outputs.npz"),
                                    "finished_at_utc": result["finished_at_utc"]})
        print(f"COMPLETED {branch} fold {fold}: best_epoch={best_epoch}, marker={completed_path}", flush=True)
        return result
    except Exception as error:
        write_json(directory / "failure.json", {"time_utc": now(), "exception_type": type(error).__name__,
                                                "message": str(error), "epochs_finished": len(history),
                                                "run_signature": run_signature})
        raise
    finally:
        del model, optimizer, scheduler
        if bank.device.type == "cuda":
            torch.cuda.empty_cache()


def aggregate_completed(args, environment, config, hashes, source_hashes, run_signature):
    branch_results, all_folds = {}, []
    for branch in args.branches:
        fold_results, outputs = [], []
        for fold in args.folds:
            directory = args.output / branch / f"fold_{fold}"
            if not (directory / "COMPLETED.json").is_file():
                continue
            marker = load_json(directory / "COMPLETED.json")
            if marker.get("run_signature") != run_signature:
                raise ValueError(f"Cannot aggregate mismatched completed fold: {directory}")
            fold_results.append(load_json(directory / "result.json"))
            with np.load(directory / "test_outputs.npz", allow_pickle=False) as source:
                outputs.append({name: source[name].copy() for name in ("indices", "y", "groups", "logits")})
        if not outputs:
            continue
        indices = np.concatenate([value["indices"] for value in outputs])
        if len(np.unique(indices)) != len(indices):
            raise ValueError("A record occurs in more than one held-out fold")
        target = np.concatenate([value["y"] for value in outputs])
        groups = np.concatenate([value["groups"] for value in outputs])
        logits = np.concatenate([value["logits"] for value in outputs], axis=1)
        prefix_results = []
        for prefix, seconds in enumerate(PREFIX_SECONDS):
            prediction = logits[prefix].argmax(axis=1)
            prefix_results.append({"prefix_seconds": seconds, "pooled_metrics": classification_metrics(target, prediction),
                                   "pooled_batch_balanced_metrics": classification_metrics(target, prediction, batch_weights(groups))})
        completed_folds = [item["fold_id"] for item in fold_results]
        branch_results[branch] = {"completed_folds": completed_folds, "complete_four_fold_evaluation": set(completed_folds) == {0, 1, 2, 3},
                                  "held_out_records": len(indices), "held_out_groups": len(np.unique(groups)),
                                  "prefix_results": prefix_results}
        all_folds.extend(fold_results)
    aggregate = {"protocol": "vibeplace-grouped-cnn-v1", "updated_at_utc": now(), "run_signature": run_signature,
                 "environment": environment, "config": config, "class_order": CLASSES,
                 "feature_hashes": hashes, "source_hashes": source_hashes, "branches": branch_results,
                 "fold_results": all_folds, "mobile_candidate": {"branch": "fusion", "fold_id": 0,
                     "selection": "fixed before CNN test results; no test-based checkpoint, branch or fold selection"},
                 "comparison_note": "Existing ridge probe used ~100 records/batch; this CNN uses all valid records. Raw changes are not a paired model-only gain estimate."}
    write_json(args.output / "aggregate.json", aggregate)
    write_report(aggregate, args.output)


def write_report(aggregate, output):
    env, config = aggregate["environment"], aggregate["config"]
    lines = ["# VibePlace grouped CNN training", "",
             f"Host `{env['hostname']}`; GPU `{env['gpu_name']}`; PyTorch `{env['torch']}`; CUDA `{env['cuda_runtime']}`.", "",
             "Labels: bed, desk, shelf, sofa, obtained from corrected source-archive provenance. "
             "The original metadata surface label (a), filenames, dates and orientation labels are not inputs.", "",
             "Each surface's four batches are ordered by recorded UTC. Fold i tests batch rank i, "
             "validates rank (i+1) mod 4, and trains the remaining two ranks. Each batch remains whole. "
             "Continuous records within a batch share contact conditions and are correlated repeats.", "",
             f"Training uses all valid cached records, shared weights across {PREFIX_SECONDS} s, "
             "and one uniformly random prefix per minibatch. Every training batch contributes equal "
             "records per epoch (resampling smaller groups where necessary). Validation uses every "
             "validation record and all four prefixes at every epoch.", "",
             "Audio is prefix-only log10 band power; level is the corresponding log10 RMS. Acceleration "
             "uses causal preprocessing from the feature manifest, with pre-vibration gravity removal. "
             "Mean/std are fitted solely on training groups: audio per frequency over 3 s, acceleration "
             "per channel over 3 s, and one common scalar level mean/std over the four prefixes. "
             "Global training statistics are constants at inference; no test-record future frames "
             "are used in a prefix. All stored normalization is included in each checkpoint.", "",
             "Audio/level augmentation applies the same random ±3 dB amplitude gain before normalization. "
             "No synthetic phone rotation is used. Convolutional blocks use ReLU6 and BN epsilon .001; "
             "padding follows TensorFlow SAME and frequency flattening follows Keras NHWC order.", "",
             f"AdamW: learning rate 0.001, weight decay 0.0001, batch size {config['batch_size']}, "
             f"max epochs {config['max_epochs']}, early-stop patience {config['patience']}. "
             "ReduceLROnPlateau monitors the mean batch-balanced validation cross-entropy over four "
             "prefixes. The minimum of that same loss selects the checkpoint. Test data are evaluated "
             "only after checkpoint selection. Base seed " + str(config["seed"]) + ". FP32, no AMP/TF32.", "",
             "## Available held-out results", "",
             "Results below summarize completed folds only. Full four-fold status is stated explicitly; "
             "partial results are not a completed cross-validation estimate.", "",
             "| Branch | Completed folds | Held-out groups | Full four-fold evaluation |",
             "|---|---|---:|---|"]
    for branch, result in aggregate["branches"].items():
        lines.append(f"| {branch} | {result['completed_folds']} | {result['held_out_groups']} | {result['complete_four_fold_evaluation']} |")
    lines.extend(["", "BA is macro recall across four classes. Primary batch-balanced metrics give "
                  "each held-out batch equal total weight; raw pooled metrics are descriptive.", "",
                  "| Branch | Prefix (s) | Batch-balanced BA | Batch-balanced macro-F1 | Raw pooled accuracy |",
                  "|---|---:|---:|---:|---:|"])
    for branch, result in aggregate["branches"].items():
        for row in result["prefix_results"]:
            weighted, pooled = row["pooled_batch_balanced_metrics"], row["pooled_metrics"]
            lines.append(f"| {branch} | {row['prefix_seconds']:g} | {weighted['balanced_accuracy']:.4f} | "
                         f"{weighted['macro_f1']:.4f} | {pooled['accuracy']:.4f} |")
    lines.extend(["", "## Selected checkpoints", "",
                  "| Branch | Fold | Best epoch | Epochs completed | Best validation mean CE |",
                  "|---|---:|---:|---:|---:|"])
    for fold in aggregate["fold_results"]:
        lines.append(f"| {fold['branch']} | {fold['fold_id']} | {fold['selected_epoch']} | {fold['epochs_completed']} | {fold['best_validation_loss']:.5f} |")
    lines.extend(["", "The mobile candidate is **fusion / fold 0**, fixed before these test results. "
                  "Its training excludes fold-0 test and validation groups. This training script does "
                  "not choose a deployment checkpoint by test score and does not export TFLite.", "",
                  "Per-fold folders contain `best.pt`, `norm.npz`, `norm.json`, `split.json`, "
                  "`history.json`, `result.json`, `predictions.csv`, `test_outputs.npz`, and finally "
                  "`COMPLETED.json`. The completion marker is written after artifact finalization; "
                  "export consumers must wait for that marker. Resume verifies cache/config/source "
                  "signatures and skips completed folds. Incomplete attempts are preserved before retraining.", "",
                  "## Limits", "",
                  "This is exploratory evaluation of 16 collection groups, already inspected during "
                  "architecture development. Batch identity may co-vary with date, room, orientation "
                  "and environmental sound. No independent-record confidence intervals or significance "
                  "claims are justified by the thousands of repeats. No unseen-surface examples "
                  "establish open-set rejection reliability; logits are uncalibrated scores.", "",
                  "The earlier ridge baseline used roughly 100 sampled records per batch; these CNN "
                  "results use all valid records. Direct numerical differences combine sampling, "
                  "preprocessing and model changes and cannot isolate model improvement. Compare paired "
                  "records or a common protocol for that claim.", "",
                  "Prefix accuracy does not measure adaptive stopping, phone energy or end-to-end "
                  "measurement latency. Laboratory GPU training time is recorded for provenance and "
                  "does not establish phone inference speed. TFLite numerical checks and physical "
                  "phone validation belong to the subsequent export/deployment step.", ""])
    temporary = output / "report.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, output / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--folds", default="0,1,2,3")
    parser.add_argument("--branches", default="audio,fusion")
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Research training must run on the authorized laboratory Linux host; Windows execution is disabled.")
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required for this FP32 training run; CPU fallback is disabled.")
    args.folds = [int(value) for value in args.folds.split(",")]
    args.branches = [value.strip() for value in args.branches.split(",")]
    if not args.folds or len(set(args.folds)) != len(args.folds) or any(fold not in range(4) for fold in args.folds):
        parser.error("--folds must be distinct fold IDs from 0,1,2,3")
    if not args.branches or len(set(args.branches)) != len(args.branches) or any(branch not in ("audio", "fusion") for branch in args.branches):
        parser.error("--branches must be audio,fusion or fusion,audio, or one of these branches")
    if args.max_epochs < 1 or args.patience < 1 or args.batch_size < 2:
        parser.error("max-epochs/patience must be positive; batch-size must be >=2")
    args.features, args.output = args.features.resolve(), args.output.resolve()
    if args.features == args.output:
        parser.error("Feature input and results output must be separate directories")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    script_dir = Path(__file__).resolve().parent
    source_hashes = {name: sha256_file(script_dir / name) for name in
                     ("train_cnn.py", "torch_mobile_model.py", "mobile_model.py") if (script_dir / name).is_file()}
    protocol_path = script_dir / "training_protocol_v1.json"
    if protocol_path.is_file():
        source_hashes["training_protocol_v1.json"] = sha256_file(protocol_path)
    config = {"architecture_version": ARCHITECTURE_VERSION, "max_epochs": args.max_epochs,
              "patience": args.patience, "batch_size": args.batch_size, "seed": args.seed,
              "prefix_seconds": PREFIX_SECONDS, "audio_prefix_frames": AUDIO_FRAMES,
              "accel_prefix_samples": ACCEL_SAMPLES, "optimizer": "AdamW", "learning_rate": 0.001,
              "weight_decay": 0.0001, "gradient_clip_norm": 5.0, "audio_gain_db": [-3.0, 3.0],
              "precision": "float32", "amp": False, "tf32": False, "torch_threads": 4,
              "validation": "all records, all four prefixes, each epoch",
              "selection": "minimum mean batch-balanced validation CE over four prefixes",
              "selection_min_delta": CHECKPOINT_MIN_DELTA,
              "scheduler": {"type": "ReduceLROnPlateau", "factor": 0.5, "patience": 2, "min_lr": 1e-6},
              "normalization": "training groups only; equal batch weight",
              "sampler": "equal records per training group; upsample smaller groups to largest group count",
              "mobile_candidate": {"branch": "fusion", "fold_id": 0, "fixed_before_test_results": True}}
    environment = {"started_at_utc": now(), "hostname": socket.gethostname(), "platform": platform.platform(),
                   "python": sys.version, "numpy": np.__version__, "torch": str(torch.__version__),
                   "cuda_runtime": str(torch.version.cuda), "cudnn": torch.backends.cudnn.version(),
                   "gpu_name": torch.cuda.get_device_name(0), "gpu_capability": list(torch.cuda.get_device_capability(0)),
                   "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                   "command": sys.argv, "working_directory": os.getcwd(), "source_hashes": source_hashes,
                   "deterministic_algorithms": True, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                   "runtime_note": "Laboratory training/evaluation runtime; not phone latency or a cross-host performance result"}
    write_json(args.output / "environment.json", environment)
    write_json(args.output / "configuration.json", config)
    arrays, records, manifest, lookup, hashes = load_features(args.features)
    run_signature = signature({"config": config, "feature_hashes": hashes, "source_hashes": source_hashes})
    write_json(args.output / "feature_hashes.json", hashes)
    bank = FeatureBank(arrays, device)
    for branch in args.branches:
        for fold in args.folds:
            run_fold(args, branch, fold, arrays, records, manifest, lookup, hashes, bank,
                     environment, source_hashes, config, run_signature)
            aggregate_completed(args, environment, config, hashes, source_hashes, run_signature)
    environment["finished_at_utc"] = now()
    write_json(args.output / "environment.json", environment)
    aggregate_completed(args, environment, config, hashes, source_hashes, run_signature)
    print(f"All requested folds completed. Report: {args.output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()

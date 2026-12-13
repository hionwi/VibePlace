#!/usr/bin/env python3
"""Frozen, group-separated nested CV for fresh seven-class Transformers.

Run on laboratory Linux only. Every final outer model is selected and freshly
refitted before any outer predictions are computed. Completed jobs are resumable
only when protocol, source and input hashes match. Incomplete attempts are kept.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import socket
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch
from torch.nn import functional as F

from surface_transformer import SurfaceTransformer, PRESETS, preset_config

VERSION = "vibeplace-transformer-nested-training-v1"
CANDIDATES = ("ft32", "ft64", "spectral64", "hybrid64")
EXPECTED_CLASSES = ["bed", "clothes", "computerIron", "desk", "plasticChair", "sofa", "stone"]
EXCLUDED_RECORD = "20260926T212624035Z_c32dfaf3-fbe2-4f25-8249-71749839a0bf"
SETTINGS = {"maximum_epochs": 30, "patience": 6, "batch_size": 128,
            "learning_rate": 0.001, "weight_decay": 0.01, "label_smoothing": 0.05,
            "gradient_clip_norm": 5.0, "seed_base": 20261007, "normalization_clip": 8.0,
            "normalization_std_floor": 1e-6, "optimizer": "AdamW", "schedule": "constant"}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_torch(path, value):
    temporary = Path(path).with_name(Path(path).name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def chunks(indices, size=128):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def group_weights(groups):
    unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return (len(groups) / (len(unique) * counts[inverse])).astype(np.float32)


def metrics(y, logits, groups, classes=EXPECTED_CLASSES):
    prediction = np.asarray(logits).argmax(1)
    logits64 = np.asarray(logits, dtype=np.float64)
    logdenom = np.log(np.exp(logits64 - logits64.max(1, keepdims=True)).sum(1)) + logits64.max(1)
    losses = logdenom - logits64[np.arange(len(y)), y]
    correct = y == prediction
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(confusion, (y, prediction), 1)
    per_class = []
    for c, name in enumerate(classes):
        support = int(confusion[c].sum())
        predicted = int(confusion[:, c].sum())
        tp = int(confusion[c, c])
        recall = tp / support if support else None
        precision = tp / predicted if predicted else 0.0
        f1 = 2 * tp / (support + predicted) if support + predicted else 0.0
        per_class.append({"class_index": c, "surface": name, "records": support,
                          "recall": recall, "precision": precision, "f1": f1})
    per_group = []
    for group in np.unique(groups):
        selected = groups == group
        group_y = np.unique(y[selected])
        if len(group_y) != 1:
            raise ValueError("A physical placement group contains mixed surface labels")
        per_group.append({"group": int(group), "pose": int(group % 4),
                          "class_index": int(group_y[0]), "surface": classes[int(group_y[0])],
                          "records": int(selected.sum()), "accuracy": float(correct[selected].mean()),
                          "cross_entropy": float(losses[selected].mean())})
    present = [row for row in per_class if row["records"]]
    return {"records": len(y), "groups": len(per_group), "accuracy": float(correct.mean()),
            "micro_accuracy": float(correct.mean()),
            "group_balanced_accuracy": float(np.mean([r["accuracy"] for r in per_group])),
            "cross_entropy": float(losses.mean()),
            "group_balanced_cross_entropy": float(np.mean([r["cross_entropy"] for r in per_group])),
            "macro_class_recall": float(np.mean([r["recall"] for r in present])),
            "macro_f1": float(np.mean([r["f1"] for r in present])),
            "confusion_matrix": confusion.tolist(), "per_class": per_class, "per_group": per_group}


def better(score, incumbent):
    if incumbent is None:
        return True
    return (-score["group_balanced_accuracy"], score["group_balanced_cross_entropy"]) < (
        -incumbent["group_balanced_accuracy"], incumbent["group_balanced_cross_entropy"])


def load_cache(directory, protocol):
    manifest = read_json(directory / "manifest.json")
    if manifest.get("status") != "complete" or manifest.get("classes") != EXPECTED_CLASSES:
        raise ValueError("Cache must be complete with the frozen seven-class order")
    if manifest.get("record_count") != 27999 or manifest.get("group_count") != 28:
        raise ValueError("Unexpected record or group count; inspect integrity before training")
    records = read_json(directory / "records.json")
    exclusions = read_json(directory / "exclusions.json")
    if len(exclusions) != 1 or exclusions[0]["record_id"] != EXCLUDED_RECORD:
        raise ValueError("Exclusions differ from the frozen protocol")
    hashes = {"manifest.json": digest(directory / "manifest.json")}
    for filename, key in (("records.json", "records_sha256"), ("exclusions.json", "exclusions_sha256")):
        actual = digest(directory / filename)
        if actual != manifest[key]:
            raise ValueError("Cache metadata integrity mismatch: " + filename)
        hashes[filename] = actual
    arrays = {}
    for name, info in manifest["arrays"].items():
        path = directory / info["file"]
        if path.parent.resolve() != directory.resolve():
            raise ValueError("Unsafe array path in cache manifest")
        actual = digest(path)
        if actual != info["sha256"]:
            raise ValueError("Cache array integrity mismatch: " + name)
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(array.shape) != info["shape"] or str(array.dtype) != info["dtype"]:
            raise ValueError("Array contract mismatch: " + name)
        arrays[name] = array
        hashes[path.name] = actual
    y, groups, pose = (np.asarray(arrays[name]) for name in ("y", "groups", "pose"))
    if len(records) != len(y) or len({row["record_id"] for row in records}) != len(y):
        raise ValueError("Record identities are not unique and complete")
    if not np.array_equal(groups, 4 * y + pose) or set(np.unique(groups)) != set(range(28)):
        raise ValueError("Group/pose/class mapping differs from protocol")
    if set(np.unique(pose)) != set(range(4)):
        raise ValueError("Unexpected pose identifiers")
    for i, row in enumerate(records):
        if row["row_index"] != i or row["class_index"] != y[i] or row["group"] != groups[i] or row["pose"] != pose[i]:
            raise ValueError("Record metadata does not align with feature rows")
    expected_shapes = {"audio": (27999, 64, 298), "accel": (27999, 600, 4), "tabular": (27999, 108)}
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            raise ValueError("Unexpected model input shape: " + name)
    if protocol["classes"] != EXPECTED_CLASSES or protocol["primary_test"]["expected_oof_rows"] != len(y):
        raise ValueError("Protocol/cache disagreement")
    return arrays, records, manifest, hashes


def fit_normalization(arrays, train):
    """Float64 population moments over only the specified training rows."""
    result = {}
    for name in ("audio", "accel", "tabular"):
        feature_count = arrays[name].shape[1] if name != "accel" else arrays[name].shape[2]
        total = np.zeros(feature_count, dtype=np.float64)
        total_square = np.zeros(feature_count, dtype=np.float64)
        count = 0
        for selected in chunks(train, 256):
            value = np.asarray(arrays[name][selected], dtype=np.float64)
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite training features")
            axes = (0, 2) if name == "audio" else ((0, 1) if name == "accel" else (0,))
            total += value.sum(axis=axes)
            total_square += (value * value).sum(axis=axes)
            count += len(selected) * (value.shape[2] if name == "audio" else (value.shape[1] if name == "accel" else 1))
        mean = total / count
        std = np.sqrt(np.maximum(total_square / count - mean ** 2, 0))
        result[name + "_mean"] = mean.astype(np.float32)
        result[name + "_std"] = np.maximum(std, SETTINGS["normalization_std_floor"]).astype(np.float32)
    return result


class FeatureBank:
    def __init__(self, arrays, device):
        self.device = device
        self.values = {}
        for name in ("audio", "accel", "tabular", "y"):
            # This is an immutable raw-feature copy. No statistics or predictions
            # are computed for excluded outer rows when the bank is allocated.
            value = np.array(arrays[name], copy=True)
            self.values[name] = torch.from_numpy(value).to(device)
        self.normalization = None

    def set_normalization(self, normalization):
        self.normalization = {key: torch.as_tensor(value, device=self.device) for key, value in normalization.items()}

    def batch(self, indices, model):
        selected = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        values = {"audio": None, "accel": None, "tabular": None}
        wanted = (["audio", "accel"] if model.uses_signals else []) + (["tabular"] if model.uses_tabular else [])
        for name in wanted:
            value = self.values[name][selected]
            mean, std = self.normalization[name + "_mean"], self.normalization[name + "_std"]
            if name == "audio":
                mean, std = mean[None, :, None], std[None, :, None]
            elif name == "accel":
                mean, std = mean[None, None, :], std[None, None, :]
            value = (value - mean) / std
            values[name] = torch.clamp(value, -SETTINGS["normalization_clip"], SETTINGS["normalization_clip"])
        return values, self.values["y"][selected]


@torch.inference_mode()
def evaluate(model, bank, indices, y, groups):
    model.eval()
    outputs = []
    for selected in chunks(indices, SETTINGS["batch_size"]):
        inputs, _ = bank.batch(selected, model)
        logits = model(**inputs)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Nonfinite evaluation logits")
        outputs.append(logits.cpu().numpy())
    logits = np.concatenate(outputs)
    return metrics(y[indices], logits, groups[indices]), logits


def train_epoch(model, optimizer, bank, train, weights, rng):
    model.train()
    order = rng.permutation(len(train))
    loss_total = 0.0
    weight_tensor = torch.as_tensor(weights, device=bank.device)
    for positions in chunks(order, SETTINGS["batch_size"]):
        selected = train[positions]
        inputs, target = bank.batch(selected, model)
        optimizer.zero_grad(set_to_none=True)
        logits = model(**inputs)
        loss = (F.cross_entropy(logits, target, reduction="none", label_smoothing=SETTINGS["label_smoothing"])
                * weight_tensor[torch.as_tensor(positions, device=bank.device)]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), SETTINGS["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        loss_total += float(loss.detach()) * len(selected)
    return loss_total / len(train)


def marker(directory, name, signature, filenames, **extras):
    value = {"status": "complete", "completed_at_utc": now(), "run_signature": signature,
             "files": {filename: digest(directory / filename) for filename in filenames}, **extras}
    write_json(directory / name, value)
    return value


def verify_marker(directory, name, signature):
    path = directory / name
    if not path.exists():
        return None
    value = read_json(path)
    if value.get("status") != "complete" or value["run_signature"] != signature:
        raise ValueError("Completed job signature mismatch: " + str(path))
    for filename, expected in value["files"].items():
        if digest(directory / filename) != expected:
            raise ValueError("Completed artifact integrity mismatch: " + filename)
    return value


def preserve_incomplete(directory):
    if directory.exists() and any(directory.iterdir()):
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory.rename(directory.with_name(directory.name + ".incomplete-" + stamp))
    directory.mkdir(parents=True, exist_ok=True)


def split_description(train, validation, test, groups):
    result = {"train_indices": train.tolist(), "train_groups": np.unique(groups[train]).tolist(),
              "excluded_outer_indices": test.tolist(), "excluded_outer_groups": np.unique(groups[test]).tolist()}
    if validation is not None:
        result.update(validation_indices=validation.tolist(), validation_groups=np.unique(groups[validation]).tolist())
    else:
        result.update(test_indices=test.tolist(), test_groups=np.unique(groups[test]).tolist())
    return result


def make_checkpoint(model, norm, split, provenance, seed, epochs, **extra):
    return {"version": VERSION, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_config": dict(model.config), "architecture": model.configuration(),
            "normalization": {key: value.tolist() for key, value in norm.items()},
            "normalization_clip": SETTINGS["normalization_clip"], "split": split,
            "seed": seed, "epochs": epochs, "class_order": EXPECTED_CLASSES,
            **provenance, **extra}


def inner_job(args, outer, inner, candidate, arrays, bank, norm, provenance):
    directory = args.output / f"outer_{outer}" / f"inner_{inner}" / candidate
    signature = provenance["run_signature"]
    if verify_marker(directory, "COMPLETED.json", signature):
        print(f"RESUME outer={outer} inner={inner} candidate={candidate}", flush=True)
        return read_json(directory / "result.json")
    preserve_incomplete(directory)
    y, groups, pose = (np.asarray(arrays[name]) for name in ("y", "groups", "pose"))
    train = np.flatnonzero((pose != outer) & (pose != inner))
    validation, test = np.flatnonzero(pose == inner), np.flatnonzero(pose == outer)
    split = split_description(train, validation, test, groups)
    write_json(directory / "split.json", split)
    seed = SETTINGS["seed_base"] + outer * 100 + inner * 10
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = SurfaceTransformer(preset_config(candidate)).to(bank.device)
    bank.set_normalization(norm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"])
    weights = group_weights(groups[train])
    best_score, best_epoch, wait = None, 0, 0
    history = []
    started = time.monotonic()
    print(f"INNER_START outer={outer} inner={inner} candidate={candidate} train={len(train)} val={len(validation)}", flush=True)
    for epoch in range(1, SETTINGS["maximum_epochs"] + 1):
        epoch_started = time.monotonic()
        loss = train_epoch(model, optimizer, bank, train, weights, rng)
        score, logits = evaluate(model, bank, validation, y, groups)
        improved = better(score, best_score)
        if improved:
            best_score, best_epoch, wait = score, epoch, 0
            save_torch(directory / "best.pt", make_checkpoint(
                model, norm, split, provenance, seed, epoch, outer_pose=outer, inner_pose=inner,
                candidate=candidate, validation_metrics=score, outer_test_evaluated=False))
            np.savez_compressed(directory / "validation_outputs.npz", indices=validation, y=y[validation],
                                logits=logits, prediction=logits.argmax(1), groups=groups[validation], pose=pose[validation])
        else:
            wait += 1
        history.append({"epoch": epoch, "training_loss": loss, "validation_metrics": score,
                        "improved": improved, "seconds": time.monotonic() - epoch_started})
        write_json(directory / "history.json", history)
        print(f"INNER outer={outer} inner={inner} candidate={candidate} epoch={epoch} "
              f"loss={loss:.5f} val_group_acc={score['group_balanced_accuracy']:.6f} "
              f"best_epoch={best_epoch} seconds={history[-1]['seconds']:.1f}", flush=True)
        if wait >= SETTINGS["patience"]:
            break
    result = {"outer_pose": outer, "inner_pose": inner, "candidate": candidate, "seed": seed,
              "best_epoch": best_epoch, "parameter_count": model.learned_parameter_count(),
              "validation_metrics": best_score, "epochs_run": len(history), "elapsed_seconds": time.monotonic() - started,
              "outer_test_evaluated": False, "run_signature": signature}
    write_json(directory / "result.json", result)
    marker(directory, "COMPLETED.json", signature,
           ["best.pt", "validation_outputs.npz", "history.json", "result.json", "split.json"])
    del model, optimizer
    return result


def select_outer(args, outer, results, provenance):
    candidates = []
    for candidate in CANDIDATES:
        jobs = [row for row in results if row["candidate"] == candidate]
        if len(jobs) != 3 or {r["inner_pose"] for r in jobs} != set(range(4)) - {outer}:
            raise ValueError("Incomplete nested candidate jobs")
        candidates.append({"candidate": candidate,
                           "mean_group_accuracy": float(np.mean([r["validation_metrics"]["group_balanced_accuracy"] for r in jobs])),
                           "mean_group_cross_entropy": float(np.mean([r["validation_metrics"]["group_balanced_cross_entropy"] for r in jobs])),
                           "parameter_count": jobs[0]["parameter_count"],
                           "best_inner_epochs": [row["best_epoch"] for row in sorted(jobs, key=lambda r: r["inner_pose"])]})
    winner = min(candidates, key=lambda row: (-row["mean_group_accuracy"], row["mean_group_cross_entropy"],
                                            row["parameter_count"], row["candidate"]))
    selection = {"outer_pose": outer, "candidates": candidates, "selected_candidate": winner["candidate"],
                 "refit_epochs": int(math.ceil(float(np.median(winner["best_inner_epochs"])))),
                 "final_seed": SETTINGS["seed_base"] + outer * 100 + 99,
                 "outer_test_evaluated": False, **provenance}
    path = args.output / f"outer_{outer}" / "selection.json"
    if path.exists() and read_json(path) != selection:
        raise ValueError("Saved outer selection differs from completed inner evidence")
    write_json(path, selection)
    return selection


def refit_outer(args, outer, selection, arrays, bank, norm, provenance):
    directory = args.output / f"outer_{outer}"
    signature = provenance["run_signature"]
    if verify_marker(directory, "REFIT_COMPLETED.json", signature):
        return
    y, groups, pose = (np.asarray(arrays[name]) for name in ("y", "groups", "pose"))
    train, test = np.flatnonzero(pose != outer), np.flatnonzero(pose == outer)
    split = split_description(train, None, test, groups)
    write_json(directory / "refit_split.json", split)
    np.savez(directory / "final_norm.npz", **norm)
    seed = selection["final_seed"]
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = SurfaceTransformer(preset_config(selection["selected_candidate"])).to(bank.device)
    bank.set_normalization(norm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"])
    weights, history = group_weights(groups[train]), []
    print(f"REFIT_START outer={outer} candidate={selection['selected_candidate']} epochs={selection['refit_epochs']}", flush=True)
    for epoch in range(1, selection["refit_epochs"] + 1):
        started = time.monotonic()
        loss = train_epoch(model, optimizer, bank, train, weights, rng)
        history.append({"epoch": epoch, "training_loss": loss, "seconds": time.monotonic() - started})
        write_json(directory / "refit_history.json", history)
        print(f"REFIT outer={outer} epoch={epoch} loss={loss:.5f} seconds={history[-1]['seconds']:.1f} TEST_SEALED", flush=True)
    save_torch(directory / "final.pt", make_checkpoint(
        model, norm, split, provenance, seed, selection["refit_epochs"], outer_pose=outer,
        candidate=selection["selected_candidate"], outer_test_evaluated=False,
        selection_sha256=digest(directory / "selection.json"), normalization_fitted_on="21 outer development groups only"))
    marker(directory, "REFIT_COMPLETED.json", signature,
           ["final.pt", "selection.json", "final_norm.npz", "refit_history.json", "refit_split.json"])
    del model, optimizer


def seal_final_models(args, signature):
    seals = {}
    for outer in range(4):
        directory = args.output / f"outer_{outer}"
        for inner in range(4):
            if inner == outer:
                continue
            for candidate in CANDIDATES:
                if not verify_marker(directory / f"inner_{inner}" / candidate, "COMPLETED.json", signature):
                    raise ValueError("An inner job is not completed")
        if not verify_marker(directory, "REFIT_COMPLETED.json", signature):
            raise ValueError("An outer refit is not completed")
        seals[str(outer)] = {name: digest(directory / name) for name in ("final.pt", "selection.json", "REFIT_COMPLETED.json")}
    path = args.output / "FINAL_MODELS_SEALED.json"
    if path.exists():
        old = read_json(path)
        if old["run_signature"] != signature or old["outer_artifacts"] != seals:
            raise ValueError("Sealed final models have changed")
    else:
        write_json(path, {"sealed_at_utc": now(), "run_signature": signature, "inner_jobs_complete": 48,
                          "outer_refits_complete": 4, "outer_tests_evaluated_at_sealing": False, "outer_artifacts": seals})


def evaluate_all_outer(args, arrays, bank, provenance):
    signature = provenance["run_signature"]
    seal_final_models(args, signature)
    if verify_marker(args.output, "COMPLETED.json", signature):
        print("RESUME complete outer evaluation", flush=True)
        return read_json(args.output / "metrics.json")
    y, groups, pose = (np.asarray(arrays[name]) for name in ("y", "groups", "pose"))
    all_logits = np.full((len(y), 7), np.nan, dtype=np.float32)
    assigned = np.zeros(len(y), dtype=np.int64)
    folds = []
    print("ALL_48_INNER_JOBS_AND_4_REFITS_COMPLETE: opening sealed outer tests", flush=True)
    for outer in range(4):
        directory = args.output / f"outer_{outer}"
        checkpoint = torch.load(directory / "final.pt", map_location="cpu", weights_only=True)
        if checkpoint["run_signature"] != signature:
            raise ValueError("Final checkpoint run signature mismatch")
        model = SurfaceTransformer(checkpoint["model_config"]).to(bank.device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        norm = {key: np.asarray(value, dtype=np.float32) for key, value in checkpoint["normalization"].items()}
        bank.set_normalization(norm)
        test = np.flatnonzero(pose == outer)
        if checkpoint["split"]["test_indices"] != test.tolist():
            raise ValueError("Final checkpoint test split mismatch")
        score, logits = evaluate(model, bank, test, y, groups)
        np.savez_compressed(directory / "test_outputs.npz", indices=test, y=y[test], logits=logits,
                            prediction=logits.argmax(1), groups=groups[test], pose=pose[test])
        all_logits[test], assigned[test] = logits, assigned[test] + 1
        folds.append({"outer_pose": outer, "candidate": checkpoint["candidate"], "epochs": checkpoint["epochs"],
                      "seed": checkpoint["seed"], "parameter_count": model.learned_parameter_count(),
                      "checkpoint_bytes": (directory / "final.pt").stat().st_size, "metrics": score})
        write_json(directory / "test_metrics.json", folds[-1])
        print(f"OUTER_RESULT pose={outer} candidate={checkpoint['candidate']} group_accuracy={score['group_balanced_accuracy']:.6f}", flush=True)
        del model
    if not np.all(assigned == 1) or not np.isfinite(all_logits).all():
        raise ValueError("OOF coverage is not exactly once per retained row")
    np.savez_compressed(args.output / "oof_predictions.npz", indices=np.arange(len(y)), y=y,
                        logits=all_logits, prediction=all_logits.argmax(1), groups=groups, pose=pose)
    aggregate = metrics(y, all_logits, groups)
    subsets = {}
    for name, classes in (("new_classes", ["clothes", "computerIron", "plasticChair", "stone"]),
                          ("previously_inspected_classes", ["bed", "desk", "sofa"])):
        selected = np.isin(y, [EXPECTED_CLASSES.index(c) for c in classes])
        subsets[name] = {"classes": classes, "original_seven_class_predictions": True,
                         "metrics": metrics(y[selected], all_logits[selected], groups[selected])}
    report = {"status": "complete", "completed_at_utc": now(), "version": VERSION,
              "class_order": EXPECTED_CLASSES, "primary": aggregate, "folds": folds, "subsets": subsets,
              "numerical_reference_target": 0.8655,
              "meets_numerical_reference_target": aggregate["group_balanced_accuracy"] >= 0.8655,
              "reference_comparability": "Different seven-class data and grouped protocol; numerical target only",
              "generalization_limit": "28 stationary placements; records within placement are correlated; three surfaces were historically inspected",
              "oof_exactly_once": True, **provenance}
    write_json(args.output / "metrics.json", report)
    files = ["metrics.json", "oof_predictions.npz", "FINAL_MODELS_SEALED.json", "run.json"]
    files += [f"outer_{outer}/{name}" for outer in range(4) for name in ("test_outputs.npz", "test_metrics.json")]
    marker(args.output, "COMPLETED.json", signature, files)
    print("FINAL_RESULT", json.dumps({"group_accuracy": aggregate["group_balanced_accuracy"],
                                      "micro_accuracy": aggregate["micro_accuracy"],
                                      "target_met": report["meets_numerical_reference_target"]}), flush=True)
    return report


def validate_protocol(protocol):
    search, inner = protocol["frozen_search_space"], protocol["inner_selection"]
    if set(search["presets"]) != set(CANDIDATES) or protocol["classes"] != EXPECTED_CLASSES:
        raise ValueError("Protocol candidates or class order mismatch")
    if inner["maximum_epochs"] != SETTINGS["maximum_epochs"] or inner["early_stopping_patience"] != SETTINGS["patience"]:
        raise ValueError("Protocol stopping settings differ from trainer")
    for key in ("learning_rate", "weight_decay"):
        if search[key] != SETTINGS[key]:
            raise ValueError("Protocol optimizer setting mismatch: " + key)
    for name in CANDIDATES:
        expected = {**search["common"], **search["presets"][name]}
        actual = preset_config(name)
        if expected != actual:
            raise ValueError("Protocol/model resolved configuration mismatch: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise SystemExit("Training and numerical checks must run on the laboratory Linux host")
    if args.threads < 1:
        raise ValueError("threads must be positive")
    args.cache, args.output, args.protocol = args.cache.resolve(), args.output.resolve(), args.protocol.resolve()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Requested CUDA unavailable; no automatic CPU fallback")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.enabled = False  # No convolutions; avoids installed cuDNN runtime mismatch.
    torch.use_deterministic_algorithms(True)
    protocol = read_json(args.protocol)
    validate_protocol(protocol)
    arrays, records, manifest, cache_hashes = load_cache(args.cache, protocol)
    source_paths = [Path(__file__).resolve(), Path(__file__).with_name("surface_transformer.py").resolve()]
    source_hashes = {path.name: digest(path) for path in source_paths}
    source_hashes[args.protocol.name] = digest(args.protocol)
    signature_payload = {"version": VERSION, "source_hashes": source_hashes, "cache_hashes": cache_hashes,
                         "settings": SETTINGS, "candidates": {name: preset_config(name) for name in CANDIDATES}}
    signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    provenance = {"run_signature": signature, "source_hashes": source_hashes, "cache_hashes": cache_hashes,
                  "protocol_sha256": digest(args.protocol), "cache_manifest_sha256": cache_hashes["manifest.json"]}
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        cudnn = {"version": torch.backends.cudnn.version()}
    except RuntimeError as error:
        cudnn = {"version_error": str(error)}
    environment = {"hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
                   "numpy": np.__version__, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                   "cudnn": cudnn, "cudnn_enabled": False, "device": args.device, "threads": args.threads,
                   "tf32": False, "amp": False, "deterministic_algorithms": True,
                   "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None}
    configurations = {name: SurfaceTransformer(preset_config(name)).configuration() for name in CANDIDATES}
    run = {"version": VERSION, "created_at_utc": now(), "resolved_arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
           "settings": SETTINGS, "architectures": configurations, "environment": environment,
           "normalization": "Float64 population moments of training records only; audio per frequency band, accel per channel, tabular per feature; std floor 1e-6, float32 saved values; standardized values clipped [-8,8]",
           "training": "Unique training rows shuffled once per epoch; inverse-group-size weights normalized to mean one; no extra augmentation beyond model dropout and scalar-feature masking",
           "outer_test_policy": "All 48 inner jobs and all four fresh final refits complete and sealed before any outer inference",
           "raw_preload": "Immutable full raw arrays may reside on device; only split indices enter fitting, normalization and inner evaluation",
           "classes": EXPECTED_CLASSES, "records": len(records), "groups": 28, **provenance}
    run_path = args.output / "run.json"
    if run_path.exists():
        if read_json(run_path)["run_signature"] != signature:
            raise ValueError("Output directory belongs to a different immutable experiment")
    else:
        write_json(run_path, run)
    sources = args.output / "sources"
    sources.mkdir(exist_ok=True)
    for path in source_paths + [args.protocol]:
        destination = sources / path.name
        if destination.exists() and digest(destination) != digest(path):
            raise ValueError("Archived source differs from active source")
        if not destination.exists():
            shutil.copyfile(path, destination)
    write_json(args.output / "cache_manifest.json", manifest)
    print("RUN", json.dumps({"signature": signature, "rows": len(records), "device": args.device,
                              "gpu": environment["gpu"], "inner_jobs": 48, "outer_refits": 4}), flush=True)
    bank = FeatureBank(arrays, torch.device(args.device))
    pose, groups = np.asarray(arrays["pose"]), np.asarray(arrays["groups"])
    for outer in range(4):
        results = []
        for inner in range(4):
            if inner == outer:
                continue
            train = np.flatnonzero((pose != outer) & (pose != inner))
            norm = fit_normalization(arrays, train)
            directory = args.output / f"outer_{outer}" / f"inner_{inner}"
            directory.mkdir(parents=True, exist_ok=True)
            np.savez(directory / "norm.npz", **norm)
            write_json(directory / "norm.json", {"training_indices": train.tolist(), "training_groups": np.unique(groups[train]).tolist(),
                                                   "normalization": {key: value.tolist() for key, value in norm.items()},
                                                   "run_signature": signature, "fitted_on": "14 inner training groups only"})
            for candidate in CANDIDATES:
                results.append(inner_job(args, outer, inner, candidate, arrays, bank, norm, provenance))
        selection = select_outer(args, outer, results, provenance)
        train = np.flatnonzero(pose != outer)
        norm = fit_normalization(arrays, train)
        refit_outer(args, outer, selection, arrays, bank, norm, provenance)
    evaluate_all_outer(args, arrays, bank, provenance)


if __name__ == "__main__":
    main()

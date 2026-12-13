#!/usr/bin/env python3
"""Fixed FT64 retraining using only the first 1.5 seconds of each parent recording.

Laboratory Linux only. Placement groups and parent measurements stay intact.
All twelve inner jobs and four fresh refits finish before outer evaluation.
The frozen earlier architecture and generic training helpers are reused; no
earlier model weights are loaded. Only features from the excitation-relative
[0, 1.5) second interval enter normalization, training, validation or testing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import socket
import sys
import time

import train_surface_transformer as base
import numpy as np
import torch
from surface_transformer import SurfaceTransformer, preset_config

VERSION = "vibeplace-ft64-first-1500ms-nested-v1"
CANDIDATE = "ft64"
SETTINGS = dict(base.SETTINGS)


def load_cache(path):
    manifest = base.read_json(path / "manifest.json")
    if (manifest.get("status") != "complete" or manifest.get("record_count") != 27999
            or manifest.get("parent_record_count") != 27999 or manifest.get("group_count") != 28
            or manifest.get("classes") != base.EXPECTED_CLASSES or manifest.get("duration_seconds") != 1.5
            or manifest.get("segment_offsets_seconds") != [0]
            or manifest.get("input_interval_seconds") != [0, 1.5]):
        raise ValueError("First-1500ms-only cache differs from the fixed experiment contract")
    hashes = {"manifest.json": base.digest(path / "manifest.json")}
    arrays = {}
    required = {"tabular": (27999, 108), **{name: (27999,) for name in
                ("y", "groups", "pose", "parent_index", "segment_index")}}
    for name, shape in required.items():
        info = manifest["arrays"][name]
        source = path / info["file"]
        if source.parent.resolve() != path.resolve() or base.digest(source) != info["sha256"]:
            raise ValueError("Cache path or hash mismatch: " + name)
        values = np.load(source, mmap_mode="r", allow_pickle=False)
        if values.shape != shape or list(shape) != info["shape"] or str(values.dtype) != info["dtype"]:
            raise ValueError("Cache shape/dtype mismatch: " + name)
        arrays[name], hashes[source.name] = values, info["sha256"]
    y, groups, pose, parent, segment = (np.asarray(arrays[name]) for name in
                                      ("y", "groups", "pose", "parent_index", "segment_index"))
    if not np.array_equal(groups, 4 * y + pose) or set(np.unique(groups)) != set(range(28)):
        raise ValueError("Class/placement/pose mapping mismatch")
    if not np.array_equal(parent, np.arange(27999)) or not np.array_equal(segment, np.zeros(27999, dtype=np.int64)):
        raise ValueError("Every original parent must contribute exactly its first-1500ms segment")
    unique, counts = np.unique(groups, return_counts=True)
    if not np.array_equal(counts, np.asarray([999] + [1000] * 27)):
        raise ValueError("First-1500ms groups differ from the prior 27999-parent record universe")
    records = base.read_json(path / "records.json")
    record_hash = base.digest(path / "records.json")
    if record_hash != manifest["records_sha256"] or len(records) != 27999:
        raise ValueError("First-1500ms record identity integrity mismatch")
    hashes["records.json"] = record_hash
    for i, row in enumerate(records):
        if (row["row_index"] != i or row["parent_index"] != parent[i] or row["segment_index"] != segment[i]
                or row["group"] != groups[i] or row["class_index"] != y[i] or row["pose"] != pose[i]
                or row["duration_seconds"] != 1.5 or row["source_parent_row_index"] != i
                or row["offset_seconds"] != 0):
            raise ValueError("First-1500ms metadata does not match the array row or source interval")
    if len({row["record_id"] for row in records}) != len(records):
        raise ValueError("Duplicate segment identity")
    return arrays, records, manifest, hashes


def fit_normalization(arrays, train):
    total, square, count = np.zeros(108, np.float64), np.zeros(108, np.float64), 0
    for selected in base.chunks(train, 256):
        value = np.asarray(arrays["tabular"][selected], dtype=np.float64)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite training features")
        total += value.sum(0)
        square += (value * value).sum(0)
        count += len(selected)
    mean = total / count
    std = np.maximum(np.sqrt(np.maximum(square / count - mean * mean, 0)), 1e-6)
    return {"tabular_mean": mean.astype(np.float32), "tabular_std": std.astype(np.float32)}


class FeatureBank:
    def __init__(self, arrays, device):
        self.device = device
        self.values = {name: torch.from_numpy(np.array(arrays[name], copy=True)).to(device)
                       for name in ("tabular", "y")}

    def set_normalization(self, norm):
        self.norm = {key: torch.as_tensor(value, device=self.device) for key, value in norm.items()}

    def batch(self, indices, model):
        selected = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        value = torch.clamp((self.values["tabular"][selected] - self.norm["tabular_mean"])
                            / self.norm["tabular_std"], -8.0, 8.0)
        return {"audio": None, "accel": None, "tabular": value}, self.values["y"][selected]


def architecture(model):
    description = model.configuration()
    description["required_duration_seconds"] = 1.5
    description["input_interval_seconds"] = [0, 1.5]
    description["input_contract"] = {"tabular": [None, 108]}
    description["input_interpretation"] = "108 fixed DSP features computed only within excitation-relative [0,1.5) seconds"
    description["architecture_reuse"] = "Same freshly initialized FT64 graph; unused sequence dimensions in config have no effect"
    return description


def checkpoint(model, norm, split, provenance, seed, epochs, **extra):
    value = base.make_checkpoint(model, norm, split, provenance, seed, epochs, **extra)
    value.update(version=VERSION, required_duration_seconds=1.5, input_interval_seconds=[0, 1.5], architecture=architecture(model),
                 measurement_unit="first-1500ms segment", parent_grouping="one first-1500ms segment per parent; stationary placement groups kept intact",
                 optimizer_steps=epochs * math.ceil(len(split["train_indices"]) / SETTINGS["batch_size"]))
    return value


def split_metadata(train, val, test, arrays):
    split = base.split_description(train, val, test, np.asarray(arrays["groups"]))
    parent = np.asarray(arrays["parent_index"])
    split["train_parent_indices"] = np.unique(parent[train]).tolist()
    split["excluded_outer_parent_indices"] = np.unique(parent[test]).tolist()
    if val is not None:
        split["validation_parent_indices"] = np.unique(parent[val]).tolist()
    else:
        split["test_parent_indices"] = np.unique(parent[test]).tolist()
    split["all_segments_of_each_parent_together"] = True
    split["selected_segment_indices"] = [0]
    split["input_interval_seconds"] = [0, 1.5]
    split["normalization_fitted_on"] = "training segment rows only"
    return split


def save_outputs(path, indices, logits, arrays):
    np.savez_compressed(path, indices=indices, logits=logits, prediction=logits.argmax(1),
                        **{name: np.asarray(arrays[name][indices]) for name in
                           ("y", "groups", "pose", "parent_index", "segment_index")})


def inner_job(args, outer, inner, arrays, bank, norm, provenance):
    directory = args.output / f"outer_{outer}" / f"inner_{inner}" / CANDIDATE
    signature = provenance["run_signature"]
    if base.verify_marker(directory, "COMPLETED.json", signature):
        print(f"RESUME outer={outer} inner={inner} ft64", flush=True)
        return base.read_json(directory / "result.json")
    base.preserve_incomplete(directory)
    y, groups, pose = (np.asarray(arrays[name]) for name in ("y", "groups", "pose"))
    train = np.flatnonzero((pose != outer) & (pose != inner))
    val, test = np.flatnonzero(pose == inner), np.flatnonzero(pose == outer)
    split = split_metadata(train, val, test, arrays)
    base.write_json(directory / "split.json", split)
    seed = SETTINGS["seed_base"] + outer * 100 + inner * 10
    base.seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = SurfaceTransformer(preset_config(CANDIDATE)).to(bank.device)
    bank.set_normalization(norm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    weights, history = base.group_weights(groups[train]), []
    best, best_epoch, waiting = None, 0, 0
    started = time.monotonic()
    print(f"INNER_START outer={outer} inner={inner} candidate=ft64 duration=1.5s train={len(train)} val={len(val)}", flush=True)
    for epoch in range(1, SETTINGS["maximum_epochs"] + 1):
        tick = time.monotonic()
        loss = base.train_epoch(model, optimizer, bank, train, weights, rng)
        score, logits = base.evaluate(model, bank, val, y, groups)
        improved = base.better(score, best)
        if improved:
            best, best_epoch, waiting = score, epoch, 0
            base.save_torch(directory / "best.pt", checkpoint(
                model, norm, split, provenance, seed, epoch, outer_pose=outer, inner_pose=inner,
                candidate=CANDIDATE, validation_metrics=score, outer_test_evaluated=False))
            save_outputs(directory / "validation_outputs.npz", val, logits, arrays)
        else:
            waiting += 1
        history.append({"epoch": epoch, "training_loss": loss, "validation_metrics": score,
                        "improved": improved, "seconds": time.monotonic() - tick})
        base.write_json(directory / "history.json", history)
        print(f"INNER outer={outer} inner={inner} epoch={epoch} val_group_acc={score['group_balanced_accuracy']:.6f} best={best_epoch} seconds={history[-1]['seconds']:.1f}", flush=True)
        if waiting >= SETTINGS["patience"]:
            break
    result = {"outer_pose": outer, "inner_pose": inner, "candidate": CANDIDATE, "seed": seed,
              "best_epoch": best_epoch, "parameter_count": model.learned_parameter_count(),
              "validation_metrics": best, "epochs_run": len(history), "elapsed_seconds": time.monotonic() - started,
              "outer_test_evaluated": False, "run_signature": signature, "duration_seconds": 1.5,
              "input_interval_seconds": [0, 1.5],
              "optimizer_steps_run": len(history) * math.ceil(len(train) / SETTINGS["batch_size"])}
    base.write_json(directory / "result.json", result)
    base.marker(directory, "COMPLETED.json", signature,
                ["best.pt", "validation_outputs.npz", "history.json", "result.json", "split.json"])
    return result


def select_outer(args, outer, jobs, provenance):
    if len(jobs) != 3 or {row["inner_pose"] for row in jobs} != set(range(4)) - {outer}:
        raise ValueError("Three inner folds are required for fixed FT64 epoch selection")
    epochs = [row["best_epoch"] for row in sorted(jobs, key=lambda row: row["inner_pose"])]
    candidate = {"candidate": CANDIDATE, "mean_group_accuracy": float(np.mean([row["validation_metrics"]["group_balanced_accuracy"] for row in jobs])),
                 "mean_group_cross_entropy": float(np.mean([row["validation_metrics"]["group_balanced_cross_entropy"] for row in jobs])),
                 "parameter_count": jobs[0]["parameter_count"], "best_inner_epochs": epochs}
    selection = {"outer_pose": outer, "selected_candidate": CANDIDATE, "architecture_fixed_before_training": True,
                 "candidates": [candidate], "refit_epochs": int(math.ceil(float(np.median(epochs)))),
                 "final_seed": SETTINGS["seed_base"] + outer * 100 + 99, "outer_test_evaluated": False, **provenance}
    path = args.output / f"outer_{outer}" / "selection.json"
    if path.exists() and base.read_json(path) != selection:
        raise ValueError("Previously saved selection differs from completed inner evidence")
    base.write_json(path, selection)
    return selection


def refit_outer(args, outer, selection, arrays, bank, norm, provenance):
    directory = args.output / f"outer_{outer}"
    if base.verify_marker(directory, "REFIT_COMPLETED.json", provenance["run_signature"]):
        return
    groups, pose = np.asarray(arrays["groups"]), np.asarray(arrays["pose"])
    train, test = np.flatnonzero(pose != outer), np.flatnonzero(pose == outer)
    split = split_metadata(train, None, test, arrays)
    base.write_json(directory / "refit_split.json", split)
    np.savez(directory / "final_norm.npz", **norm)
    seed = selection["final_seed"]
    base.seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = SurfaceTransformer(preset_config(CANDIDATE)).to(bank.device)
    bank.set_normalization(norm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    weights, history = base.group_weights(groups[train]), []
    for epoch in range(1, selection["refit_epochs"] + 1):
        tick = time.monotonic()
        loss = base.train_epoch(model, optimizer, bank, train, weights, rng)
        history.append({"epoch": epoch, "training_loss": loss, "seconds": time.monotonic() - tick})
        base.write_json(directory / "refit_history.json", history)
        print(f"REFIT outer={outer} epoch={epoch}/{selection['refit_epochs']} loss={loss:.5f} TEST_SEALED", flush=True)
    base.save_torch(directory / "final.pt", checkpoint(
        model, norm, split, provenance, seed, selection["refit_epochs"], outer_pose=outer, candidate=CANDIDATE,
        selection_sha256=base.digest(directory / "selection.json"), outer_test_evaluated=False))
    base.marker(directory, "REFIT_COMPLETED.json", provenance["run_signature"],
                ["final.pt", "selection.json", "final_norm.npz", "refit_history.json", "refit_split.json"])


def seal(args, signature):
    evidence = {}
    for outer in range(4):
        directory = args.output / f"outer_{outer}"
        for inner in set(range(4)) - {outer}:
            if not base.verify_marker(directory / f"inner_{inner}" / CANDIDATE, "COMPLETED.json", signature):
                raise ValueError("Inner jobs must complete before outer testing")
        if not base.verify_marker(directory, "REFIT_COMPLETED.json", signature):
            raise ValueError("All fresh refits must complete before outer testing")
        evidence[str(outer)] = {name: base.digest(directory / name) for name in ("final.pt", "selection.json", "REFIT_COMPLETED.json")}
    path = args.output / "FINAL_MODELS_SEALED.json"
    if path.exists():
        previous = base.read_json(path)
        if previous["run_signature"] != signature or previous["outer_artifacts"] != evidence:
            raise ValueError("Sealed models changed")
    else:
        base.write_json(path, {"sealed_at_utc": base.now(), "run_signature": signature, "inner_jobs_complete": 12,
                              "outer_refits_complete": 4, "outer_tests_evaluated_at_sealing": False, "outer_artifacts": evidence})


def fit_deployment(args, arrays, bank, provenance, protocol):
    """Fresh all-group fit; its fixed duration comes only from 12 inner jobs."""
    signature = provenance["run_signature"]
    seal(args, signature)
    directory = args.output / "deployment"
    if base.verify_marker(directory, "COMPLETED.json", signature):
        return
    base.preserve_incomplete(directory)
    jobs = []
    for outer in range(4):
        for inner in range(4):
            if inner != outer:
                jobs.append(base.read_json(args.output / f"outer_{outer}" / f"inner_{inner}" / CANDIDATE / "result.json"))
    epochs = int(math.ceil(float(np.median([row["best_epoch"] for row in jobs]))))
    seed = protocol["deployment"]["seed"]
    if seed != 20261407:
        raise ValueError("Unexpected frozen deployment seed")
    selection = {"selected_candidate": CANDIDATE, "refit_epochs": epochs, "seed": seed,
                 "best_inner_epochs": [row["best_epoch"] for row in jobs],
                 "selection_inputs": "12 completed fixed-FT64 inner validation results only",
                 "outer_test_scores_used": False, "source_run_signature": signature,
                 "protocol_sha256": provenance["protocol_sha256"]}
    base.write_json(directory / "selection.json", selection)
    train = np.arange(len(arrays["y"]))
    groups = np.asarray(arrays["groups"])
    norm = fit_normalization(arrays, train)
    np.savez(directory / "normalization.npz", **norm)
    bank.set_normalization(norm)
    base.seed_everything(seed)
    model = SurfaceTransformer(preset_config(CANDIDATE)).to(bank.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng, weights, history = np.random.default_rng(seed), base.group_weights(groups), []
    for epoch in range(1, epochs + 1):
        tick = time.monotonic()
        loss = base.train_epoch(model, optimizer, bank, train, weights, rng)
        history.append({"epoch": epoch, "training_loss": loss, "seconds": time.monotonic() - tick})
        base.write_json(directory / "history.json", history)
        print(f"DEPLOYMENT ft64 1.5s epoch={epoch}/{epochs} loss={loss:.5f}", flush=True)
    split = {"train_indices": train.tolist(), "train_groups": np.unique(groups).tolist(),
             "train_parent_indices": np.arange(27999).tolist(), "test_indices": [], "test_groups": [],
             "test_parent_indices": [], "all_segments_of_each_parent_together": True,
             "selected_segment_indices": [0], "input_interval_seconds": [0, 1.5],
             "normalization_fitted_on": "all retained first-1500ms rows; deployment only"}
    base.write_json(directory / "split.json", split)
    base.save_torch(directory / "model.pt", checkpoint(
        model, norm, split, provenance, seed, epochs, candidate=CANDIDATE, role="all_data_deployment",
        independent_test_accuracy=None, deployment_selection_sha256=base.digest(directory / "selection.json")))
    base.marker(directory, "COMPLETED.json", signature,
                ["model.pt", "selection.json", "history.json", "normalization.npz", "split.json"],
                independent_test_claim=False)


def evaluate_outer(args, arrays, bank, provenance):
    signature = provenance["run_signature"]
    seal(args, signature)
    if base.verify_marker(args.output, "COMPLETED.json", signature):
        return base.read_json(args.output / "metrics.json")
    y, groups, pose = (np.asarray(arrays[name]) for name in ("y", "groups", "pose"))
    logits_all = np.full((len(y), 7), np.nan, np.float32)
    assigned, folds = np.zeros(len(y), np.int64), []
    print("ALL_12_INNER_AND_4_REFITS_COMPLETE: opening outer segment tests", flush=True)
    for outer in range(4):
        directory = args.output / f"outer_{outer}"
        saved = torch.load(directory / "final.pt", map_location="cpu", weights_only=True)
        if (saved["run_signature"] != signature or saved["required_duration_seconds"] != 1.5
                or saved["input_interval_seconds"] != [0, 1.5]):
            raise ValueError("Unexpected final checkpoint")
        model = SurfaceTransformer(saved["model_config"]).to(bank.device)
        model.load_state_dict(saved["state_dict"], strict=True)
        bank.set_normalization({key: np.asarray(value, np.float32) for key, value in saved["normalization"].items()})
        test = np.flatnonzero(pose == outer)
        if saved["split"]["test_indices"] != test.tolist():
            raise ValueError("Checkpoint split changed")
        score, logits = base.evaluate(model, bank, test, y, groups)
        save_outputs(directory / "test_outputs.npz", test, logits, arrays)
        logits_all[test], assigned[test] = logits, assigned[test] + 1
        fold = {"outer_pose": outer, "candidate": CANDIDATE, "epochs": saved["epochs"], "seed": saved["seed"],
                "parameter_count": model.learned_parameter_count(), "checkpoint_bytes": (directory / "final.pt").stat().st_size,
                "optimizer_steps": saved["optimizer_steps"], "metrics": score}
        folds.append(fold)
        base.write_json(directory / "test_metrics.json", fold)
        print(f"OUTER pose={outer} group_acc={score['group_balanced_accuracy']:.6f}", flush=True)
    if not np.all(assigned == 1) or not np.isfinite(logits_all).all():
        raise ValueError("OOF segment coverage must be exactly once")
    save_outputs(args.output / "oof_predictions.npz", np.arange(len(y)), logits_all, arrays)
    per_segment = []
    for segment in (0,):
        selected = np.asarray(arrays["segment_index"]) == segment
        per_segment.append({"segment_index": segment, "offset_seconds": segment, "duration_seconds": 1.5,
                            "metrics": base.metrics(y[selected], logits_all[selected], groups[selected])})
    subsets = {}
    for name, classes in (("new_classes", ["clothes", "computerIron", "plasticChair", "stone"]),
                          ("previously_inspected_classes", ["bed", "desk", "sofa"])):
        selected = np.isin(y, [base.EXPECTED_CLASSES.index(name) for name in classes])
        subsets[name] = {"classes": classes, "original_seven_class_predictions": True,
                         "metrics": base.metrics(y[selected], logits_all[selected], groups[selected])}
    primary = base.metrics(y, logits_all, groups)
    report = {"status": "complete", "completed_at_utc": base.now(), "version": VERSION, "candidate": CANDIDATE,
              "class_order": base.EXPECTED_CLASSES, "primary": primary, "folds": folds, "subsets": subsets,
              "per_segment": per_segment, "first_1500ms": per_segment[0], "duration_seconds": 1.5,
              "input_interval_seconds": [0, 1.5], "training_segment_indices": [0], "test_segment_indices": [0],
              "segments": 27999, "parent_measurements": 27999, "independent_placements": 28,
              "oof_exactly_once": True, "all_segments_of_each_parent_together": True,
              "numerical_reference_target": 0.8655, "meets_numerical_reference_target": primary["group_balanced_accuracy"] >= 0.8655,
              "first_1500ms_meets_numerical_target": per_segment[0]["metrics"]["group_balanced_accuracy"] >= 0.8655,
              "early_measurement_limit": "Training and evaluation both use [0,1.5) seconds from excitation onset. Original captures continued vibrating for three seconds; actual stop-at-1.5-seconds capture and end-to-end latency remain unmeasured",
              "generalization_limit": "27999 first-1500ms segments come from correlated repeats of 28 stationary placements; no new independent recordings were created",
              **provenance}
    base.write_json(args.output / "metrics.json", report)
    files = ["metrics.json", "oof_predictions.npz", "FINAL_MODELS_SEALED.json", "run.json", "deployment/COMPLETED.json"]
    files += [f"outer_{outer}/{name}" for outer in range(4) for name in ("test_outputs.npz", "test_metrics.json")]
    base.marker(args.output, "COMPLETED.json", signature, files)
    print("FINAL", json.dumps({"primary_group_accuracy": primary["group_balanced_accuracy"],
                               "first_1500ms_group_accuracy": per_segment[0]["metrics"]["group_balanced_accuracy"]}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise SystemExit("Experiments must run on the laboratory Linux host")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; no automatic CPU fallback")
    args.cache, args.output, args.protocol = args.cache.resolve(), args.output.resolve(), args.protocol.resolve()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.enabled = False
    torch.use_deterministic_algorithms(True)
    protocol = base.read_json(args.protocol)
    if protocol["classes"] != base.EXPECTED_CLASSES:
        raise ValueError("Protocol classes do not match fixed architecture")
    if protocol["primary_test"]["expected_oof_rows"] != 27999:
        raise ValueError("Protocol must evaluate exactly one first-1500ms row per retained parent")
    search, inner = protocol["frozen_search_space"], protocol["inner_selection"]
    if set(search["presets"]) != {CANDIDATE} or {**search["common"], **search["presets"][CANDIDATE]} != preset_config(CANDIDATE):
        raise ValueError("Protocol model configuration differs from fixed FT64")
    for name in ("learning_rate", "weight_decay", "label_smoothing", "batch_size", "gradient_clip_norm"):
        if search[name] != SETTINGS[name]:
            raise ValueError("Protocol training setting mismatch: " + name)
    if inner["maximum_epochs"] != SETTINGS["maximum_epochs"] or inner["early_stopping_patience"] != SETTINGS["patience"]:
        raise ValueError("Protocol stopping settings differ from trainer")
    arrays, records, manifest, cache_hashes = load_cache(args.cache)
    source_paths = [Path(__file__).resolve(), Path(base.__file__).resolve(),
                    Path(__file__).with_name("surface_transformer.py").resolve(), args.protocol]
    source_hashes = {path.name: base.digest(path) for path in source_paths}
    payload = {"version": VERSION, "settings": SETTINGS, "source_hashes": source_hashes,
               "cache_hashes": cache_hashes, "model_config": preset_config(CANDIDATE)}
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    provenance = {"run_signature": signature, "source_hashes": source_hashes, "cache_hashes": cache_hashes,
                  "protocol_sha256": base.digest(args.protocol), "cache_manifest_sha256": cache_hashes["manifest.json"],
                  "parent_cache_manifest_sha256": manifest["parent_cache_manifest_sha256"],
                  "parent_cache_records_sha256": manifest["parent_cache_records_sha256"]}
    args.output.mkdir(parents=True, exist_ok=True)
    environment = {"hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
                   "numpy": np.__version__, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                   "device": args.device, "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                   "tf32": False, "amp": False, "cudnn_enabled": False, "deterministic_algorithms": True,
                   "threads": args.threads}
    run = {"version": VERSION, "created_at_utc": base.now(), "settings": SETTINGS,
           "architecture": architecture(SurfaceTransformer(preset_config(CANDIDATE))), "environment": environment,
           "resolved_arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
           "normalization": "Training first-1500ms-only float64 population moments, saved float32; standard deviation floor 1e-6, clipping [-8,8]",
           "training": "Unique first-1500ms rows shuffled once per epoch; inverse-placement-size loss weights; model dropout only",
           "outer_test_policy": "Twelve inner jobs and four fresh final refits sealed before outer inference",
           "duration_seconds": 1.5, "input_interval_seconds": [0, 1.5], "training_segment_indices": [0],
           "records": len(records), "parent_records": 27999, "groups": 28, **provenance}
    if (args.output / "run.json").exists():
        if base.read_json(args.output / "run.json")["run_signature"] != signature:
            raise ValueError("Output belongs to a different immutable experiment")
    else:
        base.write_json(args.output / "run.json", run)
    sources = args.output / "sources"
    sources.mkdir(exist_ok=True)
    for path in source_paths:
        destination = sources / path.name
        if destination.exists() and base.digest(destination) != base.digest(path):
            raise ValueError("Archived source mismatch")
        if not destination.exists():
            shutil.copyfile(path, destination)
    base.write_json(args.output / "cache_manifest.json", manifest)
    bank = FeatureBank(arrays, torch.device(args.device))
    pose, groups = np.asarray(arrays["pose"]), np.asarray(arrays["groups"])
    print("RUN", json.dumps({"signature": signature, "rows": len(records), "inner_jobs": 12, "candidate": CANDIDATE}), flush=True)
    norms = {}
    for outer in range(4):
        jobs = []
        for inner in range(4):
            if outer == inner:
                continue
            train = np.flatnonzero((pose != outer) & (pose != inner))
            key = tuple(sorted(set(range(4)) - {outer, inner}))
            if key not in norms:
                norms[key] = fit_normalization(arrays, train)
            norm = norms[key]
            directory = args.output / f"outer_{outer}" / f"inner_{inner}"
            directory.mkdir(parents=True, exist_ok=True)
            np.savez(directory / "norm.npz", **norm)
            base.write_json(directory / "norm.json", {"training_indices": train.tolist(), "training_groups": np.unique(groups[train]).tolist(),
                                                        "normalization": {key: value.tolist() for key, value in norm.items()},
                                                        "run_signature": signature, "fitted_on": "14 inner training placement groups only"})
            jobs.append(inner_job(args, outer, inner, arrays, bank, norm, provenance))
        selection = select_outer(args, outer, jobs, provenance)
        train = np.flatnonzero(pose != outer)
        refit_outer(args, outer, selection, arrays, bank, fit_normalization(arrays, train), provenance)
    fit_deployment(args, arrays, bank, provenance, protocol)
    evaluate_outer(args, arrays, bank, provenance)


if __name__ == "__main__":
    main()

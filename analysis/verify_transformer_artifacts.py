#!/usr/bin/env python3
"""Independent cache/split/OOF audit for the frozen seven-class Transformer run.

This script imports neither the trainer nor its metric helpers. Run numerical
audits on the authorized laboratory Linux host. It never changes model inputs,
weights, predictions, or source artifacts; only its requested audit JSON is new.
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import socket
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def metrics(np, labels, prediction, groups, logits, classes):
    require(labels.ndim == 1 and prediction.shape == labels.shape and groups.shape == labels.shape,
            "Invalid prediction vector shape")
    require(logits.shape == (len(labels), len(classes)), "Invalid logits shape")
    require(np.isfinite(logits).all(), "Nonfinite logits")
    require(np.array_equal(logits.argmax(axis=1), prediction), "Prediction is not logits argmax")
    correct = prediction == labels
    stable = logits.astype(np.float64) - np.max(logits.astype(np.float64), axis=1, keepdims=True)
    losses = np.log(np.exp(stable).sum(axis=1)) - stable[np.arange(len(labels)), labels]
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(confusion, (labels, prediction), 1)
    per_group = []
    for group in sorted(np.unique(groups).tolist()):
        mask = groups == group
        require(len(np.unique(labels[mask])) == 1, "Group contains more than one class")
        per_group.append({"group": int(group), "class_index": int(labels[mask][0]),
                          "surface": classes[int(labels[mask][0])], "records": int(mask.sum()),
                          "correct": int(correct[mask].sum()), "accuracy": float(correct[mask].mean()),
                          "cross_entropy": float(losses[mask].mean())})
    per_class = []
    for label, name in enumerate(classes):
        mask = labels == label
        if mask.any():
            predicted = int(np.sum(prediction == label))
            tp = int(correct[mask].sum())
            per_class.append({"class_index": label, "surface": name, "records": int(mask.sum()),
                              "correct": tp, "recall": float(correct[mask].mean()),
                              "precision": tp / predicted if predicted else 0.0,
                              "f1": 2 * tp / (int(mask.sum()) + predicted)})
    return {"records": len(labels), "groups": len(per_group), "correct": int(correct.sum()),
            "micro_accuracy": float(correct.mean()),
            "equal_batch_accuracy": float(np.mean([row["accuracy"] for row in per_group])),
            "macro_class_recall": float(np.mean([row["recall"] for row in per_class])),
            "macro_f1": float(np.mean([row["f1"] for row in per_class])),
            "cross_entropy": float(losses.mean()),
            "equal_batch_cross_entropy": float(np.mean([row["cross_entropy"] for row in per_group])),
            "confusion_matrix": confusion.tolist(), "per_group": per_group, "per_class": per_class}


def cache_audit(np, features, protocol, source_dir):
    manifest_path = features / "manifest.json"
    manifest = load_json(manifest_path)
    require(manifest.get("status") == "complete", "Cache is not complete")
    selection = protocol["record_selection"]
    expected = selection["expected_retained_records"]
    require(manifest["record_count"] == expected == 27999, "Unexpected retained record count; stop before training")
    require(manifest["input_record_count"] == selection["expected_raw_records"] == 28000,
            "Unexpected input record count")
    classes = manifest["classes"]
    require(classes == protocol["classes"] and classes == manifest["class_order"], "Class order mismatch")
    excluded = manifest["exclusions"]
    require(len(excluded) == 1, "Unexpected additional quality exclusion; frozen protocol requires inspection")
    required_exclusion = selection["exclude_before_training"][0]
    require(excluded[0]["record_id"] == required_exclusion["record_id"] and
            excluded[0]["raw_archive_name"] == required_exclusion["archive"] and
            excluded[0]["reason"] == "audio_read_stall", "Excluded row differs from frozen known read-stall record")
    require(manifest["exclusion_counts"] == {"audio_read_stall": 1}, "Exclusion reason count mismatch")
    require(load_json(features / "exclusions.json") == excluded, "Exclusion manifest/file mismatch")
    require(sha256(features / "exclusions.json") == manifest["exclusions_sha256"], "Exclusion file hash mismatch")
    records = load_json(features / "records.json")
    require(len(records) == expected and sha256(features / "records.json") == manifest["records_sha256"],
            "Record manifest count or hash mismatch")
    require(len({row["record_id"] for row in records}) == expected, "Duplicate retained record IDs")
    expected_shapes = {"audio": (expected, 64, 298), "accel": (expected, 600, 4),
                       "level": (expected, 4), "tabular": (expected, 108),
                       "y": (expected,), "groups": (expected,), "pose": (expected,)}
    arrays, checked_hashes = {}, {}
    for name, shape in expected_shapes.items():
        info = manifest["arrays"][name]
        path = features / info["file"]
        require(path.parent.resolve() == features.resolve(), "Unsafe cache array path")
        checksum = sha256(path)
        require(checksum == info["sha256"], "Cache array hash mismatch: " + name)
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        dtype = "int64" if name in ("y", "groups", "pose") else "float32"
        require(value.shape == shape and str(value.dtype) == dtype, "Cache shape/dtype mismatch: " + name)
        require(info["shape"] == list(shape) and info["dtype"] == dtype, "Declared array contract mismatch")
        for start in range(0, len(value), 128):
            require(np.isfinite(value[start:start + 128]).all(), "Nonfinite cache array: " + name)
        arrays[name] = value
        checked_hashes[path.name] = checksum
    y, groups, pose = arrays["y"], arrays["groups"], arrays["pose"]
    require(np.array_equal(groups, 4 * y + pose), "Group IDs do not equal 4*class+pose")
    require(set(np.unique(y).tolist()) == set(range(7)) and set(np.unique(groups).tolist()) == set(range(28)),
            "Unexpected classes or placement groups")
    for index, row in enumerate(records):
        require(row["row_index"] == index and row["class_index"] == int(y[index]) and
                row["group"] == int(groups[index]) and row["pose"] == int(pose[index]),
                "Record-to-array alignment mismatch at row " + str(index))
    count_by_group = {int(group): int(np.sum(groups == group)) for group in np.unique(groups)}
    require(count_by_group == {group: (999 if group == 0 else 1000) for group in range(28)},
            "Unexpected per-placement record counts")
    require(len(manifest["batches"]) == 28, "Unexpected batch manifest count")
    labels = manifest["label_mapping"]["labels"]
    label_hashes = {row["archive"]: row["sha256"] for row in labels}
    require(manifest["sourcehashes"] == label_hashes and len(label_hashes) == 28,
            "Archive hashes differ from audited labels")
    for batch in manifest["batches"]:
        group = batch["group"]
        indices = np.flatnonzero(groups == group)
        require(batch["included_count"] == len(indices) and batch["cache_start_index"] == int(indices[0]) and
                batch["cache_end_index_exclusive"] == int(indices[-1]) + 1, "Batch row range mismatch")
        require(batch["sha256"] == label_hashes[batch["raw_archive_name"]], "Batch archive hash mismatch")
    if source_dir is not None:
        for name, checksum in manifest["source_code_sha256"].items():
            require(sha256(source_dir / name) == checksum, "Preprocessing source hash mismatch: " + name)
    return arrays, manifest, {"status": "passed", "records": expected, "classes": classes,
                              "groups": count_by_group, "excluded": excluded,
                              "manifest_sha256": sha256(manifest_path), "array_hashes": checked_hashes}


def exact_indices(np, actual, expected, name):
    require(np.issubdtype(np.asarray(actual).dtype, np.integer), "Noninteger " + name)
    value = np.asarray(actual, dtype=np.int64)
    require(value.ndim == 1 and len(np.unique(value)) == len(value), "Invalid/repeated " + name)
    require(np.array_equal(np.sort(value), expected), "Wrong rows in " + name)
    return value


def verify_split(np, split, arrays, outer, inner=None):
    pose, groups = arrays["pose"], arrays["groups"]
    test = np.flatnonzero(pose == outer)
    if inner is None:
        train = np.flatnonzero(pose != outer)
        actual_train = exact_indices(np, split["train_indices"], train, "refit training rows")
        actual_test = exact_indices(np, split["test_indices"], test, "outer test rows")
        require(set(split["train_groups"]) == set(groups[actual_train].tolist()), "Refit train group mismatch")
        require(set(split["test_groups"]) == set(groups[actual_test].tolist()), "Outer test group mismatch")
        require(not set(groups[actual_train].tolist()) & set(groups[actual_test].tolist()), "Refit/test group overlap")
        return actual_train, actual_test
    train = np.flatnonzero((pose != outer) & (pose != inner))
    validation = np.flatnonzero(pose == inner)
    # Canonical trainer keys are set below when the driver schema is frozen.
    actual_train = exact_indices(np, split["train_indices"], train, "inner training rows")
    validation_key = "validation_indices" if "validation_indices" in split else "val_indices"
    validation_groups_key = "validation_groups" if "validation_groups" in split else "val_groups"
    excluded_key = "excluded_outer_indices" if "excluded_outer_indices" in split else "test_indices"
    excluded_groups_key = "excluded_outer_groups" if "excluded_outer_groups" in split else "test_groups"
    actual_val = exact_indices(np, split[validation_key], validation, "inner validation rows")
    actual_test = exact_indices(np, split[excluded_key], test, "excluded outer test rows")
    require(set(split["train_groups"]) == set(groups[actual_train].tolist()), "Inner train group mismatch")
    require(set(split[validation_groups_key]) == set(groups[actual_val].tolist()), "Inner validation group mismatch")
    require(set(split[excluded_groups_key]) == set(groups[actual_test].tolist()), "Excluded outer group mismatch")
    train_groups, val_groups, test_groups = [set(groups[index].tolist()) for index in (actual_train, actual_val, actual_test)]
    require(len(train_groups) == 14 and len(val_groups) == len(test_groups) == 7, "Inner group count mismatch")
    require(not train_groups & val_groups and not train_groups & test_groups and not val_groups & test_groups,
            "Inner train/validation/outer groups overlap")
    return actual_train, actual_val


def verify_normalization(np, path, arrays, train_indices):
    """Independently recompute population moments using only declared train rows."""
    discrepancies = {}
    with np.load(path, allow_pickle=False) as saved:
        for name in ("audio", "accel", "tabular"):
            source = arrays[name]
            width = source.shape[1] if name != "accel" else source.shape[2]
            total = np.zeros(width, dtype=np.float64)
            squares = np.zeros(width, dtype=np.float64)
            count = 0
            for start in range(0, len(train_indices), 128):
                values = np.asarray(source[train_indices[start:start + 128]], dtype=np.float64)
                if name == "audio":
                    axes = (0, 2)
                    count += values.shape[0] * values.shape[2]
                elif name == "accel":
                    axes = (0, 1)
                    count += values.shape[0] * values.shape[1]
                else:
                    axes = (0,)
                    count += values.shape[0]
                total += values.sum(axis=axes)
                squares += (values * values).sum(axis=axes)
            mean = total / count
            variance = np.maximum(squares / count - mean * mean, 0.0)
            std = np.maximum(np.sqrt(variance), 1e-6)
            for suffix, expected in (("mean", mean), ("std", std)):
                key = name + "_" + suffix
                require(key in saved, "Missing saved normalization key: " + key)
                actual = np.asarray(saved[key], dtype=np.float64).reshape(-1)
                require(actual.shape == expected.shape and np.isfinite(actual).all(),
                        "Invalid saved normalization shape: " + key)
                require(np.allclose(actual, expected, rtol=5e-6, atol=5e-7),
                        "Normalization differs from training-only moments: " + str(path) + " / " + key)
                discrepancies[key] = float(np.max(np.abs(actual - expected)))
    return {"normalization_sha256": sha256(path), "train_records": len(train_indices),
            "population_moments_recomputed": True, "maximum_absolute_errors": discrepancies}


def verify_predictions(np, path, expected_indices, arrays, classes):
    with np.load(path, allow_pickle=False) as saved:
        required = ("indices", "y", "prediction", "logits", "groups", "pose")
        require(all(key in saved for key in required), "Missing prediction columns: " + str(path))
        values = {key: np.array(saved[key]) for key in required}
    index = exact_indices(np, values["indices"], expected_indices, "saved prediction indices")
    require(np.array_equal(values["y"], arrays["y"][index]), "Prediction label/cache mismatch")
    require(np.array_equal(values["groups"], arrays["groups"][index]), "Prediction group/cache mismatch")
    require(np.array_equal(values["pose"], arrays["pose"][index]), "Prediction pose/cache mismatch")
    require(np.issubdtype(values["prediction"].dtype, np.integer), "Predictions must be integer class IDs")
    require(np.all((values["prediction"] >= 0) & (values["prediction"] < len(classes))), "Prediction class out of range")
    result = metrics(np, values["y"], values["prediction"], values["groups"], values["logits"], classes)
    return values, result


def compare_metrics(actual, expected, description):
    aliases = {"records": "records", "groups": "groups", "accuracy": "micro_accuracy",
               "micro_accuracy": "micro_accuracy", "group_balanced_accuracy": "equal_batch_accuracy",
               "macro_class_recall": "macro_class_recall", "macro_f1": "macro_f1",
               "cross_entropy": "cross_entropy", "group_balanced_cross_entropy": "equal_batch_cross_entropy"}
    for key, reference_key in aliases.items():
        require(key in actual and math.isclose(actual[key], expected[reference_key], rel_tol=1e-10, abs_tol=1e-10),
                "Stored metric differs from independent recomputation: " + description + " / " + key)
    require(actual["confusion_matrix"] == expected["confusion_matrix"], "Confusion matrix mismatch: " + description)
    stored_groups = {row["group"]: row for row in actual["per_group"]}
    require(set(stored_groups) == {row["group"] for row in expected["per_group"]}, "Per-group coverage mismatch")
    for row in expected["per_group"]:
        old = stored_groups[row["group"]]
        for key in ("records", "accuracy", "cross_entropy", "class_index"):
            require(math.isclose(old[key], row[key], rel_tol=1e-10, abs_tol=1e-10),
                    "Per-group metric mismatch: " + description + " / " + key)
    stored_classes = {row["class_index"]: row for row in actual["per_class"]}
    for row in expected["per_class"]:
        old = stored_classes[row["class_index"]]
        for key in ("records", "recall", "precision", "f1"):
            require(math.isclose(old[key], row[key], rel_tol=1e-10, abs_tol=1e-10),
                    "Per-class metric mismatch: " + description + " / " + key)


def verify_marker(directory, filename, signature):
    marker = load_json(directory / filename)
    require(marker["status"] == "complete" and marker["run_signature"] == signature, "Invalid completion marker")
    for name, checksum in marker["files"].items():
        path = (directory / name).resolve()
        require(directory.resolve() in path.parents, "Unsafe artifact path in completion marker")
        require(sha256(path) == checksum, "Artifact hash mismatch: " + str(path))
    return marker


def verify_checkpoint(np, checkpoint, split, norm_path, signature, config, seed, epochs):
    require(checkpoint["split"] == split, "Checkpoint split differs from saved JSON")
    require(checkpoint["run_signature"] == signature, "Checkpoint run signature differs")
    require(checkpoint["model_config"] == config, "Checkpoint model configuration differs from frozen preset")
    require(checkpoint["seed"] == seed and checkpoint["epochs"] == epochs, "Checkpoint seed/epoch mismatch")
    require(checkpoint["outer_test_evaluated"] is False, "Final/inner checkpoint was marked test-evaluated")
    require(checkpoint["normalization_clip"] == 8.0, "Normalization clipping differs from protocol")
    with np.load(norm_path, allow_pickle=False) as norms:
        require(set(norms.files) == set(checkpoint["normalization"]), "Checkpoint normalization key mismatch")
        for key in norms.files:
            require(np.array_equal(np.asarray(checkpoint["normalization"][key], np.float32), norms[key]),
                    "Checkpoint normalization differs from saved training-only normalization")
    for name, tensor in checkpoint["state_dict"].items():
        require(bool(tensor.isfinite().all()), "Nonfinite checkpoint tensor: " + name)


def run_audit(np, directory, arrays, manifest, protocol, features, source_dir):
    import torch
    run = load_json(directory / "run.json")
    signature = run["run_signature"]
    classes = manifest["classes"]
    require(run["classes"] == classes and run["records"] == 27999 and run["groups"] == 28,
            "Run identity/count mismatch")
    require(run["cache_manifest_sha256"] == sha256(features / "manifest.json"), "Run used a different cache")
    for name, checksum in run["cache_hashes"].items():
        require(sha256(features / name) == checksum, "Run cache input hash mismatch: " + name)
    for name, checksum in run["source_hashes"].items():
        require(sha256(directory / "sources" / name) == checksum, "Archived training source hash mismatch: " + name)
        if source_dir is not None:
            require(sha256(source_dir / name) == checksum, "Current training source differs from run: " + name)
    require(run["environment"]["amp"] is False and run["environment"]["tf32"] is False,
            "Precision contract differs from frozen protocol")
    candidates = protocol["frozen_search_space"]["presets"]
    configs = {name: {**protocol["frozen_search_space"]["common"], **config} for name, config in candidates.items()}
    payload = {"version": run["version"], "source_hashes": run["source_hashes"],
               "cache_hashes": run["cache_hashes"], "settings": run["settings"], "candidates": configs}
    recomputed_signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    require(recomputed_signature == signature, "Run signature cannot be reproduced from immutable inputs")
    completion = verify_marker(directory, "COMPLETED.json", signature)
    seal = load_json(directory / "FINAL_MODELS_SEALED.json")
    require(seal["run_signature"] == signature and seal["inner_jobs_complete"] == 48 and
            seal["outer_refits_complete"] == 4 and seal["outer_tests_evaluated_at_sealing"] is False,
            "Invalid final-model seal")
    seal_time = dt.datetime.fromisoformat(seal["sealed_at_utc"])
    require(dt.datetime.fromisoformat(completion["completed_at_utc"]) >= seal_time,
            "Outer evaluation completion predates final model seal")
    reported = load_json(directory / "metrics.json")
    require(reported["oof_exactly_once"] is True and reported["class_order"] == classes, "OOF declaration mismatch")
    reported_folds = {row["outer_pose"]: row for row in reported["folds"]}
    require(set(reported_folds) == set(range(4)), "Missing/duplicated outer fold metric entry")
    folds, norms, inner_jobs = [], [], []
    assembled_logits = np.full((27999, 7), np.nan, dtype=np.float32)
    coverage = np.zeros(27999, dtype=np.int64)
    for outer in range(4):
        outer_dir = directory / f"outer_{outer}"
        evidence = {name: [] for name in candidates}
        for inner in range(4):
            if inner == outer:
                continue
            inner_dir = outer_dir / f"inner_{inner}"
            norm_json = load_json(inner_dir / "norm.json")
            train_expected = np.flatnonzero((arrays["pose"] != outer) & (arrays["pose"] != inner))
            exact_indices(np, norm_json["training_indices"], train_expected, "normalization fit indices")
            require(set(norm_json["training_groups"]) == set(arrays["groups"][train_expected].tolist()),
                    "Normalization fit groups differ")
            norm_check = verify_normalization(np, inner_dir / "norm.npz", arrays, train_expected)
            norm_check.update(outer_pose=outer, inner_pose=inner)
            norms.append(norm_check)
            for name, config in configs.items():
                job_dir = inner_dir / name
                job_marker = verify_marker(job_dir, "COMPLETED.json", signature)
                require(dt.datetime.fromisoformat(job_marker["completed_at_utc"]) <= seal_time,
                        "An inner job completed after final model sealing")
                split = load_json(job_dir / "split.json")
                _, validation = verify_split(np, split, arrays, outer, inner)
                result = load_json(job_dir / "result.json")
                require(result["outer_pose"] == outer and result["inner_pose"] == inner and result["candidate"] == name,
                        "Inner job identity mismatch")
                _, validation_metrics = verify_predictions(np, job_dir / "validation_outputs.npz", np.sort(validation), arrays, classes)
                compare_metrics(result["validation_metrics"], validation_metrics, str(job_dir))
                history = load_json(job_dir / "history.json")
                require([row["epoch"] for row in history] == list(range(1, len(history) + 1)), "Noncontiguous epoch history")
                require(1 <= len(history) <= protocol["inner_selection"]["maximum_epochs"], "Invalid epoch count")
                chosen = min(history, key=lambda row: (-row["validation_metrics"]["group_balanced_accuracy"],
                                                       row["validation_metrics"]["group_balanced_cross_entropy"], row["epoch"]))
                require(result["best_epoch"] == chosen["epoch"] and result["epochs_run"] == len(history),
                        "Selected checkpoint epoch violates validation-only rule")
                require(result["validation_metrics"] == chosen["validation_metrics"], "Selected metrics/history mismatch")
                seed = 20261007 + outer * 100 + inner * 10
                require(result["seed"] == seed and result["outer_test_evaluated"] is False, "Inner seed/test policy mismatch")
                checkpoint = torch.load(job_dir / "best.pt", map_location="cpu", weights_only=True)
                verify_checkpoint(np, checkpoint, split, inner_dir / "norm.npz", signature, config, seed, chosen["epoch"])
                require(checkpoint["candidate"] == name and checkpoint["class_order"] == classes, "Checkpoint identity mismatch")
                parameters = sum(tensor.numel() for tensor in checkpoint["state_dict"].values())
                require(parameters == result["parameter_count"], "Saved parameter count mismatch")
                evidence[name].append(result)
                inner_jobs.append({"outer_pose": outer, "inner_pose": inner, "candidate": name,
                                   "best_epoch": chosen["epoch"], "group_accuracy": validation_metrics["equal_batch_accuracy"],
                                   "parameter_count": parameters})
        selection = load_json(outer_dir / "selection.json")
        recomputed_candidates = []
        for name, jobs in evidence.items():
            recomputed_candidates.append({
                "candidate": name,
                "mean_group_accuracy": float(np.mean([row["validation_metrics"]["group_balanced_accuracy"] for row in jobs])),
                "mean_group_cross_entropy": float(np.mean([row["validation_metrics"]["group_balanced_cross_entropy"] for row in jobs])),
                "parameter_count": jobs[0]["parameter_count"],
                "best_inner_epochs": [row["best_epoch"] for row in sorted(jobs, key=lambda row: row["inner_pose"])],
            })
        require(selection["candidates"] == recomputed_candidates, "Model-selection evidence differs from inner results")
        winner = min(recomputed_candidates, key=lambda row: (-row["mean_group_accuracy"], row["mean_group_cross_entropy"],
                                                            row["parameter_count"], row["candidate"]))
        epochs = int(math.ceil(float(np.median(winner["best_inner_epochs"]))))
        require(selection["selected_candidate"] == winner["candidate"] and selection["refit_epochs"] == epochs,
                "Outer model or refit duration violates inner-only selection")
        require(selection["outer_test_evaluated"] is False, "Selection was marked test-evaluated")
        refit_marker = verify_marker(outer_dir, "REFIT_COMPLETED.json", signature)
        require(dt.datetime.fromisoformat(refit_marker["completed_at_utc"]) <= seal_time,
                "Refit completed after final model sealing")
        for name, checksum in seal["outer_artifacts"][str(outer)].items():
            require(sha256(outer_dir / name) == checksum, "Sealed final artifact changed: " + name)
        split = load_json(outer_dir / "refit_split.json")
        train, test = verify_split(np, split, arrays, outer)
        norm_check = verify_normalization(np, outer_dir / "final_norm.npz", arrays, train)
        norm_check.update(outer_pose=outer, inner_pose=None)
        norms.append(norm_check)
        seed = 20261007 + outer * 100 + 99
        require(selection["final_seed"] == seed, "Final seed differs from frozen protocol")
        checkpoint = torch.load(outer_dir / "final.pt", map_location="cpu", weights_only=True)
        verify_checkpoint(np, checkpoint, split, outer_dir / "final_norm.npz", signature,
                          configs[winner["candidate"]], seed, epochs)
        require(checkpoint["selection_sha256"] == sha256(outer_dir / "selection.json"), "Checkpoint selection hash mismatch")
        refit_history = load_json(outer_dir / "refit_history.json")
        require([row["epoch"] for row in refit_history] == list(range(1, epochs + 1)), "Refit epoch count mismatch")
        require(all("validation_metrics" not in row and "test_metrics" not in row for row in refit_history),
                "Refit history contains forbidden validation/test stopping measurements")
        prediction, score = verify_predictions(np, outer_dir / "test_outputs.npz", np.sort(test), arrays, classes)
        compare_metrics(reported_folds[outer]["metrics"], score, "outer " + str(outer))
        compare_metrics(load_json(outer_dir / "test_metrics.json")["metrics"], score, "outer test file " + str(outer))
        require(reported_folds[outer]["candidate"] == winner["candidate"] and reported_folds[outer]["epochs"] == epochs,
                "Fold reporting uses different model/epoch")
        assembled_logits[prediction["indices"]] = prediction["logits"]
        coverage[prediction["indices"]] += 1
        folds.append({"outer_pose": outer, "candidate": winner["candidate"], "epochs": epochs,
                      "seed": seed, "metrics": score, "final_checkpoint_sha256": sha256(outer_dir / "final.pt")})
        print("verified outer", outer, "group_accuracy", score["equal_batch_accuracy"], flush=True)
    require(np.all(coverage == 1) and np.isfinite(assembled_logits).all(), "Outer tests do not cover every cache row exactly once")
    oof, score = verify_predictions(np, directory / "oof_predictions.npz", np.arange(27999), arrays, classes)
    require(np.array_equal(oof["indices"], np.arange(27999)), "OOF rows must preserve original cache order")
    require(np.array_equal(oof["logits"], assembled_logits), "OOF logits differ from four final test files")
    compare_metrics(reported["primary"], score, "primary OOF")
    require(reported["meets_numerical_reference_target"] == (score["equal_batch_accuracy"] >= 0.8655),
            "Target claim does not match independently recomputed primary score")
    subsets = {}
    for name, subset in reported["subsets"].items():
        selected = np.isin(oof["y"], [classes.index(value) for value in subset["classes"]])
        subset_score = metrics(np, oof["y"][selected], oof["prediction"][selected], oof["groups"][selected],
                               oof["logits"][selected], classes)
        compare_metrics(subset["metrics"], subset_score, name)
        require(subset["original_seven_class_predictions"] is True, "Subset metrics must keep seven-class predictions")
        subsets[name] = subset_score
    return {"status": "passed", "run_signature": signature, "inner_jobs_verified": len(inner_jobs),
            "normalization_files_recomputed": len(norms), "outer_models_verified": len(folds),
            "oof_rows_exactly_once": 27999, "primary": score, "folds": folds, "subsets": subsets,
            "inner_jobs": inner_jobs, "normalization_checks": norms,
            "meets_numerical_reference_target": score["equal_batch_accuracy"] >= 0.8655,
            "limits": "Artifact consistency, saved split isolation, normalization, selection and metrics checked. Historical test exposure and correlated stationary repetitions remain limitations."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--cache-source-dir", type=Path,
                        help="Original cache producer source snapshot, if different from current training source")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Run numerical verification on the authorized laboratory Linux host")
    if args.output.exists():
        parser.error("Audit output already exists; use a new path")
    import numpy as np
    started = time.monotonic()
    report = {"status": "running", "hostname": socket.gethostname(), "platform": platform.platform(),
              "python": sys.version, "numpy": np.__version__,
              "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "verifier_sha256": sha256(__file__), "protocol_sha256": sha256(args.protocol)}
    error = None
    try:
        protocol = load_json(args.protocol)
        arrays, manifest, report["cache"] = cache_audit(np, args.features, protocol, args.cache_source_dir)
        if args.run is not None:
            require(load_json(args.run / "run.json")["protocol_sha256"] == report["protocol_sha256"],
                    "Provided frozen protocol differs from the training run")
            report["run"] = run_audit(np, args.run, arrays, manifest, protocol, args.features, args.source_dir)
        report["status"] = "passed"
    except Exception as caught:
        error = caught
        report["status"] = "failed"
        report["error_type"] = type(caught).__name__
        report["error"] = str(caught)
    report["elapsed_seconds"] = time.monotonic() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "elapsed_seconds": report["elapsed_seconds"], "error": report.get("error")}), flush=True)
    if error is not None:
        raise error


if __name__ == "__main__":
    main()

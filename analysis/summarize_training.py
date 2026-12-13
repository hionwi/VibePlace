#!/usr/bin/env python3
"""Audit completed grouped CNN folds and produce descriptive figures on Linux.

Example:
  python summarize_training.py --results-root /path/to/training-v1 \
      --output /path/to/training-v1-summary --require-complete

Only finalized COMPLETED.json folds are read. This script never selects models,
fits thresholds, changes training files, or treats repeated records as independent
trials. A partial snapshot is allowed unless --require-complete is supplied.
"""

import argparse
import csv
import hashlib
import json
import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

if sys.platform != "linux":
    raise SystemExit("Run this research summary on the laboratory Linux host; Windows is for editing and transfer.")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


CLASSES = ("bed", "desk", "shelf", "sofa")
BRANCHES = ("audio", "fusion")
PREFIXES = np.asarray([0.5, 1.0, 2.0, 3.0])
COLORS = {"audio": "#0072B2", "fusion": "#D55E00"}


def load_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer_vector(values, name):
    values = np.asarray(values)
    require(values.ndim == 1 and values.dtype.kind in "iu", f"Invalid integer vector: {name}")
    return values.astype(np.int64, copy=False)


def weights_for_groups(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return len(groups) / (len(counts) * counts[inverse])


def metrics(target, prediction, weights=None):
    if weights is None:
        weights = np.ones(len(target), dtype=np.float64)
    confusion = np.zeros((4, 4), dtype=np.float64)
    np.add.at(confusion, (target, prediction), weights)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    true_positive = confusion.diagonal()
    recall = np.divide(true_positive, support, out=np.zeros(4), where=support > 0)
    precision = np.divide(true_positive, predicted, out=np.zeros(4), where=predicted > 0)
    f1 = np.divide(2 * recall * precision, recall + precision, out=np.zeros(4), where=recall + precision > 0)
    return {"n_records": len(target), "accuracy": float(true_positive.sum() / weights.sum()),
            "balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean()),
            "confusion_matrix": confusion.tolist(), "support": support.tolist(),
            "class_accuracy": dict(zip(CLASSES, recall.tolist())),
            "class_precision": dict(zip(CLASSES, precision.tolist())),
            "class_f1": dict(zip(CLASSES, f1.tolist()))}


def prefix_metrics(target, groups, logits):
    weights = weights_for_groups(groups)
    return [{"prefix_seconds": float(seconds),
             "pooled_metrics": metrics(target, logits[prefix].argmax(axis=1)),
             "batch_balanced_metrics": metrics(target, logits[prefix].argmax(axis=1), weights)}
            for prefix, seconds in enumerate(PREFIXES)]


def verify_metric(actual, saved, name):
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "confusion_matrix", "support"):
        require(np.allclose(actual[key], saved[key], atol=1e-8, rtol=1e-7), f"Metric mismatch: {name}/{key}")
    require(actual["n_records"] == saved["n_records"], f"Record count mismatch: {name}")


def read_fold(directory, branch, fold_id):
    marker = load_json(directory / "COMPLETED.json")
    require(marker["branch"] == branch and marker["fold_id"] == fold_id, f"Marker identity mismatch: {directory}")
    verified = {}
    for filename, key in (("best.pt", "checkpoint_sha256"), ("result.json", "result_sha256"),
                          ("test_outputs.npz", "test_outputs_sha256")):
        verified[filename] = sha256(directory / filename)
        require(verified[filename] == marker[key], f"Hash mismatch: {directory / filename}")
    result = load_json(directory / "result.json")
    require(result["branch"] == branch and result["fold_id"] == fold_id, f"Result identity mismatch: {directory}")
    require(result.get("trained") is True and result.get("training_complete") is True, f"Unfinished model: {directory}")
    require(result["run_signature"] == marker["run_signature"], f"Run signature mismatch: {directory}")
    require(result["checkpoint_sha256"] == verified["best.pt"], f"Checkpoint provenance mismatch: {directory}")
    require(tuple(result["class_order"]) == CLASSES, f"Unexpected class order: {directory}")
    with np.load(directory / "test_outputs.npz", allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in ("indices", "y", "groups", "logits", "prefix_seconds", "class_order")}
    require(tuple(arrays.pop("class_order").tolist()) == CLASSES, f"NPZ class order mismatch: {directory}")
    require(np.array_equal(arrays.pop("prefix_seconds"), PREFIXES), f"Prefix mismatch: {directory}")
    for key in ("indices", "y", "groups"):
        arrays[key] = integer_vector(arrays[key], f"{directory}/{key}")
    n = len(arrays["indices"])
    require(n > 0 and arrays["y"].shape == arrays["groups"].shape == (n,), f"Test shape mismatch: {directory}")
    require(arrays["logits"].shape == (4, n, 4) and np.isfinite(arrays["logits"]).all(), f"Invalid logits: {directory}")
    require(len(np.unique(arrays["indices"])) == n and np.all(arrays["indices"] >= 0), f"Duplicate/negative indices: {directory}")
    require(set(arrays["y"].tolist()) == set(range(4)), f"Missing or invalid test classes: {directory}")
    split = result["split"]
    require(split["fold_id"] == fold_id and tuple(split["class_order"]) == CLASSES, f"Split identity mismatch: {directory}")
    index_sets, group_sets = [], []
    for role in ("train", "val", "test"):
        indices = integer_vector(split[role + "_indices"], f"{directory}/{role}_indices")
        group_ids = integer_vector(split[role + "_groups"], f"{directory}/{role}_groups")
        require(len(np.unique(indices)) == len(indices) and len(indices) > 0, f"Invalid split indices: {directory}/{role}")
        require(len(np.unique(group_ids)) == len(group_ids) and len(group_ids) > 0, f"Invalid split groups: {directory}/{role}")
        index_sets.append(set(indices.tolist()))
        group_sets.append(set(group_ids.tolist()))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        require(not index_sets[a] & index_sets[b] and not group_sets[a] & group_sets[b], f"Split leakage: {directory}")
    require(np.array_equal(arrays["indices"], split["test_indices"]), f"Test order mismatch: {directory}")
    require(set(arrays["groups"].tolist()) == group_sets[2] and len(group_sets[2]) == 4, f"Test group mismatch: {directory}")
    universe = set.union(*index_sets)
    all_groups = set.union(*group_sets)
    require(universe == set(range(len(universe))) and len(all_groups) == 16, f"Unexpected dataset universe: {directory}")
    for group in group_sets[2]:
        require(len(np.unique(arrays["y"][arrays["groups"] == group])) == 1, f"Multiple classes in group {group}")
    rows = prefix_metrics(arrays["y"], arrays["groups"], arrays["logits"])
    saved_rows = result["test_by_prefix"]
    require(len(saved_rows) == 4, f"Missing result prefixes: {directory}")
    for row, saved in zip(rows, saved_rows):
        require(row["prefix_seconds"] == saved["prefix_seconds"], f"Result prefix order mismatch: {directory}")
        verify_metric(row["pooled_metrics"], saved["metrics"], str(directory))
        verify_metric(row["batch_balanced_metrics"], saved["batch_balanced_metrics"], str(directory))
    return {"branch": branch, "fold_id": fold_id, "directory": str(directory), "result": result,
            "arrays": arrays, "prefix_results": rows, "verified_sha256": verified,
            "universe": universe, "all_groups": all_groups}


def summarize(folds):
    first = folds[0]
    for fold in folds:
        for key in ("run_signature", "feature_hashes", "source_hashes"):
            require(fold["result"][key] == first["result"][key], f"Mixed runs: {key}")
        require(fold["universe"] == first["universe"] and fold["all_groups"] == first["all_groups"], "Dataset universe differs between folds")
    branches = {}
    for branch in BRANCHES:
        selected = [fold for fold in folds if fold["branch"] == branch]
        if not selected:
            continue
        indices = np.concatenate([fold["arrays"]["indices"] for fold in selected])
        groups = np.concatenate([fold["arrays"]["groups"] for fold in selected])
        y = np.concatenate([fold["arrays"]["y"] for fold in selected])
        logits = np.concatenate([fold["arrays"]["logits"] for fold in selected], axis=1)
        require(len(np.unique(indices)) == len(indices), f"Repeated held-out record across {branch} folds")
        expected_groups = sum(len(np.unique(fold["arrays"]["groups"])) for fold in selected)
        require(len(np.unique(groups)) == expected_groups, f"Repeated held-out group across {branch} folds")
        complete = len(selected) == 4
        if complete:
            require(set(indices.tolist()) == first["universe"], f"Incomplete held-out coverage: {branch}")
        branches[branch] = {"completed_folds": [fold["fold_id"] for fold in selected],
                            "complete_four_fold_evaluation": complete, "held_out_records": len(indices),
                            "held_out_groups": len(np.unique(groups)), "prefix_results": prefix_metrics(y, groups, logits)}
    for fold_id in range(4):
        paired = [fold for fold in folds if fold["fold_id"] == fold_id]
        if len(paired) == 2:
            for key in ("indices", "y", "groups"):
                require(np.array_equal(paired[0]["arrays"][key], paired[1]["arrays"][key]), f"Unpaired branch test data in fold {fold_id}/{key}")
    return branches


def save_csv(output, folds, branches):
    columns = ["branch", "fold", "prefix_seconds", "weighting", "class", "support", "recall", "precision", "f1"]
    with (output / "per_class_by_fold.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        entries = [(fold["branch"], str(fold["fold_id"]), fold["prefix_results"]) for fold in folds]
        entries += [(branch, "pooled_held_out", value["prefix_results"]) for branch, value in branches.items()]
        for branch, fold_id, rows in entries:
            for row in rows:
                for weighting, key in (("record", "pooled_metrics"), ("equal_batch", "batch_balanced_metrics")):
                    value = row[key]
                    for i, label in enumerate(CLASSES):
                        writer.writerow({"branch": branch, "fold": fold_id, "prefix_seconds": row["prefix_seconds"],
                                         "weighting": weighting, "class": label, "support": value["support"][i],
                                         "recall": value["class_accuracy"][label], "precision": value["class_precision"][label],
                                         "f1": value["class_f1"][label]})
    with (output / "per_batch.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["branch", "fold", "group", "class", "n_records", "prefix_seconds", "accuracy"])
        writer.writeheader()
        for fold in folds:
            values = fold["arrays"]
            for group in np.unique(values["groups"]):
                mask = values["groups"] == group
                for prefix, seconds in enumerate(PREFIXES):
                    writer.writerow({"branch": fold["branch"], "fold": fold["fold_id"], "group": int(group),
                                     "class": CLASSES[int(values["y"][mask][0])], "n_records": int(mask.sum()),
                                     "prefix_seconds": float(seconds),
                                     "accuracy": float(np.mean(values["logits"][prefix, mask].argmax(axis=1) == values["y"][mask]))})


def setup_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 240, "figure.facecolor": "white", "axes.facecolor": "white"})


def duration_figure(output, folds, branches):
    figure, axis = plt.subplots(figsize=(7.3, 4.7), layout="constrained")
    handles = []
    for branch, values in branches.items():
        for fold in (item for item in folds if item["branch"] == branch):
            accuracy = [row["batch_balanced_metrics"]["balanced_accuracy"] * 100 for row in fold["prefix_results"]]
            axis.plot(PREFIXES, accuracy, color=COLORS[branch], alpha=0.3, linewidth=1, marker=".", markersize=5)
        accuracy = [row["batch_balanced_metrics"]["balanced_accuracy"] * 100 for row in values["prefix_results"]]
        handle, = axis.plot(PREFIXES, accuracy, color=COLORS[branch], linewidth=2.6, marker="o", markersize=6,
                            label=f"{branch}: pooled held-out ({len(values['completed_folds'])}/4 folds)")
        handles.append(handle)
    handles.append(Line2D([0], [0], color="#555555", alpha=0.4, linewidth=1, label="Thin lines: individual folds"))
    axis.legend(handles=handles, loc="lower right", fontsize=8)
    axis.set(xlabel="Observed vibration prefix (s)", ylabel="Batch-balanced macro recall (%)",
             title="Known-surface accuracy across observation lengths", xticks=PREFIXES, ylim=(-2, 102))
    axis.grid(axis="y", alpha=0.2)
    figure.get_layout_engine().set(rect=(0, 0.09, 1, 0.91))
    figure.text(0.02, 0.025, "Descriptive fold variation; correlated repeats. Prefix duration excludes device and processing latency.", fontsize=8)
    figure.savefig(output / "duration_accuracy.png")
    plt.close(figure)


def confusion_panel(axis, matrix, title):
    matrix = np.asarray(matrix, dtype=np.float64)
    total = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(matrix * 100, total, out=np.zeros_like(matrix), where=total > 0)
    picture = axis.imshow(percentages, vmin=0, vmax=100, cmap="Blues", interpolation="nearest")
    for row in range(4):
        for column in range(4):
            value = percentages[row, column]
            axis.text(column, row, f"{value:.1f}%\n{int(round(matrix[row, column]))}", ha="center", va="center",
                      fontsize=7.1, color="white" if value >= 58 else "#17202A")
    axis.set(xticks=range(4), yticks=range(4), xticklabels=CLASSES, yticklabels=CLASSES, title=title)
    axis.tick_params(axis="both", labelsize=8, length=0)
    return picture


def confusion_figures(output, folds, branches):
    for kind in ("prefix", "fold"):
        figure, axes = plt.subplots(2, 4, figsize=(12.7, 6.3), layout="constrained", squeeze=False)
        picture = None
        for row, branch in enumerate(BRANCHES):
            for column in range(4):
                axis = axes[row, column]
                title = f"{branch} / {PREFIXES[column]:g} s" if kind == "prefix" else f"{branch} / fold {column} / 3 s"
                value = None
                if kind == "prefix" and branch in branches:
                    value = branches[branch]["prefix_results"][column]
                elif kind == "fold":
                    fold = next((item for item in folds if item["branch"] == branch and item["fold_id"] == column), None)
                    if fold:
                        value = fold["prefix_results"][-1]
                if value is None:
                    axis.set_title(title)
                    axis.text(0.5, 0.5, "No completed fold", transform=axis.transAxes, ha="center")
                    axis.set_axis_off()
                    continue
                picture = confusion_panel(axis, value["pooled_metrics"]["confusion_matrix"], title)
                if column == 0:
                    axis.set_ylabel("True surface")
                if row == 1:
                    axis.set_xlabel("Predicted surface")
        if picture is not None:
            colorbar = figure.colorbar(picture, ax=axes.ravel().tolist(), shrink=0.8, pad=0.015)
            colorbar.set_label("Within-class records (%)")
        heading = "Pooled held-out confusion by prefix" if kind == "prefix" else "Held-out confusion by fold at 3 seconds"
        figure.suptitle(heading, fontsize=13)
        figure.get_layout_engine().set(rect=(0, 0.07, 1, 0.93))
        figure.text(0.015, 0.02, "Cells show raw row-normalized percentage and record count. Repeated records within a collection batch are correlated.", fontsize=8)
        filename = "confusion_by_prefix.png" if kind == "prefix" else "confusion_by_fold_3s.png"
        figure.savefig(output / filename)
        plt.close(figure)


def write_report(output, summary):
    branches, folds = summary["branches"], summary["folds"]
    env = summary["training_environment"]
    lines = ["# VibePlace grouped CNN results", "", f"Status: **{summary['status']}**. "
             f"Dataset: {summary['dataset_records']:,} usable records across {summary['dataset_groups']} collection batches; "
             f"{len(folds)}/8 branch/fold results finalized and hash-verified.", "",
             f"Training host: `{env.get('hostname', 'unavailable')}`; GPU: `{env.get('gpu_name', 'unavailable')}`; "
             f"PyTorch: `{env.get('torch', 'unavailable')}`. Generated {summary['generated_at_utc']}.", "",
             "Each fold holds out one complete batch per surface, validates the next batch in UTC order, "
             "and trains on the other two. Checkpoint selection uses validation loss. Whole-batch splits "
             "and all four prefixes remain linked to their original records. Metrics below are recomputed "
             "from saved test logits and checked against each finalized result.", "",
             "| Branch | Completed folds | Held-out records | Held-out batches |", "|---|---|---:|---:|"]
    for branch, values in branches.items():
        lines.append(f"| {branch} | {values['completed_folds']} | {values['held_out_records']:,} | {values['held_out_groups']} |")
    lines += ["", "Each held-out batch receives equal total weight in the primary macro recall and macro F1. "
              "Raw pooled accuracy weights every record equally. Partial snapshots include only completed folds.", "",
              "| Branch | Prefix (s) | Batch-balanced macro recall | Batch-balanced macro F1 | Raw pooled accuracy |",
              "|---|---:|---:|---:|---:|"]
    for branch, values in branches.items():
        for row in values["prefix_results"]:
            weighted, raw = row["batch_balanced_metrics"], row["pooled_metrics"]
            lines.append(f"| {branch} | {row['prefix_seconds']:g} | {weighted['balanced_accuracy']:.2%} | {weighted['macro_f1']:.2%} | {raw['accuracy']:.2%} |")
    lines += ["", "![Accuracy by observed prefix](duration_accuracy.png)", "",
              "Thin lines show individual folds; thick lines pool held-out predictions. The horizontal axis "
              "is the observed signal prefix. Phone buffering, feature extraction, inference and motor-stop "
              "latency require separate on-device measurements.", "", "## Per-fold results at 3 seconds", "",
              "Each class has one held-out batch per fold, so class recalls also describe individual batch performance.", "",
              "| Branch | Fold | Best epoch / run epochs | Bed recall | Desk recall | Shelf recall | Sofa recall |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for fold in folds:
        recall = fold["prefix_results"][-1]["pooled_metrics"]["class_accuracy"]
        values = " | ".join(f"{recall[label]:.2%}" for label in CLASSES)
        lines.append(f"| {fold['branch']} | {fold['fold_id']} | {fold['selected_epoch']} / {fold['epochs_completed']} | {values} |")
    lines += ["", "![Pooled confusion by prefix](confusion_by_prefix.png)", "",
              "![Per-fold confusion at 3 seconds](confusion_by_fold_3s.png)", "", "## Interpretation limits", ""]
    lines += ["- " + warning for warning in summary["interpretation_limits"]]
    lines += ["", "The mobile candidate remains **fusion / fold 0**, fixed before test scores. "
              "This summary performs no model selection, threshold fitting, quantization calibration or early-exit tuning.", "",
              "Detailed values: [summary.json](summary.json), [per-class CSV](per_class_by_fold.csv), "
              "[per-batch CSV](per_batch.csv). Raw confusion figures use record counts; equal-batch metrics "
              "are stored separately in JSON and CSV.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--require-complete", action="store_true", help="Require audio and fusion, all four folds each")
    args = parser.parse_args()
    root, output = args.results_root.resolve(), args.output.resolve()
    require(root.is_dir(), f"Training directory does not exist: {root}")
    require(root != output and root not in output.parents, "Use an output directory outside the training tree to preserve trainer artifacts")
    folds = []
    missing = []
    for branch in BRANCHES:
        for fold_id in range(4):
            directory = root / branch / f"fold_{fold_id}"
            if (directory / "COMPLETED.json").is_file():
                folds.append(read_fold(directory, branch, fold_id))
            else:
                missing.append(f"{branch}/fold_{fold_id}")
    require(bool(folds), "No finalized folds found")
    require(not args.require_complete or not missing, "Waiting for finalized folds: " + ", ".join(missing))
    branches = summarize(folds)
    limits = [
        "Continuous repeats within each collection batch share contact conditions. The effective diversity is 16 batches; thousands of records do not establish independent placement-trial replication.",
        "Folds share training data. Fold variation is descriptive; record-level confidence intervals and significance claims are omitted.",
        "The current data already informed architecture development. These are exploratory results on the existing collection, with batch, pose, date, room and background sound potentially co-varying.",
        "Evaluation covers four registered surfaces. Unknown-surface rejection, calibrated confidence and the reliability/time tradeoff of adaptive stopping remain unvalidated.",
        "The earlier approximately 1,600-record ridge probe used a different sample set. Raw score changes against that probe do not estimate a paired model-only improvement; a comparison requires matching records, groups, splits and preprocessing.",
        "These figures report model predictions on stored prefixes. Laboratory runtime and nominal prefix length do not establish phone measurement or inference latency.",
    ]
    if missing:
        limits.insert(0, "This snapshot is partial: " + ", ".join(missing) + " have no finalized result. Branch curves can summarize different held-out batches until all folds finish.")
    metadata_keys = ("selected_epoch", "epochs_completed", "best_validation_loss", "parameter_count", "elapsed_fold_seconds", "finished_at_utc")
    fold_summaries = []
    for fold in folds:
        value = {key: fold[key] for key in ("branch", "fold_id", "directory", "verified_sha256", "prefix_results")}
        value.update({key: fold["result"][key] for key in metadata_keys})
        value["held_out_batches"] = fold["result"]["held_out_batches"]
        fold_summaries.append(value)
    first = folds[0]
    summary = {"schema": "vibeplace-training-descriptive-summary-v1", "status": "complete" if not missing else "partial",
               "generated_at_utc": datetime.now(timezone.utc).isoformat(), "source_directory": str(root),
               "run_signature": first["result"]["run_signature"], "feature_hashes": first["result"]["feature_hashes"],
               "training_source_hashes": first["result"]["source_hashes"],
               "summary_environment": {"hostname": socket.gethostname(), "platform": platform.platform(),
                                       "python": sys.version, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                                       "source_sha256": sha256(Path(__file__))},
               "training_environment": load_json(root / "environment.json"),
               "training_configuration": load_json(root / "configuration.json"),
               "dataset_records": len(first["universe"]), "dataset_groups": len(first["all_groups"]),
               "class_order": list(CLASSES), "prefix_seconds": PREFIXES.tolist(),
               "branches": branches, "folds": fold_summaries, "missing_folds": missing,
               "interpretation_limits": limits,
               "mobile_candidate": {"branch": "fusion", "fold_id": 0, "selection": "fixed before test results"}}
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output, folds, branches)
    setup_style()
    duration_figure(output, folds, branches)
    confusion_figures(output, folds, branches)
    write_report(output, summary)
    summary["artifact_sha256"] = {name: sha256(output / name) for name in
                                  ("report.md", "per_class_by_fold.csv", "per_batch.csv", "duration_accuracy.png",
                                   "confusion_by_prefix.png", "confusion_by_fold_3s.png")}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "completed_folds": len(folds), "report": str(output / "report.md")}, indent=2))


if __name__ == "__main__":
    main()

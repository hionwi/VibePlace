#!/usr/bin/env python3
"""Refit previously validation-selected legacy models on all outer-training groups.

Laboratory Linux only. The exact old outer-test indices are retained. Inner
train+validation groups are combined after configurations/epochs are fixed.
Example:
  python refit_selected_mlp.py --features /path/features-v1 \
    --extra-features /path/legacy_views.npz --tabular-source /path/tabular-legacy \
    --residual-source /path/residual-v2 --output /path/refit-75pct

Dependencies: numpy, torch, explore_tabular_models.py, train_residual_mlp.py.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import platform
import socket
import sys
import time

if sys.platform != "linux":
    raise SystemExit("Run this research experiment on the laboratory Linux host; Windows is for editing and transfer.")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import explore_tabular_models as base
import train_residual_mlp as residual_module


VERSION = "vibeplace-fixed-inner-selection-outer-refit-v1"
FAMILIES = ["ridge", "tabular_mlp", "plain", "residual"]
CLASSES = base.CLASSES


def source_artifact(directory, hashes, extra_hash, view, expected_split, y, groups):
    marker = base.read_json(directory / "COMPLETED.json")
    base.require(isinstance(marker.get("sha256"), dict), f"Missing source hash manifest: {directory}")
    for name, expected in marker["sha256"].items():
        base.require(base.sha256(directory / name) == expected, f"Source artifact hash mismatch: {directory / name}")
    for name in ("checkpoint.pt", "result.json", "test_outputs.npz"):
        base.require(name in marker["sha256"], f"Source marker omits {name}: {directory}")
    checkpoint = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
    result = base.read_json(directory / "result.json")
    provenance = checkpoint["provenance"]
    base.require(provenance["feature_hashes"] == hashes, f"Source cache mismatch: {directory}")
    base.require(checkpoint["class_order"] == CLASSES, f"Source class order mismatch: {directory}")
    if "extra_features_sha256" in provenance:
        base.require(provenance["extra_features_sha256"] == extra_hash, "Source residual view file differs")
        base.require(checkpoint.get("view", provenance.get("view")) == view, "Source residual view differs")
    else:
        external = provenance["feature_specification"]["external_features"]
        matches = [item for item in external if view in item["added_views"]]
        base.require(len(matches) == 1 and matches[0]["npz_sha256"] == extra_hash, "Source tabular view file differs")
        base.require(checkpoint["config"]["view"] == view, "Source tabular selected a different view")
    split = checkpoint["split"]
    for role, expected in zip(("train", "val", "test"), expected_split):
        base.require(np.array_equal(split[role + "_indices"], expected), f"Source {role} indices changed: {directory}")
        base.require(set(split[role + "_groups"]) == set(groups[expected].tolist()), f"Source {role} groups changed: {directory}")
    with np.load(directory / "test_outputs.npz", allow_pickle=False) as source:
        # Read identity/labels only; old predictions never participate in refit selection.
        base.require(np.array_equal(source["indices"], expected_split[2]), "Source outer-test order differs")
        base.require(np.array_equal(source["y"], y[expected_split[2]]) and np.array_equal(source["groups"], groups[expected_split[2]]), "Source test labels/groups differ")
    return {"directory": str(directory), "marker_sha256": base.sha256(directory / "COMPLETED.json"),
            "checkpoint_sha256": marker["sha256"]["checkpoint.pt"], "checkpoint": checkpoint, "result": result}


def selection_plan(args, y, groups, lookup, hashes, extra_hash):
    plans = []
    for fold in range(4):
        inner_train, inner_val, test = base.split_indices(groups, lookup, fold)
        expected = (inner_train, inner_val, test)
        tabular = args.tabular_source / f"fold_{fold}"
        residual = args.residual_source / f"fold_{fold}"
        sources = {"ridge": source_artifact(tabular / "ridge", hashes, extra_hash, args.view, expected, y, groups),
                   "tabular_mlp": source_artifact(tabular / "mlp", hashes, extra_hash, args.view, expected, y, groups),
                   "plain": source_artifact(residual / "plain_selected", hashes, extra_hash, args.view, expected, y, groups),
                   "residual": source_artifact(residual / "residual_selected", hashes, extra_hash, args.view, expected, y, groups)}
        anchor = source_artifact(residual / "ridge_anchor", hashes, extra_hash, args.view, expected, y, groups)
        anchor_alpha = float(anchor["checkpoint"]["alpha"])
        outer_train = np.sort(np.concatenate([inner_train, inner_val]))
        base.require(len(np.unique(outer_train)) == len(outer_train) and not np.intersect1d(outer_train, test).size, "Outer split overlap")
        base.require(len(np.unique(groups[outer_train])) == 12 and len(np.unique(groups[test])) == 4, "Expected 12 outer-training and four test groups")
        base.require(set(outer_train.tolist()) | set(test.tolist()) == set(range(len(y))), "Incomplete outer split")
        for family_number, family in enumerate(FAMILIES):
            source = sources[family]
            checkpoint = source["checkpoint"]
            if family == "ridge":
                config = checkpoint["config"]
                epochs, training = 0, None
            elif family == "tabular_mlp":
                config = checkpoint["config"]
                epochs = int(source["result"]["selected_epoch"])
                training = {"optimizer": config["optimizer"], "learning_rate": config["learning_rate"],
                            "batch_size": config["batch_size"], "label_smoothing": 0.0, "gradient_clip_norm": 5.0}
            else:
                config = checkpoint["config"]
                epochs = int(checkpoint["selected_epoch"])
                training = checkpoint["provenance"]["training"]
            base.require(epochs >= 0 and (training is None or training["optimizer"] == "AdamW"), "Unsupported source training setup")
            plans.append({"fold_id": fold, "family": family, "source_directory": source["directory"],
                          "source_checkpoint_sha256": source["checkpoint_sha256"], "source_marker_sha256": source["marker_sha256"],
                          "config": config, "fixed_epochs": epochs, "training": training,
                          "residual_anchor_alpha": anchor_alpha if family == "residual" else None,
                          "residual_anchor_source_sha256": anchor["checkpoint_sha256"] if family == "residual" else None,
                          "fresh_seed": args.seed + fold * 1009 + family_number * 100003,
                          "original_inner_train_indices": inner_train.tolist(), "original_inner_val_indices": inner_val.tolist(),
                          "refit_train_indices": outer_train.tolist(), "test_indices": test.tolist(),
                          "refit_train_groups": np.unique(groups[outer_train]).tolist(), "test_groups": np.unique(groups[test]).tolist(),
                          "selection_method": "Reused completed inner-validation selection; no new search or outer-test-based stopping"})
    return plans


def fit_ridge(inputs, target, weights, alpha):
    extended = torch.cat([inputs, torch.ones((len(inputs), 1), device=inputs.device)], dim=1)
    gram = extended.T @ (extended * weights[:, None]) / weights.sum()
    rhs = extended.T @ (F.one_hot(target, 4).float() * weights[:, None]) / weights.sum()
    identity = torch.eye(gram.shape[0], device=inputs.device)
    regularizer = identity.clone()
    regularizer[-1, -1] = 0
    return torch.linalg.solve(gram + alpha * regularizer + 1e-7 * identity, rhs)


class RefitRelu(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(108, config["hidden"]), nn.ReLU(),
                                     nn.Dropout(config["dropout"]), nn.Linear(config["hidden"], 4))

    def forward(self, inputs):
        return self.network(inputs)


def train_fixed_epochs(model, inputs, target, weights, plan):
    training, config = plan["training"], plan["config"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=config["weight_decay"])
    generator = torch.Generator(device=inputs.device).manual_seed(plan["fresh_seed"])
    history = []
    for epoch in range(1, plan["fixed_epochs"] + 1):
        model.train()
        order = torch.randperm(len(inputs), generator=generator, device=inputs.device)
        total_loss = 0.0
        for positions in order.split(training["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            batch = inputs[positions]
            loss = F.cross_entropy(model(batch), target[positions], reduction="none", label_smoothing=training["label_smoothing"])
            if plan["family"] == "residual":
                loss = loss + config["residual_penalty"] * model.correction(batch).square().mean(dim=1)
            weighted_loss = (loss * weights[positions]).mean()
            weighted_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip_norm"])
            optimizer.step()
            total_loss += float(weighted_loss.detach()) * len(positions)
        history.append({"epoch": epoch, "training_loss": total_loss / len(inputs)})
    return history


def run_plan(args, plan, features, y, groups, records, provenance):
    family, fold = plan["family"], plan["fold_id"]
    directory = args.output / f"fold_{fold}" / family
    directory.mkdir(parents=True)
    train = np.asarray(plan["refit_train_indices"], dtype=np.int64)
    test = np.asarray(plan["test_indices"], dtype=np.int64)
    mean, std = base.fit_norm(features, train, groups)
    normalization = {"mean": mean.tolist(), "std": std.tolist(), "clip": [-8, 8], "minimum_std": 1e-5,
                     "fitted_on": "all_12_outer_training_groups", "training_groups": plan["refit_train_groups"],
                     "weighting": "equal total weight per outer-training batch"}
    base.write_json(directory / "normalization.json", normalization)
    base.write_json(directory / "selection_and_refit_plan.json", plan)
    device = torch.device(args.device)
    inputs = torch.as_tensor(np.clip((features[train] - mean) / std, -8, 8), device=device)
    target = torch.as_tensor(y[train], dtype=torch.long, device=device)
    weights = torch.as_tensor(base.sample_weights(groups[train]), dtype=torch.float32, device=device)
    base.seed_all(plan["fresh_seed"])
    started = time.monotonic()
    if family == "ridge":
        coefficients = fit_ridge(inputs, target, weights, plan["config"]["alpha"])
        state = {"coefficients": coefficients.detach().cpu().clone()}
        history = []
        model = None
    else:
        anchor = fit_ridge(inputs, target, weights, plan["residual_anchor_alpha"]) if family == "residual" else None
        if family == "tabular_mlp":
            model = RefitRelu(plan["config"]).to(device)
        else:
            scale = plan["config"].get("anchor_logit_scale") or 3.0
            model = residual_module.TinyTanh(108, plan["config"]["hidden"], family, anchor, anchor_scale=scale).to(device)
        history = train_fixed_epochs(model, inputs, target, weights, plan)
        state = residual_module.cpu_state(model)
    training_seconds = time.monotonic() - started
    # The outer-test features are first materialized after the fixed training run.
    test_inputs = torch.as_tensor(np.clip((features[test] - mean) / std, -8, 8), device=device)
    if family == "ridge":
        probabilities = (torch.cat([test_inputs, torch.ones((len(test_inputs), 1), device=device)], dim=1) @ coefficients).softmax(dim=1).cpu().numpy()
    else:
        probabilities = residual_module.predict(model, test_inputs)
    checkpoint = {"trained": family in ("ridge", "residual") or plan["fixed_epochs"] > 0,
                  "neural_trained": family != "ridge" and plan["fixed_epochs"] > 0,
                  "initial_anchor_retained": family == "residual" and plan["fixed_epochs"] == 0,
                  "family": family, "state_dict": state, "normalization": normalization,
                  "class_order": CLASSES, "view": args.view, "feature_dimensions": 108,
                  "config": plan["config"], "fixed_epochs": plan["fixed_epochs"], "refit_plan": plan,
                  "provenance": provenance, "outer_test_used_for_training_or_stopping": False}
    torch.save(checkpoint, directory / "checkpoint.pt")
    residual_module.parameter_npz(directory / "parameters.npz", state, mean, std)
    residual_module.save_outputs(directory / "test_outputs.npz", test, y, groups, probabilities)
    base.write_json(directory / "history.json", history)
    result = {"family": family, "fold_id": fold, "config": plan["config"], "fixed_epochs": plan["fixed_epochs"],
              "fresh_seed": plan["fresh_seed"], "test": base.metrics(y[test], probabilities, groups[test]),
              "n_training_records": len(train), "n_training_groups": 12, "n_test_records": len(test), "n_test_groups": 4,
              "original_inner_training_groups": 8, "protocol_changed_training_fraction": "50% to 75% of collection batches",
              "training_seconds": training_seconds, "parameters_file_bytes": (directory / "parameters.npz").stat().st_size,
              "neural_trained": checkpoint["neural_trained"], "initial_anchor_retained": checkpoint["initial_anchor_retained"],
              "source_checkpoint_sha256": plan["source_checkpoint_sha256"], "outer_test_used_for_training_or_stopping": False}
    base.write_json(directory / "result.json", result)
    with (directory / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_index", "record_id", "batch_index", "true_surface", "predicted_surface", *["prob_" + name for name in CLASSES]])
        for i, index in enumerate(test):
            writer.writerow([int(index), records[index]["record_id"], int(groups[index]), CLASSES[int(y[index])],
                             CLASSES[int(probabilities[i].argmax())], *probabilities[i].tolist()])
    residual_module.finalized(directory, ("checkpoint.pt", "parameters.npz", "normalization.json", "selection_and_refit_plan.json",
                                         "test_outputs.npz", "result.json", "predictions.csv", "history.json"))
    print(f"REFIT TEST fold={fold} family={family} epochs={plan['fixed_epochs']} accuracy={result['test']['pooled']['accuracy']:.6f}", flush=True)
    return result


def aggregate(args, results, count, provenance):
    families = {}
    for family in FAMILIES:
        outputs = []
        for fold in range(4):
            with np.load(args.output / f"fold_{fold}" / family / "test_outputs.npz", allow_pickle=False) as source:
                outputs.append({name: source[name].copy() for name in ("indices", "y", "groups", "probabilities")})
        combined = {name: np.concatenate([row[name] for row in outputs]) for name in outputs[0]}
        base.require(len(combined["indices"]) == count and set(combined["indices"].tolist()) == set(range(count)), "Incorrect outer-test coverage")
        base.require(len(np.unique(combined["groups"])) == 16, "Incorrect outer-test groups")
        families[family] = {"pooled_oof": base.metrics(combined["y"], combined["probabilities"], combined["groups"]),
                            "folds": [row for row in results if row["family"] == family]}
        np.savez_compressed(args.output / (family + "_oof.npz"), **combined)
    interpretation = ("The outer-test indices exactly match the earlier experiments. This protocol changes final fitting from eight to 12 "
                      "collection batches (50% to 75%): previously inner-validation batches now join training after hyperparameters and epoch "
                      "counts are fixed. Normalization and ridge anchors are refitted on all 12 non-test batches. Fresh neural initialization "
                      "uses the selected number of epochs, so optimizer-step counts also increase with the larger dataset. No outer-test-based "
                      "stopping or weighting is performed. Earlier test results motivated this exploratory follow-up; these data are already "
                      "observed rather than a new confirmatory holdout. Changes relative to earlier models include training amount and cannot "
                      "be attributed solely to neural architecture. Matching a paper's nominal training fraction does not match its dataset "
                      "or evaluation conditions. Repeated records are correlated; folds share training data.")
    summary = {"version": VERSION, "completed_at_utc": base.now(), "families": families, "n_records": count,
               "provenance": provenance, "interpretation": interpretation}
    base.write_json(args.output / "aggregate.json", summary)
    lines = ["# Refit selected models on 75% of batches", "", interpretation, "",
             "| Family | Outer held-out accuracy | Batch-balanced macro recall | Batch-balanced macro F1 |", "|---|---:|---:|---:|"]
    for family, value in families.items():
        raw, balanced = value["pooled_oof"]["pooled"], value["pooled_oof"]["batch_balanced"]
        lines.append(f"| {family} | {raw['accuracy']:.2%} | {balanced['balanced_accuracy']:.2%} | {balanced['macro_f1']:.2%} |")
    lines += ["", "| Family | Fold | Fixed epochs | Test accuracy | Bed / desk / shelf / sofa recall | Parameters KiB |", "|---|---:|---:|---:|---|---:|"]
    for result in results:
        recall = " / ".join(f"{result['test']['pooled']['class_recall'][name]:.1%}" for name in CLASSES)
        lines.append(f"| {result['family']} | {result['fold_id']} | {result['fixed_epochs']} | {result['test']['pooled']['accuracy']:.2%} | {recall} | {result['parameters_file_bytes'] / 1024:.1f} |")
    lines += ["", "Four model families were declared before this refit. Configurations and epoch counts come from their prior inner-validation selections. Selected epoch 0 retains a refitted linear anchor for residual models; its neural_trained flag remains false. Every source completion marker/checkpoint/cache hash and original outer-test identity was verified. Device latency and unknown-surface rejection are outside this evaluation.", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    residual_module.finalized(args.output, ("aggregate.json", "report.md", *[family + "_oof.npz" for family in FAMILIES]))
    for family, value in families.items():
        print(f"REFIT OOF {family}: {value['pooled_oof']['pooled']['accuracy']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "extra-features", "tabular-source", "residual-source", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--view", default="legacy_fusion")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=20261001)
    args = parser.parse_args()
    for name in ("features", "extra_features", "tabular_source", "residual_source", "output"):
        setattr(args, name, getattr(args, name).resolve())
    for source in (args.features, args.tabular_source, args.residual_source):
        base.require(args.output != source and source not in args.output.parents, "Keep refit artifacts outside source directories")
    base.require(not args.output.exists() or not any(args.output.iterdir()), "Use a new empty output directory")
    if args.device == "cuda":
        base.require(torch.cuda.is_available(), "CUDA unavailable")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    arrays, manifest, lookup, records, hashes = base.load_features(args.features)
    metadata = base.read_json(args.extra_features.with_suffix(".json"))
    base.require(metadata.get("status") == "complete", "External features incomplete")
    base.require(metadata.get("records_sha256") == hashes["records.json"] and metadata.get("manifest_sha256") == hashes["manifest.json"], "External feature source/order mismatch")
    with np.load(args.extra_features, allow_pickle=False) as source:
        features = np.array(source[args.view], dtype=np.float32, copy=True)
    y, groups = np.asarray(arrays["y"]), np.asarray(arrays["group"])
    base.require(features.shape == (len(y), 108) and np.isfinite(features).all(), "Expected finite 108-D legacy fusion features")
    extra_hash = base.sha256(args.extra_features)
    plans = selection_plan(args, y, groups, lookup, hashes, extra_hash)
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {"version": VERSION, "started_at_utc": base.now(), "feature_hashes": hashes,
                  "extra_features_sha256": extra_hash, "extra_metadata": metadata, "view": args.view, "dimensions": 108,
                  "source_hashes": {Path(module.__file__).name: base.sha256(Path(module.__file__)) for module in (base, residual_module)},
                  "refit_script_sha256": base.sha256(Path(__file__)), "seed": args.seed,
                  "tabular_source": str(args.tabular_source), "residual_source": str(args.residual_source),
                  "families_declared_in_advance": FAMILIES, "selection_plan_file": "frozen_selection_plans.json",
                  "protocol_change": "Refit all weights and normalization on 12 non-test batches after eight-train/four-val inner selection; original four outer-test batches retained",
                  "fixed_epoch_rule": "Reuse previously selected epoch counts exactly; fresh initialization, no early stopping during refit",
                  "study_status": "Exploratory follow-up after existing test inspection", "outer_test_used_for_refit_selection": False,
                  "environment": {"hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
                                  "numpy": np.__version__, "torch": str(torch.__version__), "device": args.device,
                                  "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                                  "cuda_runtime": str(torch.version.cuda), "command": sys.argv}}
    base.write_json(args.output / "frozen_selection_plans.json", plans)
    provenance["selection_plans_sha256"] = base.sha256(args.output / "frozen_selection_plans.json")
    base.write_json(args.output / "protocol.json", provenance)
    results = [run_plan(args, plan, features, y, groups, records, provenance) for plan in plans]
    aggregate(args, results, len(y), provenance)


if __name__ == "__main__":
    main()

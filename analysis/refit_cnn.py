#!/usr/bin/env python3
"""Refit frozen CNN-v2 selections on all 12 NONTEST groups in each outer fold.

The original 8-train/4-validation run supplies configuration, seed, epoch budget,
and a frozen learning-rate sequence. Fresh models and normalization use 12 groups;
the same four outer-test groups are evaluated once after that fixed training ends.
This is a separate 75%-training protocol, not a pure architecture comparison.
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

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

import train_cnn as base
from train_cnn_v2 import ShiftFeatureBank, evaluate3
from torch_model_v2 import CenteredAudio, CenteredAccel, CompactShiftCNN, VARIANTS


VERSION = "vibeplace-cnn-inner-selected-refit-v1"


def selection_plan(selected_run, variant, fold, groups, lookup, feature_hashes, current_sources):
    directory = selected_run / variant / f"fold_{fold}"
    marker = base.load_json(directory / "COMPLETED.json")
    checkpoint_path = directory / "best.pt"
    if base.sha256_file(checkpoint_path) != marker["checkpoint_sha256"]:
        raise ValueError(f"Selected checkpoint hash mismatch: {directory}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not checkpoint.get("trained") or not checkpoint.get("training_complete"):
        raise ValueError("Only a completed inner-selection run may define refit parameters")
    if checkpoint["variant"] != variant or checkpoint["fold_id"] != fold:
        raise ValueError("Selected checkpoint variant/fold mismatch")
    if checkpoint["class_order"] != base.CLASSES or checkpoint["feature_hashes"] != feature_hashes:
        raise ValueError("Selected run and current cache/class order differ")
    for name in ("torch_model_v2.py", "train_cnn_v2.py", "train_cnn.py", "torch_mobile_model.py"):
        if checkpoint["source_hashes"][name] != current_sources[name]:
            raise ValueError(f"Frozen implementation differs from selected run: {name}")
    inner_train, inner_val, test = base.split_indices(groups, lookup, fold)
    for key, expected in (("train_indices", inner_train), ("val_indices", inner_val), ("test_indices", test)):
        if not np.array_equal(np.asarray(checkpoint[key], dtype=np.int64), expected):
            raise ValueError(f"Original exact split changed: {key}")
    config = checkpoint["config"]
    expected_fixed = {"prefix_seconds": 3.0, "dropout": .30, "label_smoothing": .05,
                      "weight_decay": .001, "learning_rate": .001, "frequency_mask_max_bins": 4,
                      "time_mask_max_frames": 24, "audio_gain_db": [-6, 6]}
    for key, expected in expected_fixed.items():
        if config.get(key) != expected:
            raise ValueError(f"Selected setting {key} is incompatible with frozen v2 preprocessing/training")
    epoch_budget = int(checkpoint["selected_epoch"])
    if not 1 <= epoch_budget <= min(25, int(config["max_epochs"])):
        raise ValueError("Expected an inner-selected epoch budget in 1..25")
    history = base.load_json(directory / "history.json")
    if len(history) < epoch_budget or [row["epoch"] for row in history[:epoch_budget]] != list(range(1, epoch_budget + 1)):
        raise ValueError("Selected run has incomplete/nonsequential history")
    selected_loss = float(checkpoint["best_validation"]["batch_balanced_cross_entropy"])
    if abs(selected_loss - float(history[epoch_budget - 1]["validation"]["batch_balanced_cross_entropy"])) > 1e-7:
        raise ValueError("Selected epoch and checkpoint validation loss disagree")
    if selected_loss > min(float(row["validation"]["batch_balanced_cross_entropy"]) for row in history) + 1e-6:
        raise ValueError("Source checkpoint is not the recorded validation-loss selection")
    rates = [float(config["learning_rate"])]
    rates.extend(float(history[index - 1]["learning_rate_next"]) for index in range(1, epoch_budget))
    if any(not np.isfinite(rate) or rate <= 0 for rate in rates):
        raise ValueError("Invalid frozen learning-rate plan")
    refit_train = np.sort(np.concatenate([inner_train, inner_val]))
    if len(np.unique(refit_train)) != len(refit_train) or np.intersect1d(refit_train, test).size:
        raise ValueError("Refit/test overlap")
    if not np.array_equal(np.sort(np.concatenate([refit_train, test])), np.arange(len(groups))):
        raise ValueError("Refit split does not cover the unchanged record universe")
    if len(np.unique(groups[refit_train])) != 12 or len(np.unique(groups[test])) != 4:
        raise ValueError("Expected exactly 12 refit groups and four outer-test groups")
    plan = {"version": VERSION, "variant": variant, "fold_id": fold,
            "selection_checkpoint": str(checkpoint_path.resolve()), "selection_checkpoint_sha256": marker["checkpoint_sha256"],
            "selection_history": str((directory / "history.json").resolve()),
            "selection_history_sha256": base.sha256_file(directory / "history.json"),
            "selection_completed_marker_sha256": base.sha256_file(directory / "COMPLETED.json"),
            "selected_inner_validation_loss": selected_loss,
            "epoch_budget": epoch_budget, "seed": int(checkpoint["seed"]),
            "learning_rate_by_epoch": rates,
            "learning_rate_rule": "Replay the completed inner-validation run's schedule through its selected epoch; frozen before refit",
            "config": config, "architecture": checkpoint["architecture"],
            "inner_train_indices": inner_train.tolist(), "inner_val_indices": inner_val.tolist(),
            "refit_train_indices": refit_train.tolist(), "test_indices": test.tolist(),
            "inner_train_groups": np.unique(groups[inner_train]).tolist(),
            "inner_val_groups": np.unique(groups[inner_val]).tolist(),
            "refit_train_groups": np.unique(groups[refit_train]).tolist(),
            "test_groups": np.unique(groups[test]).tolist(), "outer_test_exactly_unchanged": True,
            "fresh_initialization": True, "refit_evaluates_validation_or_test_during_training": False}
    # The old fitted weights are deliberately discarded. Only the above selection plan is retained.
    del checkpoint
    return plan


def save_predictions(directory, variant, fold, rows, logits, records, y):
    with open(directory / "predictions.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "fold", "feature_row", "record_id", "batch_id", "true_surface", "predicted_surface", *["logit_" + label for label in base.CLASSES]])
        for position, row in enumerate(rows):
            writer.writerow([variant, fold, int(row), records[row]["record_id"], records[row]["batch_id"],
                             base.CLASSES[int(y[row])], base.CLASSES[int(logits[position].argmax())], *logits[position].tolist()])


def run_fold(args, plan, arrays, records, manifest, lookup, feature_hashes, bank, environment, source_hashes, run_signature):
    variant, fold = plan["variant"], plan["fold_id"]
    directory = args.output / variant / f"fold_{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    completed_path = directory / "COMPLETED.json"
    if completed_path.is_file():
        marker = base.load_json(completed_path)
        if marker["run_signature"] != run_signature:
            raise ValueError("Refit resume signature differs")
        for filename, expected in marker["artifacts"].items():
            if base.sha256_file(directory / filename) != expected:
                raise ValueError(f"Refit artifact changed: {filename}")
        print(f"RESUME completed refit {variant} fold {fold}", flush=True)
        return
    # Preserve incomplete prior attempts; raw data and original selection outputs are untouched.
    existing = [path for path in directory.iterdir() if path.is_file()]
    if existing:
        archive = directory / ("interrupted_" + base.now().replace(":", "").replace("+", "_"))
        archive.mkdir()
        for path in existing:
            path.rename(archive / path.name)
    base.write_json(directory / "selection_plan.json", plan)
    train = np.asarray(plan["refit_train_indices"], dtype=np.int64)
    test = np.asarray(plan["test_indices"], dtype=np.int64)
    y, groups = np.asarray(arrays["y"]), np.asarray(arrays["group"])
    base.set_seed(plan["seed"])
    rng = np.random.default_rng(plan["seed"])
    transformed = dict(arrays)
    if VARIANTS[variant]["audio_center"]:
        transformed["audio"] = CenteredAudio(arrays["audio"])
        transformed["accel"] = CenteredAccel(arrays["accel"])
    normalization = base.fit_normalization(transformed, train)
    np.savez(directory / "norm.npz", **normalization)
    norm_json = {key: value.tolist() for key, value in normalization.items()}
    norm_json.update({"fitted_on": "all_12_non_outer_test_groups", "training_groups": plan["refit_train_groups"],
                      "outer_test_groups": plan["test_groups"], "equal_batch_weight": True,
                      "audio_center_before_normalization": VARIANTS[variant]["audio_center"],
                      "accel_center_before_normalization": VARIANTS[variant]["accel_center"],
                      "level_disabled": VARIANTS[variant]["audio_center"], "prefix_seconds": 3.0})
    base.write_json(directory / "norm.json", norm_json)
    norm = {key: torch.as_tensor(value, device=bank.device) for key, value in normalization.items()}
    config = plan["config"]
    model = CompactShiftCNN(variant, dropout=float(config["dropout"])).to(bank.device)
    if model.configuration() != plan["architecture"]:
        raise ValueError("Fresh refit model architecture differs from frozen selected architecture")
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["learning_rate_by_epoch"][0],
                                 weight_decay=float(config["weight_decay"]))
    history, started = [], time.monotonic()
    print(f"REFIT START {variant} fold={fold}: {len(train)} rows /12 groups, fixed_epochs={plan['epoch_budget']}, seed={plan['seed']}", flush=True)
    try:
        for epoch, learning_rate in enumerate(plan["learning_rate_by_epoch"], start=1):
            start_epoch = time.monotonic()
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate
            model.train()
            epoch_indices, records_per_group = base.balanced_epoch_indices(train, groups, rng)
            observed, total_loss, correct = 0, 0.0, 0
            for selected in base.chunks(epoch_indices, int(config["batch_size"])):
                audio, accel, level, target = bank.batch3(selected, norm, variant, augment=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(audio, accel, level)
                loss = F.cross_entropy(logits, target, label_smoothing=float(config["label_smoothing"]))
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite refit training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                observed += len(selected)
                total_loss += float(loss.detach()) * len(selected)
                correct += int((logits.argmax(1) == target).sum())
            # Intentionally no call to evaluate3 or any validation/test access in this loop.
            row = {"epoch": epoch, "learning_rate": learning_rate, "train_smoothed_ce": total_loss / observed,
                   "train_accuracy_augmented": correct / observed, "train_records_with_balancing": observed,
                   "records_per_refit_group": records_per_group, "elapsed_epoch_seconds": time.monotonic() - start_epoch}
            history.append(row)
            base.write_json(directory / "history.json", history)
            print(f"REFIT {variant} fold={fold} epoch={epoch}/{plan['epoch_budget']} "
                  f"train_acc={correct/observed:.4f} train_ce={total_loss/observed:.5f} lr={learning_rate:.4g} "
                  f"seconds={row['elapsed_epoch_seconds']:.1f}", flush=True)
        model.eval()
        checkpoint = {"trained": True, "training_complete": True, "protocol": VERSION,
                      "variant": variant, "branch": variant, "fold_id": fold, "fusion": True,
                      "architecture": model.configuration(), "class_order": base.CLASSES,
                      "state_dict": base.cpu_state(model), "config": config, "selection_plan": plan,
                      "seed": plan["seed"], "selected_epoch": plan["epoch_budget"], "epochs_completed": len(history),
                      "checkpoint_selection": "final epoch of frozen inner-validation-selected budget; no refit validation/test selection",
                      "train_indices": train.tolist(), "val_indices": [], "test_indices": test.tolist(),
                      "inner_train_indices": plan["inner_train_indices"], "inner_val_indices": plan["inner_val_indices"],
                      "norm": norm_json, "norm_path": str((directory / "norm.npz").resolve()),
                      "feature_hashes": feature_hashes, "cache_manifest": manifest, "source_hashes": source_hashes,
                      "environment": environment, "run_signature": run_signature, "test_used_for_selection": False,
                      "compatible_with_v1_exporter": False, "training_finished_at_utc": base.now()}
        # Final weights are persisted before the unchanged outer test is evaluated.
        base.save_checkpoint(directory / "model.pt", checkpoint)
        test_result, logits = evaluate3(model, bank, test, norm, y, groups, int(config["batch_size"]))
        np.savez_compressed(directory / "test_outputs.npz", indices=test, y=y[test], groups=groups[test],
                            logits=logits[None], prefix_seconds=np.asarray([3.0]), class_order=np.asarray(base.CLASSES))
        save_predictions(directory, variant, fold, test, logits, records, y)
        held = []
        for group in np.unique(groups[test]):
            mask = groups[test] == group
            held.append({"group": int(group), "batch_id": lookup[int(group)]["batch_id"], "surface": lookup[int(group)]["surface"],
                         "n_records": int(mask.sum()), "accuracy": float(np.mean(logits[mask].argmax(1) == y[test][mask]))})
        result = {"protocol": VERSION, "variant": variant, "fold_id": fold, "prefix_seconds": 3.0,
                  "run_signature": run_signature, "epoch_budget_from_inner_validation": plan["epoch_budget"],
                  "epochs_completed": len(history), "training_groups": 12, "training_records": len(train),
                  "prior_training_groups": 8, "prior_training_records": len(plan["inner_train_indices"]),
                  "outer_test_exactly_unchanged": True, "test_by_prefix": [test_result], "held_out_batches": held,
                  "checkpoint_path": str((directory / "model.pt").resolve()), "selection_plan": plan,
                  "elapsed_refit_seconds": time.monotonic() - started, "completed_at_utc": base.now()}
        base.write_json(directory / "result.json", result)
        artifact_names = ["model.pt", "norm.npz", "norm.json", "selection_plan.json", "history.json",
                          "result.json", "test_outputs.npz", "predictions.csv"]
        base.write_json(completed_path, {"run_signature": run_signature, "variant": variant, "fold_id": fold,
                                        "artifacts": {name: base.sha256_file(directory / name) for name in artifact_names},
                                        "completed_at_utc": result["completed_at_utc"]})
        print(f"REFIT COMPLETE {variant} fold={fold}: test_BA={test_result['batch_balanced_metrics']['balanced_accuracy']:.4f}", flush=True)
    except Exception as error:
        base.write_json(directory / "failure.json", {"time_utc": base.now(), "error": str(error), "run_signature": run_signature})
        raise
    finally:
        del model, optimizer
        torch.cuda.empty_cache()


def aggregate(args, environment, run_signature):
    variants = {}
    for variant in args.variants:
        parts, results = [], []
        for fold in args.folds:
            directory = args.output / variant / f"fold_{fold}"
            if not (directory / "COMPLETED.json").is_file():
                continue
            marker = base.load_json(directory / "COMPLETED.json")
            if marker["run_signature"] != run_signature:
                raise ValueError("Aggregate run signature mismatch")
            for name in ("test_outputs.npz", "result.json"):
                if base.sha256_file(directory / name) != marker["artifacts"][name]:
                    raise ValueError("Completed refit result changed")
            with np.load(directory / "test_outputs.npz", allow_pickle=False) as source:
                parts.append({key: source[key].copy() for key in ("indices", "y", "groups", "logits")})
            results.append(base.load_json(directory / "result.json"))
        if not parts:
            continue
        indices = np.concatenate([part["indices"] for part in parts])
        if len(np.unique(indices)) != len(indices):
            raise ValueError("Duplicate outer-held-out prediction")
        y = np.concatenate([part["y"] for part in parts])
        groups = np.concatenate([part["groups"] for part in parts])
        logits = np.concatenate([part["logits"][0] for part in parts])
        prediction = logits.argmax(1)
        variants[variant] = {"completed_folds": [result["fold_id"] for result in results],
                             "complete_fourfold": {result["fold_id"] for result in results} == {0, 1, 2, 3},
                             "records": len(y), "held_out_groups": len(np.unique(groups)),
                             "pooled_metrics": base.classification_metrics(y, prediction),
                             "batch_balanced_metrics": base.classification_metrics(y, prediction, base.batch_weights(groups)),
                             "fold_results": results}
        np.savez_compressed(args.output / (variant + "_oof.npz"), indices=indices, y=y, groups=groups, logits=logits)
    result = {"protocol": VERSION, "updated_at_utc": base.now(), "run_signature": run_signature,
              "environment": environment, "variants": variants,
              "comparison": "Same outer test records; fresh models now train on 12/16 groups after inner selection instead of 8/16. Changes combine training amount, fitted normalization and optimization exposure; not pure architecture gains."}
    base.write_json(args.output / "aggregate.json", result)
    lines = ["# CNN refit after inner validation", "", result["comparison"], "",
             "For each variant/fold, a completed original 8-group training / 4-group validation run "
             "provides a frozen configuration, seed, selected epoch count, and learning-rate schedule. "
             "Source checkpoint hashes, feature-cache hashes, class order and exact original split "
             "indices are checked. The old learned weights are discarded.", "",
             "A fresh model then fits all 12 non-test groups, with freshly fitted normalization over "
             "those groups only. The learning-rate sequence from inner validation is replayed as a "
             "fixed plan. There is no validation or test evaluation inside the refit epoch loop, no "
             "refit early stopping, and no choice among refit epochs. The fixed final model is saved "
             "before the original four test groups are evaluated once.", "",
             "| Variant | Completed folds | Complete four-fold | Accuracy | Equal-batch BA | Equal-batch macro-F1 |",
             "|---|---|---|---:|---:|---:|"]
    for variant, value in variants.items():
        weighted = value["batch_balanced_metrics"]
        lines.append(f"| {variant} | {value['completed_folds']} | {value['complete_fourfold']} | "
                     f"{value['pooled_metrics']['accuracy']:.4f} | {weighted['balanced_accuracy']:.4f} | {weighted['macro_f1']:.4f} |")
    lines += ["", "| Variant | Fold | Frozen epoch budget | Refit training records | Test records | Test BA |",
              "|---|---:|---:|---:|---:|---:|"]
    for variant, value in variants.items():
        for fold in value["fold_results"]:
            metric = fold["test_by_prefix"][0]["batch_balanced_metrics"]
            lines.append(f"| {variant} | {fold['fold_id']} | {fold['epoch_budget_from_inner_validation']} | "
                         f"{fold['training_records']} | {metric['n_records']} | {metric['balanced_accuracy']:.4f} |")
    lines += ["", "These folds have already informed exploratory model development. The refit mechanism "
              "keeps each outer test out of fitting, but repeated searches on the same collection do "
              "not create new confirmatory evidence. Original within-batch repetitions are correlated. "
              "Future independent collection is needed to check generalization.", "",
              "Results are three-second classification outcomes, not adaptive-stop reliability, "
              "unknown-surface rejection or phone latency. Matching a literature percentage on a "
              "different dataset/protocol does not establish equivalence. This 75%-training protocol "
              "is kept separate from the prior 50%-training results.", "",
              "`model.pt` is the fresh final refit model. `selection_plan.json` records the original "
              "inner-selection source, exact index sets, and frozen optimization schedule. All "
              "normalization, histories, predictions and completed artifact hashes are retained."]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--selected-run", "--selection-root", dest="selected_run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", default="gn_shape_stats,gn_fixed")
    parser.add_argument("--folds", default="0,1,2,3")
    args = parser.parse_args()
    if platform.system() != "Linux" or not torch.cuda.is_available():
        parser.error("Run on the authorized laboratory Linux CUDA host")
    args.features, args.selected_run, args.output = args.features.resolve(), args.selected_run.resolve(), args.output.resolve()
    if args.output in (args.features, args.selected_run) or args.selected_run in args.output.parents:
        parser.error("Use a new output directory separate from the feature cache and original selection run")
    args.variants = args.variants.split(",")
    args.folds = [int(value) for value in args.folds.split(",")]
    if not args.variants or len(set(args.variants)) != len(args.variants) or any(variant not in VARIANTS for variant in args.variants):
        parser.error("Unknown/duplicate variant")
    if not args.folds or len(set(args.folds)) != len(args.folds) or any(fold not in range(4) for fold in args.folds):
        parser.error("Unknown/duplicate fold")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    source_dir = Path(__file__).resolve().parent
    source_hashes = {name: base.sha256_file(source_dir / name) for name in
                     ("refit_cnn.py", "train_cnn_v2.py", "torch_model_v2.py", "train_cnn.py", "torch_mobile_model.py")}
    arrays, records, manifest, lookup, feature_hashes = base.load_features(args.features)
    groups = np.asarray(arrays["group"])
    plans = [selection_plan(args.selected_run, variant, fold, groups, lookup, feature_hashes, source_hashes)
             for variant in args.variants for fold in args.folds]
    # All budgets are frozen and saved before the first refit or any outer-test evaluation.
    base.write_json(args.output / "frozen_selection_plans.json", plans)
    run_signature = base.signature({"protocol": VERSION, "feature_hashes": feature_hashes,
                                    "source_hashes": source_hashes, "plans": plans})
    environment = {"protocol": VERSION, "started_at_utc": base.now(), "hostname": socket.gethostname(),
                   "platform": platform.platform(), "python": sys.version, "numpy": np.__version__,
                   "torch": str(torch.__version__), "cuda_runtime": str(torch.version.cuda),
                   "cudnn": torch.backends.cudnn.version(), "gpu_name": torch.cuda.get_device_name(0),
                   "command": sys.argv, "source_hashes": source_hashes, "feature_hashes": feature_hashes,
                   "FP32": True, "AMP": False, "TF32": False, "deterministic_algorithms": True,
                   "LD_PRELOAD": os.environ.get("LD_PRELOAD"), "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH")}
    base.write_json(args.output / "environment.json", environment)
    bank = ShiftFeatureBank(arrays, torch.device("cuda:0"))
    for plan in plans:
        run_fold(args, plan, arrays, records, manifest, lookup, feature_hashes, bank,
                 environment, source_hashes, run_signature)
        aggregate(args, environment, run_signature)
    print(f"All requested frozen-budget refits completed: {args.output}", flush=True)


if __name__ == "__main__":
    main()

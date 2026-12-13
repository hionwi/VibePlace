#!/usr/bin/env python3
"""Three prespecified 3-second sequence-CNN ablations on unchanged whole-batch folds.

Run on the authorized Linux CUDA host. No local experiment or CPU fallback.
Uses source helpers from train_cnn.py; never edits the v1 experiment or input cache.
"""
from __future__ import annotations

import argparse
import csv
import json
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
from torch_model_v2 import CenteredAudio, CenteredAccel, CompactShiftCNN, VARIANTS


class ShiftFeatureBank(base.FeatureBank):
    def batch3(self, indices, norm, variant, augment=False):
        indices = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        audio = self.tensors["audio"][indices]
        accel = self.tensors["accel"][indices]
        level = self.tensors["level"][indices, 3:4]
        centered = VARIANTS[variant]["audio_center"]
        if centered:
            audio = audio - audio.mean(dim=(1, 2), keepdim=True)
            xyz = accel[:, :, :3] - accel[:, :, :3].mean(dim=1, keepdim=True)
            accel = torch.cat([xyz, torch.sqrt(torch.sum(xyz ** 2, dim=2, keepdim=True))], dim=2)
        elif augment:
            # Same amplitude perturbation is reflected in log power and log RMS.
            log_gain = (torch.rand((len(indices), 1), device=self.device) * 12.0 - 6.0) / 20.0
            audio = audio + 2 * log_gain[:, :, None]
            level = level + log_gain
        audio = (audio - norm["audio_mean"][None, :, None]) / norm["audio_std"][None, :, None]
        accel = (accel - norm["accel_mean"][None, None, :]) / norm["accel_std"][None, None, :]
        level = torch.zeros_like(level) if centered else (level - norm["level_mean"]) / norm["level_std"]
        if augment:
            # Small, independent masks; no frequency shifting or fabricated rotations.
            batch = len(indices)
            frequency_start = torch.randint(0, 64, (batch, 1, 1), device=self.device)
            frequency_width = torch.randint(0, 5, (batch, 1, 1), device=self.device)
            frequency = torch.arange(64, device=self.device)[None, :, None]
            time_start = torch.randint(0, 298, (batch, 1, 1), device=self.device)
            time_width = torch.randint(0, 25, (batch, 1, 1), device=self.device)
            frames = torch.arange(298, device=self.device)[None, None, :]
            keep_frequency = (frequency < frequency_start) | (frequency >= frequency_start + frequency_width)
            keep_time = (frames < time_start) | (frames >= time_start + time_width)
            audio = audio * keep_frequency * keep_time
        return audio, accel, level, self.targets[indices]


@torch.inference_mode()
def evaluate3(model, bank, indices, norm, y, groups, batch_size):
    model.eval()
    logits_all = np.empty((len(indices), 4), dtype=np.float32)
    losses = np.empty(len(indices), dtype=np.float32)
    offset = 0
    for selected in base.chunks(indices, batch_size):
        audio, accel, level, target = bank.batch3(selected, norm, model.variant)
        logits = model(audio, accel, level)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError("Nonfinite evaluation logits")
        logits_all[offset:offset + len(selected)] = logits.cpu().numpy()
        losses[offset:offset + len(selected)] = F.cross_entropy(logits, target, reduction="none").cpu().numpy()
        offset += len(selected)
    prediction = logits_all.argmax(axis=1)
    weights = base.batch_weights(groups[indices])
    return {"prefix_seconds": 3.0, "cross_entropy": float(losses.mean()),
            "batch_balanced_cross_entropy": float(np.average(losses, weights=weights)),
            "metrics": base.classification_metrics(y[indices], prediction),
            "batch_balanced_metrics": base.classification_metrics(y[indices], prediction, weights)}, logits_all


def run_fold(args, variant, fold, arrays, records, manifest, lookup, hashes, bank, environment, source_hashes, config, run_signature):
    directory = args.output / variant / f"fold_{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    marker_path = directory / "COMPLETED.json"
    if marker_path.exists():
        marker = base.load_json(marker_path)
        if marker["run_signature"] != run_signature:
            raise ValueError(f"Signature mismatch on completed fold: {directory}")
        for filename, key in (("best.pt", "checkpoint_sha256"), ("result.json", "result_sha256"), ("test_outputs.npz", "test_outputs_sha256")):
            if base.sha256_file(directory / filename) != marker[key]:
                raise ValueError(f"Completed artifact hash mismatch: {directory / filename}")
        print(f"RESUME {variant} fold {fold}", flush=True)
        return base.load_json(directory / "result.json")
    base.preserve_incomplete_attempt(directory)
    fold_seed = args.seed + 1009 * fold
    base.set_seed(fold_seed)
    rng = np.random.default_rng(fold_seed)
    y, groups = np.asarray(arrays["y"]), np.asarray(arrays["group"])
    train, validation, test = base.split_indices(groups, lookup, fold)
    split = {"fold_id": fold, "class_order": base.CLASSES, "train_indices": train.tolist(),
             "val_indices": validation.tolist(), "test_indices": test.tolist(),
             "train_groups": np.unique(groups[train]).tolist(), "val_groups": np.unique(groups[validation]).tolist(),
             "test_groups": np.unique(groups[test]).tolist(), "test_unchanged_from_v1": True}
    base.write_json(directory / "split.json", split)
    norm_inputs = dict(arrays)
    if VARIANTS[variant]["audio_center"]:
        norm_inputs["audio"] = CenteredAudio(arrays["audio"])
        norm_inputs["accel"] = CenteredAccel(arrays["accel"])
    normalization = base.fit_normalization(norm_inputs, train)
    np.savez(directory / "norm.npz", **normalization)
    norm_json = {key: value.tolist() for key, value in normalization.items()}
    norm_json.update({"fitted_on": "training_batches_only", "training_groups": split["train_groups"],
                      "equal_batch_weight": True, "audio_center_before_normalization": VARIANTS[variant]["audio_center"],
                      "accel_center_before_normalization": VARIANTS[variant]["accel_center"],
                      "level_disabled": VARIANTS[variant]["audio_center"], "prefix_seconds": 3.0})
    base.write_json(directory / "norm.json", norm_json)
    norm = {key: torch.as_tensor(value, device=bank.device) for key, value in normalization.items()}
    model = CompactShiftCNN(variant, dropout=0.30).to(bank.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)
    metadata = {"trained": True, "branch": variant, "variant": variant, "fold_id": fold, "fusion": True,
                "architecture": model.configuration(), "class_order": base.CLASSES, "config": config,
                "norm": norm_json, "norm_path": str(directory / "norm.npz"), "split": split,
                "train_indices": train.tolist(), "val_indices": validation.tolist(), "test_indices": test.tolist(),
                "feature_hashes": hashes, "cache_manifest": manifest, "source_hashes": source_hashes,
                "environment": environment, "run_signature": run_signature, "seed": fold_seed,
                "checkpoint_selection": "minimum full-validation batch-balanced cross-entropy at 3 seconds",
                "test_used_for_selection": False, "compatible_with_v1_exporter": False}
    best_loss, best_epoch, waiting = float("inf"), 0, 0
    history, started = [], time.monotonic()
    print(f"START {variant} fold={fold} train={len(train)} val={len(validation)} test={len(test)} params={model.configuration()['parameter_count']}", flush=True)
    try:
        for epoch in range(1, args.max_epochs + 1):
            start_epoch = time.monotonic()
            model.train()
            epoch_indices, per_group = base.balanced_epoch_indices(train, groups, rng)
            total, correct, observed = 0.0, 0, 0
            for selected in base.chunks(epoch_indices, args.batch_size):
                audio, accel, level, target = bank.batch3(selected, norm, variant, augment=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(audio, accel, level)
                loss = F.cross_entropy(logits, target, label_smoothing=0.05)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach()) * len(selected)
                correct += int((logits.argmax(1) == target).sum())
                observed += len(selected)
            val, _ = evaluate3(model, bank, validation, norm, y, groups, args.batch_size)
            val_loss = val["batch_balanced_cross_entropy"]
            scheduler.step(val_loss)
            improved = val_loss < best_loss - 1e-6
            if improved:
                best_loss, best_epoch, waiting = val_loss, epoch, 0
                checkpoint = dict(metadata, state_dict=base.cpu_state(model), selected_epoch=epoch,
                                  epochs_completed=epoch, training_complete=False, best_validation=val)
                base.save_checkpoint(directory / "best.pt", checkpoint)
            else:
                waiting += 1
            row = {"epoch": epoch, "train_smoothed_cross_entropy": total / observed,
                   "train_accuracy_augmented": correct / observed, "train_records": observed,
                   "records_per_group": per_group, "validation": val, "learning_rate_next": optimizer.param_groups[0]["lr"],
                   "selected_as_best": improved, "best_epoch": best_epoch, "elapsed_epoch_seconds": time.monotonic() - start_epoch}
            history.append(row)
            base.write_json(directory / "history.json", history)
            print(f"{variant} fold={fold} epoch={epoch}/{args.max_epochs} train_acc={correct/observed:.4f} "
                  f"val_ce={val_loss:.5f} val_BA={val['batch_balanced_metrics']['balanced_accuracy']:.4f} "
                  f"best={best_epoch} seconds={row['elapsed_epoch_seconds']:.1f}", flush=True)
            if waiting >= args.patience:
                break
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        test_result, logits = evaluate3(model, bank, test, norm, y, groups, args.batch_size)
        checkpoint.update(training_complete=True, epochs_completed=len(history), completed_at_utc=base.now())
        base.save_checkpoint(directory / "best.pt", checkpoint)
        np.savez_compressed(directory / "test_outputs.npz", indices=test, y=y[test], groups=groups[test],
                            logits=logits[None, :, :], prefix_seconds=np.asarray([3.0]), class_order=np.asarray(base.CLASSES))
        with open(directory / "predictions.csv", "w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["variant", "fold", "prefix_seconds", "feature_row", "record_id", "batch_id", "true_surface", "predicted_surface", *["logit_" + label for label in base.CLASSES]])
            for position, index in enumerate(test):
                writer.writerow([variant, fold, 3.0, int(index), records[index]["record_id"], records[index]["batch_id"],
                                 base.CLASSES[int(y[index])], base.CLASSES[int(logits[position].argmax())], *logits[position].tolist()])
        held_batches = []
        for group in np.unique(groups[test]):
            mask = groups[test] == group
            held_batches.append({"group": int(group), "batch_id": lookup[int(group)]["batch_id"],
                                 "surface": lookup[int(group)]["surface"], "records": int(mask.sum()),
                                 "accuracy": float(np.mean(logits[mask].argmax(1) == y[test][mask]))})
        result = {"variant": variant, "branch": variant, "fold_id": fold, "prefix_seconds": 3.0,
                  "run_signature": run_signature, "selected_epoch": best_epoch, "epochs_completed": len(history),
                  "best_validation": checkpoint["best_validation"], "test_by_prefix": [test_result],
                  "held_out_batches": held_batches, "split": split, "parameter_count": model.configuration()["parameter_count"],
                  "elapsed_fold_seconds": time.monotonic() - started, "finished_at_utc": base.now()}
        base.write_json(directory / "result.json", result)
        base.write_json(marker_path, {"variant": variant, "fold_id": fold, "run_signature": run_signature,
                                     "checkpoint_sha256": base.sha256_file(directory / "best.pt"),
                                     "result_sha256": base.sha256_file(directory / "result.json"),
                                     "test_outputs_sha256": base.sha256_file(directory / "test_outputs.npz")})
        print(f"COMPLETED {variant} fold={fold}: test_BA={test_result['batch_balanced_metrics']['balanced_accuracy']:.4f}", flush=True)
        return result
    except Exception as error:
        base.write_json(directory / "failure.json", {"error": str(error), "time_utc": base.now(), "run_signature": run_signature})
        raise
    finally:
        del model, optimizer, scheduler
        torch.cuda.empty_cache()


def aggregate(args, config, environment, run_signature):
    variants = {}
    for variant in args.variants:
        parts, folds = [], []
        for fold in args.folds:
            directory = args.output / variant / f"fold_{fold}"
            if not (directory / "COMPLETED.json").exists():
                continue
            marker = base.load_json(directory / "COMPLETED.json")
            if marker["run_signature"] != run_signature:
                raise ValueError("Mismatched completed fold in aggregation")
            if base.sha256_file(directory / "test_outputs.npz") != marker["test_outputs_sha256"]:
                raise ValueError("Test-output hash mismatch")
            with np.load(directory / "test_outputs.npz", allow_pickle=False) as source:
                parts.append({key: source[key].copy() for key in ("indices", "y", "groups", "logits")})
            folds.append(base.load_json(directory / "result.json"))
        if not parts:
            continue
        indices = np.concatenate([part["indices"] for part in parts])
        if len(np.unique(indices)) != len(indices):
            raise ValueError("Duplicate held-out records across folds")
        y = np.concatenate([part["y"] for part in parts])
        groups = np.concatenate([part["groups"] for part in parts])
        logits = np.concatenate([part["logits"][0] for part in parts])
        prediction = logits.argmax(axis=1)
        variants[variant] = {"completed_folds": [fold["fold_id"] for fold in folds],
                             "complete_fourfold": set(fold["fold_id"] for fold in folds) == {0, 1, 2, 3},
                             "records": len(y), "groups": len(np.unique(groups)),
                             "pooled_metrics": base.classification_metrics(y, prediction),
                             "batch_balanced_metrics": base.classification_metrics(y, prediction, base.batch_weights(groups)),
                             "fold_results": folds}
    result = {"config": config, "environment": environment, "run_signature": run_signature,
              "updated_at_utc": base.now(), "variants": variants,
              "interpretation": "Exploratory reuse of the original whole-batch split; test outcomes never fit a fold model or select its checkpoint. Repeated architecture exploration on these folds is development, not fresh confirmatory evidence."}
    base.write_json(args.output / "aggregate.json", result)
    lines = ["# Compact CNN batch-shift ablations", "", result["interpretation"], "",
             "All variants use only the 3 s input, original complete group splits, train-only normalization, "
             "and full validation CE checkpoint selection. BN/GN controls share dropout 0.30, label smoothing 0.05, "
             "AdamW lr .001 / weight decay .001, ±6 dB audio gain, small frequency/time masks, and equal-group sampling.", "",
             "gn_shape_stats additionally centers each observed record's audio logpower across frequency/time, "
             "omits its absolute RMS level, and pools both time mean and std while retaining frequency position. "
             "For that variant, acceleration xyz is centered over the observed prefix and dynamic magnitude "
             "is recomputed; no future-prefix mean is used. The two controls retain the original four channels. Training normalization "
             "is fitted after the fixed audio transform. No filename, gravity vector or orientation label is an input.", "",
             "| Variant | Completed folds | Complete four-fold | Accuracy | Batch-balanced BA | Macro-F1 |",
             "|---|---|---|---:|---:|---:|"]
    for variant, value in variants.items():
        weighted = value["batch_balanced_metrics"]
        lines.append(f"| {variant} | {value['completed_folds']} | {value['complete_fourfold']} | "
                     f"{value['pooled_metrics']['accuracy']:.4f} | {weighted['balanced_accuracy']:.4f} | {weighted['macro_f1']:.4f} |")
    lines += ["", "Each batch contains correlated repeats. Report fold and batch differences; no independent-record "
              "confidence intervals or significance claims. Results do not measure unseen-surface rejection, "
              "phone latency or adaptive stopping. Literature accuracy is a contextual target: its dataset "
              "and evaluation protocol differ, so matching a percentage does not establish an equivalent result.", "",
              "These models change normalization/pooling and are not compatible with the v1 Keras/TFLite exporter. "
              "Keep prior v1 artifacts separate; export and numerical validation require the matching v2 graph."]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", default="gn_fixed,gn_shape_stats,bn_fixed")
    parser.add_argument("--folds", default="0,1,2,3")
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260930)
    args = parser.parse_args()
    if platform.system() != "Linux" or not torch.cuda.is_available():
        parser.error("Run on the authorized laboratory Linux CUDA host; no local/CPU fallback")
    args.variants = args.variants.split(",")
    args.folds = [int(value) for value in args.folds.split(",")]
    if not args.variants or len(set(args.variants)) != len(args.variants) or any(value not in VARIANTS for value in args.variants):
        parser.error("Invalid or repeated variant")
    if not args.folds or len(set(args.folds)) != len(args.folds) or any(value not in range(4) for value in args.folds):
        parser.error("Invalid or repeated fold")
    if args.batch_size < 2 or min(args.max_epochs, args.patience) < 1:
        parser.error("Invalid epoch/patience/batch size")
    args.features, args.output = args.features.resolve(), args.output.resolve()
    if args.output == args.features:
        parser.error("Source feature and result directories must differ")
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
                     ("train_cnn_v2.py", "torch_model_v2.py", "train_cnn.py", "torch_mobile_model.py")}
    config = {"protocol": "vibeplace-cnn-shift-v2", "prespecified_variants": VARIANTS, "prefix_seconds": 3.0,
              "max_epochs": args.max_epochs, "patience": args.patience, "batch_size": args.batch_size,
              "seed": args.seed, "dropout": 0.30, "label_smoothing": 0.05, "weight_decay": 0.001,
              "learning_rate": 0.001, "audio_gain_db": [-6, 6], "frequency_mask_max_bins": 4,
              "time_mask_max_frames": 24, "checkpoint_selection": "minimum full-validation equal-batch CE",
              "test_split": "original four folds unchanged", "precision": "FP32; AMP and TF32 disabled"}
    environment = {"started_at_utc": base.now(), "hostname": socket.gethostname(), "platform": platform.platform(),
                   "python": sys.version, "torch": str(torch.__version__), "numpy": np.__version__,
                   "cuda_runtime": str(torch.version.cuda), "cudnn": torch.backends.cudnn.version(),
                   "gpu_name": torch.cuda.get_device_name(0), "command": sys.argv, "source_hashes": source_hashes,
                   "LD_PRELOAD": os.environ.get("LD_PRELOAD"), "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH")}
    arrays, records, manifest, lookup, hashes = base.load_features(args.features)
    run_signature = base.signature({"config": config, "source_hashes": source_hashes, "feature_hashes": hashes})
    base.write_json(args.output / "configuration.json", config)
    base.write_json(args.output / "environment.json", environment)
    base.write_json(args.output / "feature_hashes.json", hashes)
    bank = ShiftFeatureBank(arrays, torch.device("cuda:0"))
    for variant in args.variants:
        for fold in args.folds:
            run_fold(args, variant, fold, arrays, records, manifest, lookup, hashes, bank,
                     environment, source_hashes, config, run_signature)
            aggregate(args, config, environment, run_signature)
    print(f"All requested variants/folds completed: {args.output}", flush=True)


if __name__ == "__main__":
    main()

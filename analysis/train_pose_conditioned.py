#!/usr/bin/env python3
"""Measured-gravity conditioning with planar-invariant dynamics, original four folds.

Run on laboratory Linux. The only pose input is sign(pre-recording gravity z),
read from measured sensor quality data. Filename/contact-side labels are never inputs.
Shared hyperparameters and validation-only selection apply to both measured faces.
"""
from __future__ import annotations

import argparse
import copy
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
from torch import nn
from torch.nn import functional as F

import explore_tabular_models as tab
import train_cnn as base


VERSION = "vibeplace-measured-face-v1"
FAMILIES = ["plain_mlp", "sign_mlp", "heads_mlp", "plain_ridge", "gated_ridge"]
RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0]
PSD_EDGES = np.asarray([0, .5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 50, 60, 70, 80])
LAGS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]
EPS = 1e-12


def planar_features(accel):
    """Rotation-invariant within XY, while preserving the physical normal axis z."""
    xyz = np.asarray(accel[:, :, :3], dtype=np.float64)
    xyz = xyz - xyz.mean(axis=1, keepdims=True)
    xy, z = xyz[:, :, :2], xyz[:, :, 2]
    plane = np.sqrt(np.sum(xy ** 2, axis=2))
    normal = np.abs(z)
    plane_energy, normal_energy = np.mean(plane ** 2, axis=1), np.mean(z ** 2, axis=1)
    xy_cov = np.einsum("bti,btj->bij", xy, xy) / len(z[0])
    eigenvalues = np.maximum(np.linalg.eigvalsh(xy_cov), 0)
    xz_yz = np.mean(xy * z[:, :, None], axis=1)
    cross_norm = np.sqrt(np.sum(xz_yz ** 2, axis=1))
    covariance = np.column_stack([np.log10(eigenvalues + EPS),
                                  eigenvalues / (plane_energy[:, None] + EPS),
                                  np.log10(normal_energy + EPS), np.log10(plane_energy + EPS),
                                  np.log10((normal_energy + EPS) / (plane_energy + EPS)),
                                  np.log10(cross_norm + EPS),
                                  cross_norm / np.sqrt(normal_energy * plane_energy + EPS)])
    stats = []
    for value in (plane, normal):
        stats.append(np.log10(np.column_stack([value.mean(1), value.std(1),
                                               np.sqrt(np.mean(value ** 2, axis=1)),
                                               *np.quantile(value, [.1, .25, .5, .75, .9, .99], axis=1)]) + EPS))
    diff_plane = np.linalg.norm(np.diff(xy, axis=1), axis=2)
    diff_normal = np.abs(np.diff(z, axis=1))
    stats.append(np.log10(np.column_stack([diff_plane.mean(1), diff_plane.std(1),
                                           diff_normal.mean(1), diff_normal.std(1)]) + EPS))
    window = np.hanning(xyz.shape[1])
    power = np.abs(np.fft.rfft(xyz * window[None, :, None], n=1024, axis=1)) ** 2
    power /= 1024 * np.sum(window ** 2)
    power[:, 1:-1, :] *= 2
    frequency = np.fft.rfftfreq(1024, 1 / 200)
    spectra = []
    for density in (power[:, :, :2].sum(2), power[:, :, 2]):
        bands = np.stack([density[:, (frequency >= lo) & (frequency < hi)].sum(1)
                          for lo, hi in zip(PSD_EDGES[:-1], PSD_EDGES[1:])], axis=1)
        spectra.extend([np.log10(bands + EPS), np.log10((bands + EPS) / (bands.sum(1, keepdims=True) + EPS * bands.shape[1]))])
    correlation = []
    for lag in LAGS:
        correlation.append(np.mean(np.sum(xy[:, :-lag] * xy[:, lag:], axis=2), axis=1) / (plane_energy + EPS))
        correlation.append(np.mean(z[:, :-lag] * z[:, lag:], axis=1) / (normal_energy + EPS))
    segment_stats = []
    for value in (plane, normal):
        segments = value.reshape(len(value), 6, 100)
        segment_stats.extend([np.log10(segments.mean(2) + EPS), np.log10(segments.std(2) + EPS)])
    result = np.concatenate([covariance, *stats, *spectra, np.stack(correlation, axis=1), *segment_stats], axis=1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite planar dynamic features")
    return result


def extract_views(args, arrays, records, hashes):
    pieces, audio = [], []
    for start in range(0, len(records), 128):
        sl = slice(start, start + 128)
        pieces.append(planar_features(arrays["accel"][sl]))
        # Fixed per-record statistics from the pre-existing audited implementation.
        audio.append(tab.extract_chunk(np.asarray(arrays["audio"][sl]), np.asarray(arrays["accel"][sl]),
                                       np.asarray(arrays["level"][sl]))["audio_full"])
    planar, audio = np.concatenate(pieces), np.concatenate(audio)
    views = {"planar": planar, "audio_full_planar": np.concatenate([audio, planar], axis=1)}
    extra_provenance = []
    for path in args.extra_features:
        path = path.resolve()
        if path.is_dir():
            metadata = base.load_json(path / "manifest.json")
            if metadata.get("status") != "complete" or metadata.get("source_manifest_sha256") != hashes["manifest.json"]:
                raise ValueError(f"Morphology provenance mismatch: {path}")
            matrix = np.load(path / "morphology.npy", mmap_mode="r", allow_pickle=False)
            source_rows = np.load(path / "source_row.npy", allow_pickle=False)
            if len(source_rows) != len(records) or not np.array_equal(np.sort(source_rows), np.arange(len(records))):
                raise ValueError("Morphology features must cover the exact original record universe")
            columns = list(metadata["prefix_seconds"])
            if 3.0 not in columns:
                raise ValueError("Morphology cache lacks the 3-second prefix")
            other_records = base.load_json(path / "records.json")
            for row, source in enumerate(source_rows):
                if other_records[row]["record_id"] != records[int(source)]["record_id"]:
                    raise ValueError("Morphology row identity mismatch")
            restored = np.empty((len(records), matrix.shape[2]), dtype=np.float32)
            restored[source_rows] = matrix[:, columns.index(3.0), :]
            views["morphology_all_planar"] = np.concatenate([restored, planar], axis=1)
            extra_provenance.append({"path": str(path), "manifest_sha256": base.sha256_file(path / "manifest.json"),
                                     "data_sha256": base.sha256_file(path / "morphology.npy"), "view": "morphology_all_planar"})
            continue
        metadata = base.load_json(path.with_suffix(".json"))
        if metadata.get("status") != "complete" or metadata.get("records_sha256") != hashes["records.json"] or metadata.get("manifest_sha256") != hashes["manifest.json"]:
            raise ValueError(f"Extra-feature record/source provenance mismatch: {path}")
        if metadata.get("seconds", 3.0) != 3.0:
            raise ValueError("Extra features must use the three-second prefix")
        file_hash = base.sha256_file(path)
        if metadata.get("npz_sha256", file_hash) != file_hash:
            raise ValueError(f"Extra-feature archive hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as source:
            names = []
            for name in source.files:
                value = np.asarray(source[name], dtype=np.float32)
                if value.ndim != 2 or len(value) != len(records) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid extra matrix: {path}/{name}")
                view = name + "_planar"
                if view in views:
                    raise ValueError(f"Duplicate view: {view}")
                views[view] = np.concatenate([value, planar], axis=1)
                names.append(view)
        extra_provenance.append({"path": str(path), "sha256": file_hash,
                                 "metadata_sha256": base.sha256_file(path.with_suffix(".json")), "views": names})
    defaults = ["planar", "audio_full_planar", "legacy_fusion_planar", "spectral_absolute_planar", "foreground_planar", "morphology_all_planar"]
    retained = args.views.split(",") if args.views else [name for name in defaults if name in views]
    if not retained or len(set(retained)) != len(retained) or any(name not in views for name in retained):
        raise ValueError(f"Unknown/duplicate --views; available {list(views)}")
    return {name: views[name] for name in retained}, extra_provenance


def measured_gate(records, groups, lookup):
    gravity = np.asarray([row["quality"]["accelerometer"]["pre_gravity_median_xyz_m_s2"] for row in records], dtype=np.float64)
    if gravity.shape != (len(records), 3) or not np.isfinite(gravity).all():
        raise ValueError("Missing/nonfinite measured pre-gravity vectors")
    gate = (gravity[:, 2] >= 0).astype(np.int64)
    audit = {"definition": "face=1 iff measured pre_gravity_median_xyz_m_s2[2]>=0; 0 otherwise",
             "source": "records[].quality.accelerometer.pre_gravity_median_xyz_m_s2",
             "only_predictive_pose_value": "one binary measured z sign; no continuous gravity vector or filename-derived pose",
             "ambiguous_fixed_threshold_abs_z_lt_3_count": int(np.sum(np.abs(gravity[:, 2]) < 3)),
             "ambiguous_rule": "retain all records and apply the same fixed sign rule; do not change test universe",
             "groups": []}
    for group in np.unique(groups):
        mask = groups == group
        audit["groups"].append({"group": int(group), "batch_id": lookup[int(group)]["batch_id"],
                                "surface": lookup[int(group)]["surface"], "negative_z_count": int(np.sum(gate[mask] == 0)),
                                "nonnegative_z_count": int(np.sum(gate[mask] == 1)),
                                "median_measured_z": float(np.median(gravity[mask, 2]))})
    return gate, audit


def normalization_for(x, train, groups, gate, conditional):
    if not conditional:
        mean, std = tab.fit_norm(x, train, groups)
        return {"mean": np.stack([mean, mean]), "std": np.stack([std, std]), "conditional": False}
    means, stds = [], []
    for side in (0, 1):
        members = train[gate[train] == side]
        if not len(members):
            raise ValueError("Training split lacks a measured face; conditional transform is undefined")
        mean, std = tab.fit_norm(x, members, groups)
        means.append(mean)
        stds.append(std)
    return {"mean": np.stack(means), "std": np.stack(stds), "conditional": True}


def apply_norm(x, rows, norm, gate):
    return np.clip((x[rows] - norm["mean"][gate[rows]]) / norm["std"][gate[rows]], -8, 8).astype(np.float32)


class PoseMLP(nn.Module):
    def __init__(self, dimensions, kind, hidden=64):
        super().__init__()
        self.kind = kind
        self.hidden = nn.Linear(dimensions + (kind == "sign_mlp"), hidden)
        self.dropout = nn.Dropout(0.20)
        self.head = nn.Linear(hidden, 8 if kind == "heads_mlp" else 4)

    def forward(self, x, gate):
        if self.kind == "sign_mlp":
            x = torch.cat([x, (gate.float() * 2 - 1)[:, None]], dim=1)
        hidden = self.dropout(F.relu(self.hidden(x)))
        output = self.head(hidden)
        if self.kind == "heads_mlp":
            output = output.reshape(-1, 2, 4)[torch.arange(len(x), device=x.device), gate]
        return output


@torch.inference_mode()
def mlp_probabilities(model, x, gate):
    model.eval()
    return torch.cat([model(x[start:start + 2048], gate[start:start + 2048]).softmax(1)
                      for start in range(0, len(x), 2048)]).cpu().numpy()


def fit_mlp(x, target, weights, sides, val_x, val_sides, val_y, val_groups, family, args, seed):
    base.set_seed(seed)
    model = PoseMLP(x.shape[1], family, hidden=64).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.003)
    history, best_loss, best_state, best_epoch, waiting = [], float("inf"), None, 0, 0
    generator = torch.Generator(device=x.device).manual_seed(seed)
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator, device=x.device)
        train_loss = 0.0
        for positions in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            losses = F.cross_entropy(model(x[positions], sides[positions]), target[positions], reduction="none", label_smoothing=0.03)
            loss = (losses * weights[positions]).mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite MLP loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            train_loss += float(loss.detach()) * len(positions)
        validation = tab.metrics(val_y, mlp_probabilities(model, val_x, val_sides), val_groups)
        loss = validation["batch_balanced"]["cross_entropy"]
        history.append({"epoch": epoch, "train_smoothed_ce": train_loss / len(x), "validation": validation})
        if loss < best_loss - 1e-6:
            best_loss, best_epoch, waiting = loss, epoch, 0
            best_state = base.cpu_state(model)
        else:
            waiting += 1
        if waiting >= args.patience:
            break
    model.load_state_dict(best_state, strict=True)
    return model, best_epoch, history


def ridge_coefficients(x, target, groups, gate, alpha, conditional):
    coefficients = []
    for side in ((0, 1) if conditional else (None,)):
        mask = gate == side if side is not None else torch.ones(len(x), dtype=torch.bool, device=x.device)
        selected = x[mask].double()
        labels = target[mask]
        group_array = groups[mask.cpu().numpy()]
        weights = torch.as_tensor(tab.sample_weights(group_array), dtype=torch.float64, device=x.device)
        design = torch.cat([selected, torch.ones((len(selected), 1), device=x.device, dtype=torch.float64)], dim=1)
        gram = design.T @ (design * weights[:, None]) / weights.sum()
        rhs = design.T @ (F.one_hot(labels, 4).double() * weights[:, None]) / weights.sum()
        penalty = torch.eye(gram.shape[0], device=x.device, dtype=torch.float64) * alpha
        penalty[-1, -1] = 0
        coefficients.append(torch.linalg.solve(gram + penalty + torch.eye(gram.shape[0], device=x.device, dtype=torch.float64) * 1e-8, rhs).float())
    if not conditional:
        coefficients *= 2
    return torch.stack(coefficients)


@torch.inference_mode()
def ridge_probabilities(x, sides, coefficients):
    extended = torch.cat([x, torch.ones((len(x), 1), device=x.device)], dim=1)
    outputs = torch.empty((len(x), 4), device=x.device)
    for side in (0, 1):
        mask = sides == side
        outputs[mask] = extended[mask] @ coefficients[side]
    return outputs.softmax(1).cpu().numpy()


def face_coverage(rows, gate, y):
    return {str(side): {label: int(np.sum((gate[rows] == side) & (y[rows] == index)))
                        for index, label in enumerate(tab.CLASSES)} for side in (0, 1)}


def run_fold(args, fold, views, y, groups, gate, records, lookup, provenance, run_signature):
    directory = args.output / f"fold_{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "COMPLETED.json").is_file():
        marker = base.load_json(directory / "COMPLETED.json")
        if marker["run_signature"] != run_signature:
            raise ValueError("Completed fold signature differs")
        for name, expected in marker["artifacts"].items():
            if base.sha256_file(directory / name) != expected:
                raise ValueError(f"Completed artifact changed: {name}")
        print(f"RESUME fold {fold}", flush=True)
        return
    train, val, test = tab.split_indices(groups, lookup, fold)
    coverage = {"train": face_coverage(train, gate, y), "validation": face_coverage(val, gate, y), "test": face_coverage(test, gate, y)}
    for side in (0, 1):
        if set(y[train[gate[train] == side]].tolist()) != set(range(4)):
            raise ValueError("Each measured face must contain all four classes in the training fold")
    split = {"fold_id": fold, "train_indices": train.tolist(), "val_indices": val.tolist(), "test_indices": test.tolist(),
             "train_groups": np.unique(groups[train]).tolist(), "val_groups": np.unique(groups[val]).tolist(),
             "test_groups": np.unique(groups[test]).tolist(), "measured_face_coverage": coverage}
    base.write_json(directory / "split.json", split)
    device = torch.device(args.device)
    target = torch.as_tensor(y[train], device=device, dtype=torch.long)
    weights = torch.as_tensor(tab.sample_weights(groups[train]), device=device, dtype=torch.float32)
    train_gate = torch.as_tensor(gate[train], device=device, dtype=torch.long)
    val_gate = torch.as_tensor(gate[val], device=device, dtype=torch.long)
    grid, winners = [], {}

    def consider(family, view, configuration, probabilities, state, norm, **details):
        validation = tab.metrics(y[val], probabilities, groups[val])
        candidate = {"candidate_index": len(grid), "family": family, "view": view, "configuration": configuration,
                     "validation": validation, **details}
        grid.append(candidate)
        if family not in winners or tab.preference(validation) > tab.preference(winners[family]["candidate"]["validation"]):
            winners[family] = {"candidate": copy.deepcopy(candidate), "state": state, "norm": norm}

    for view, value in views.items():
        for conditional in (False, True):
            norm = normalization_for(value, train, groups, gate, conditional)
            x_train = torch.as_tensor(apply_norm(value, train, norm, gate), device=device)
            x_val = torch.as_tensor(apply_norm(value, val, norm, gate), device=device)
            ridge_family = "gated_ridge" if conditional else "plain_ridge"
            if ridge_family in args.families:
                for alpha in RIDGE_ALPHAS:
                    coefficients = ridge_coefficients(x_train, target, groups[train], train_gate, alpha, conditional)
                    consider(ridge_family, view, {"alpha_shared_across_faces": alpha, "per_face_normalization": conditional},
                             ridge_probabilities(x_val, val_gate, coefficients), {"coefficients": coefficients.cpu()}, norm)
            for family in (["heads_mlp"] if conditional else ["plain_mlp", "sign_mlp"]):
                if family not in args.families:
                    continue
                model, best_epoch, history = fit_mlp(x_train, target, weights, train_gate, x_val, val_gate,
                                                   y[val], groups[val], family, args, args.seed + fold * 1009)
                configuration = {"hidden": 64, "dropout": 0.20, "weight_decay": 0.003, "learning_rate": 0.001,
                                 "label_smoothing": 0.03, "per_face_normalization": conditional,
                                 "hyperparameters_shared_across_faces": True}
                consider(family, view, configuration, mlp_probabilities(model, x_val, val_gate),
                         {"state_dict": base.cpu_state(model)}, norm, selected_epoch=best_epoch,
                         epochs_completed=len(history), history=history)
                print(f"fold={fold} view={view} family={family} best_epoch={best_epoch} val_BA={grid[-1]['validation']['batch_balanced']['balanced_accuracy']:.4f}", flush=True)
                del model
        base.write_json(directory / "validation_grid.json", {"candidates": grid,
                        "selection": "per family: highest batch-balanced validation BA, then lower CE; MLP epoch by minimum validation CE"})
    results = []
    for family, winner in winners.items():
        candidate, state, norm = winner["candidate"], winner["state"], winner["norm"]
        model_dir = directory / family
        model_dir.mkdir(exist_ok=True)
        view = candidate["view"]
        x_test = torch.as_tensor(apply_norm(views[view], test, norm, gate), device=device)
        test_gate = torch.as_tensor(gate[test], device=device, dtype=torch.long)
        if family.endswith("ridge"):
            probability = ridge_probabilities(x_test, test_gate, state["coefficients"].to(device))
        else:
            model = PoseMLP(x_test.shape[1], family).to(device)
            model.load_state_dict(state["state_dict"], strict=True)
            probability = mlp_probabilities(model, x_test, test_gate)
        result = {"family": family, "fold_id": fold, "selected_candidate": candidate,
                  "test": tab.metrics(y[test], probability, groups[test]), "test_records": len(test),
                  "measured_face_coverage": coverage, "selected_view_dimensions": views[view].shape[1]}
        base.write_json(model_dir / "result.json", result)
        norm_json = {"mean": norm["mean"].tolist(), "std": norm["std"].tolist(), "conditional": norm["conditional"],
                     "fitted_on": "training_groups_only", "training_groups": split["train_groups"]}
        base.write_json(model_dir / "normalization.json", norm_json)
        checkpoint = {"trained": True, "family": family, "view": view, "dimensions": views[view].shape[1],
                      "class_order": tab.CLASSES, "fold_id": fold, "configuration": candidate["configuration"],
                      "norm": norm_json, "gate": provenance["measured_gate"], "split": split,
                      "run_signature": run_signature, "provenance": provenance,
                      "selected_epoch": candidate.get("selected_epoch"), "state": state,
                      "test_used_for_selection": False}
        base.save_checkpoint(model_dir / "model.pt", checkpoint)
        np.savez_compressed(model_dir / "test_outputs.npz", indices=test, y=y[test], groups=groups[test], gate=gate[test], probabilities=probability)
        with open(model_dir / "predictions.csv", "w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["feature_row", "record_id", "batch_id", "measured_face", "true_surface", "predicted_surface", *["probability_" + label for label in tab.CLASSES]])
            for i, index in enumerate(test):
                writer.writerow([int(index), records[index]["record_id"], records[index]["batch_id"], int(gate[index]),
                                 tab.CLASSES[int(y[index])], tab.CLASSES[int(probability[i].argmax())], *probability[i].tolist()])
        results.append(result)
        print(f"TEST fold={fold} {family} view={view} BA={result['test']['batch_balanced']['balanced_accuracy']:.4f}", flush=True)
    base.write_json(directory / "results.json", results)
    artifacts = ["results.json", "split.json", "validation_grid.json"]
    artifacts += [family + "/" + name for family in winners for name in ("model.pt", "result.json", "normalization.json", "test_outputs.npz", "predictions.csv")]
    base.write_json(directory / "COMPLETED.json", {"run_signature": run_signature, "fold_id": fold,
                    "artifacts": {name: base.sha256_file(directory / name) for name in artifacts}, "completed_at_utc": base.now()})


def aggregate(args, provenance, run_signature):
    summaries = {}
    for family in args.families:
        parts, results = [], []
        for fold in args.folds:
            directory = args.output / f"fold_{fold}"
            if not (directory / "COMPLETED.json").is_file():
                continue
            marker = base.load_json(directory / "COMPLETED.json")
            if marker["run_signature"] != run_signature:
                raise ValueError("Mismatched completed fold")
            path = directory / family / "test_outputs.npz"
            if base.sha256_file(path) != marker["artifacts"][family + "/test_outputs.npz"]:
                raise ValueError("Changed held-out predictions")
            with np.load(path, allow_pickle=False) as source:
                parts.append({key: source[key].copy() for key in ("indices", "y", "groups", "gate", "probabilities")})
            results.append(base.load_json(directory / family / "result.json"))
        if not parts:
            continue
        combined = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        if len(np.unique(combined["indices"])) != len(combined["indices"]):
            raise ValueError("Repeated held-out record across folds")
        value = tab.metrics(combined["y"], combined["probabilities"], combined["groups"])
        summaries[family] = {"complete_fourfold": {result["fold_id"] for result in results} == {0, 1, 2, 3},
                             "completed_folds": [result["fold_id"] for result in results], "records": len(combined["y"]),
                             "metrics": value, "fold_results": results}
        np.savez_compressed(args.output / (family + "_oof.npz"), **combined)
    result = {"version": VERSION, "updated_at_utc": base.now(), "run_signature": run_signature,
              "provenance": provenance, "families": summaries}
    base.write_json(args.output / "aggregate.json", result)
    lines = ["# Measured-gravity conditioning and planar dynamics", "",
             "This is an explicit new measured-pose ablation. The gate is the sign of the pre-vibration "
             "sensor median z acceleration. Filename pose/contact-side labels and continuous gravity "
             "values are not predictive inputs. Each surface has both measured faces in training; "
             "the script verifies class coverage for both heads.", "",
             "Original four-fold, whole-batch training/validation/test assignments are unchanged. "
             "Train-only normalization is global for plain/sign models and fitted separately per "
             "measured face for two-head/gated-ridge models. MLPs share a 64-unit hidden layer, fixed "
             "hyperparameters and a single validation-selected epoch; both heads train simultaneously. "
             "No test records fit normalization, thresholds, weights or select configurations.", "",
             "The fixed 3 s acceleration summary first subtracts the observed prefix's xyz mean. It "
             "preserves z-normal and XY-plane energy/PSD, XY covariance eigenvalues, norm of the xz/yz "
             "cross-covariance vector, and plane/normal autocorrelation and amplitude variation. These "
             "are invariant to rotations inside the phone's XY plane, while keeping the normal axis "
             "distinct. This is a physical feature constraint, not a learned filename pose label.", "",
             "Epochs are chosen by minimum validation CE; views and the shared ridge alpha are chosen "
             "by validation balanced accuracy, then CE. The validation batches mainly contain only "
             "one measured face in each fold. Their loss selects the shared model as a whole and "
             "does not independently validate or tune the other face's head. This limits confidence "
             "in nuisance-conditioned generalization; exact class/face coverage is stored per fold.", "",
             "| Family | Completed folds | Full 4 folds | Accuracy | Equal-batch BA | Equal-batch macro-F1 |",
             "|---|---|---|---:|---:|---:|"]
    for family, summary in summaries.items():
        raw, weighted = summary["metrics"]["pooled"], summary["metrics"]["batch_balanced"]
        lines.append(f"| {family} | {summary['completed_folds']} | {summary['complete_fourfold']} | {raw['accuracy']:.4f} | {weighted['balanced_accuracy']:.4f} | {weighted['macro_f1']:.4f} |")
    lines += ["", "Conditional families also change normalization, so their difference from plain MLP "
              "combines those choices. sign_mlp uses the same global normalization as plain_mlp and "
              "adds only the binary sensor gate. Per-family validation may choose different signal views; "
              "the selected view is reported with each fold.", "",
              "The same 16 groups have now informed multiple model searches. This is development "
              "performance on reused folds, not fresh confirmatory evidence. Within-batch records "
              "are correlated repeats; no record-level significance or independent-trial claims are "
              "made. A literature percentage is contextual because datasets and protocols differ. "
              "Phone latency, open-set rejection and adaptive stopping remain separate evaluations."]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-features", type=Path, action="append", default=[])
    parser.add_argument("--views", help="Comma-separated retained views; defaults to six named curated views when available")
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--folds", default="0,1,2,3")
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=202609301)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Run research only on the authorized laboratory Linux host")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested and is unavailable; no automatic fallback")
    args.folds = [int(value) for value in args.folds.split(",")]
    args.families = args.families.split(",")
    if not args.folds or len(set(args.folds)) != len(args.folds) or any(fold not in range(4) for fold in args.folds):
        parser.error("Invalid/repeated fold IDs")
    if not args.families or len(set(args.families)) != len(args.families) or any(family not in FAMILIES for family in args.families):
        parser.error("Invalid/repeated family")
    if args.max_epochs < 1 or args.patience < 1 or args.batch_size < 2:
        parser.error("Invalid epochs/patience/batch size")
    args.features, args.output = args.features.resolve(), args.output.resolve()
    if args.features == args.output:
        parser.error("Input/output directories must differ")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    arrays, manifest, lookup, records, hashes = tab.load_features(args.features)
    y, groups = np.asarray(arrays["y"]), np.asarray(arrays["group"])
    gate, audit = measured_gate(records, groups, lookup)
    base.write_json(args.output / "measured_gate_audit.json", audit)
    views, external = extract_views(args, arrays, records, hashes)
    script_dir = Path(__file__).resolve().parent
    sources = {name: base.sha256_file(script_dir / name) for name in ("train_pose_conditioned.py", "explore_tabular_models.py", "train_cnn.py", "torch_mobile_model.py")}
    provenance = {"version": VERSION, "host": socket.gethostname(), "platform": platform.platform(),
                  "started_at_utc": base.now(), "torch": str(torch.__version__), "numpy": np.__version__,
                  "device": args.device, "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                  "command": sys.argv, "source_hashes": sources, "feature_hashes": hashes,
                  "measured_gate": {key: value for key, value in audit.items() if key != "groups"},
                  "extra_features": external, "view_dimensions": {name: value.shape[1] for name, value in views.items()},
                  "planar_dsp": {"center": "per-record 3-second xyz mean", "sample_rate": 200, "fft": 1024,
                                 "window": "symmetric Hann600", "PSD_band_edges": PSD_EDGES.tolist(), "autocorrelation_lags": LAGS,
                                 "note": "xy covariance eigenvalues, plane energy/spectrum, z energy/spectrum and abs cross-covariance norm; full 3D rotation invariance is intentionally not enforced"},
                  "training": {"max_epochs": args.max_epochs, "patience": args.patience, "batch_size": args.batch_size,
                               "seed": args.seed, "MLP_hidden": 64, "dropout": .2, "weight_decay": .003,
                               "label_smoothing": .03, "ridge_shared_alphas": RIDGE_ALPHAS,
                               "families": args.families, "views": list(views), "all_folds_unchanged": True}}
    run_signature = base.signature({"source_hashes": sources, "feature_hashes": hashes,
                                    "extra_features": external, "training": provenance["training"]})
    base.write_json(args.output / "protocol.json", provenance)
    np.savez_compressed(args.output / "pose_feature_views.npz", **views, measured_face=gate)
    for fold in args.folds:
        run_fold(args, fold, views, y, groups, gate, records, lookup, provenance, run_signature)
        aggregate(args, provenance, run_signature)
    print(f"Completed {args.output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()

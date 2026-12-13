#!/usr/bin/env python3
"""Explore compact 3 s statistical models using the unchanged whole-batch folds.

Run on laboratory Linux only. Dependencies: numpy, torch. Example:
  python explore_tabular_models.py --features /path/to/features-v1 \
      --output /path/to/tabular-v1 --device cuda

Every model family selects its view/configuration on validation batches. Test
predictions are computed only after that selection. Existing tests have already
informed model exploration; these results remain exploratory.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time

if sys.platform != "linux":
    raise SystemExit("Execute research experiments on the laboratory Linux host; edit and transfer from Windows.")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


VERSION = "vibeplace-tabular-v1"
CLASSES = ["bed", "desk", "shelf", "sofa"]
VIEWS = ["audio_shape", "audio_full", "accel_invariant", "fusion"]
INPUT_FILES = ["audio.npy", "accel.npy", "level.npy", "y.npy", "group.npy", "records.json", "manifest.json"]
RIDGE_ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
KNN_K = [1, 3, 7, 15]
ACCEL_EDGES = np.asarray([0, .5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 50, 60, 70, 80, 90, 100])
LAGS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def comma_views(value):
    names = [name.strip() for name in value.split(",")]
    if not names or any(not name for name in names) or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError("Provide distinct, nonempty view names separated by commas")
    return names


def load_features(directory):
    manifest = read_json(directory / "manifest.json")
    require(manifest.get("status") == "complete", "Feature cache is incomplete")
    require(manifest.get("classes", manifest.get("class_order")) == CLASSES, "Unexpected classes")
    arrays = {name: np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
              for name in ("audio", "accel", "level", "y", "group")}
    n = len(arrays["y"])
    for name, shape in {"audio": (n, 64, 298), "accel": (n, 600, 4), "level": (n, 4), "y": (n,), "group": (n,)}.items():
        require(arrays[name].shape == shape, f"Unexpected {name} shape")
    y, groups = np.asarray(arrays["y"]), np.asarray(arrays["group"])
    require(y.dtype.kind in "iu" and groups.dtype.kind in "iu", "Labels/groups must be integer")
    require(set(np.unique(y).tolist()) == set(range(4)), "Missing/invalid labels")
    batches = manifest["batches"]
    require(len(batches) == 16, "Expected the unchanged 16 collection batches")
    lookup = {int(batch["batch_index"]): batch for batch in batches}
    require(len(lookup) == 16 and set(lookup) == set(np.unique(groups).tolist()), "Batch indices mismatch")
    for surface in CLASSES:
        selected = [batch for batch in batches if batch["surface"] == surface]
        require(sorted(int(batch["within_surface_utc_rank"]) for batch in selected) == [0, 1, 2, 3], "Invalid per-surface batch ranks")
    for group, batch in lookup.items():
        require(set(y[groups == group].tolist()) == {CLASSES.index(batch["surface"])}, "Batch label mismatch")
    records = read_json(directory / "records.json")
    require(len(records) == n and manifest["record_count"] == n, "Record count mismatch")
    ids = [record["record_id"] for record in records]
    require(len(set(ids)) == n, "Duplicate record IDs")
    for i, record in enumerate(records):
        require(record["batch_id"] == lookup[int(groups[i])]["batch_id"], "Record provenance mismatch")
    hashes = {name: sha256(directory / name) for name in INPUT_FILES}
    return arrays, manifest, lookup, records, hashes


def feature_spec():
    return {"version": VERSION, "duration_seconds": 3,
            "audio": {"source": "64x298 cached log10 band powers; no class/date/pose/provenance inputs",
                      "shape": "Subtract each frame's log10 total band power, then per-band mean/std/p10/p50/p90 over time",
                      "full": "Shape + absolute per-band mean/std + log-total-power mean/std/p10/p50/p90 + cached 3 s log10 RMS",
                      "log_floor": 1e-12, "quantile_method": "numpy linear"},
            "acceleration": {"source": "600x3 causal gravity-removed xyz at 200 Hz; subtract each record's full observed-prefix xyz mean before every feature; cached fourth channel unused",
                             "rotation_invariance": "Euclidean norm, covariance eigenvalues, summed xyz FFT power, dot-product autocorrelation",
                             "norm": "log10 mean/std/RMS/p0/p10/p25/p50/p75/p90/p100 and successive-vector-difference norm mean/std/RMS",
                             "covariance": "Population covariance of centered xyz: ascending eigenvalues, log10 and fractions of trace",
                             "spectrum": "1024-point real FFT of centered xyz or centered norm, symmetric 600-point Hann, summed xyz power; log10 bands and normalized log10 fractions",
                             "spectrum_edges_hz": ACCEL_EDGES.tolist(), "spectrum_band_rule": "left inclusive, right exclusive; final includes Nyquist",
                             "autocorrelation": "Mean lagged centered-vector dot product divided by global centered energy; same for centered norm",
                             "autocorrelation_lags_samples": LAGS,
                             "segments": "Six successive 100-sample norm segments: log10 mean/std/RMS",
                             "positive_log_floor": 1e-12},
            "normalization": "Equal total weight per training batch, feature-wise mean/std, minimum std 1e-5, clip normalized values to [-8,8]",
            "views": {"audio_shape": ["audio_shape"], "audio_full": ["audio_full"],
                      "accel_invariant": ["accel_invariant"], "fusion": ["audio_full", "accel_invariant"]}}


def spectral_bands(power):
    frequencies = np.fft.rfftfreq(1024, 1 / 200)
    result = []
    for i, (left, right) in enumerate(zip(ACCEL_EDGES[:-1], ACCEL_EDGES[1:])):
        mask = (frequencies >= left) & ((frequencies <= right) if i == len(ACCEL_EDGES) - 2 else (frequencies < right))
        result.append(power[:, mask].sum(axis=1))
    result = np.stack(result, axis=1)
    return np.concatenate([np.log10(result + 1e-12), np.log10((result + 1e-12) / (result.sum(axis=1, keepdims=True) + result.shape[1] * 1e-12))], axis=1)


def extract_chunk(audio, accel, level):
    require(np.isfinite(audio).all() and np.isfinite(accel).all() and np.isfinite(level).all(), "Nonfinite source features")
    largest = audio.max(axis=1, keepdims=True)
    total = largest + np.log10(np.power(10.0, audio - largest).sum(axis=1, keepdims=True))
    relative = audio - total
    quantiles = np.quantile(relative, [.1, .5, .9], axis=2)
    shape = np.concatenate([relative.mean(axis=2), relative.std(axis=2), *quantiles], axis=1)
    total = total[:, 0, :]
    energy_stats = np.stack([total.mean(axis=1), total.std(axis=1), *np.quantile(total, [.1, .5, .9], axis=1)], axis=1)
    full = np.concatenate([shape, audio.mean(axis=2), audio.std(axis=2), energy_stats, level[:, 3:4]], axis=1)
    xyz = accel[:, :, :3].astype(np.float64)
    xyz -= xyz.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(xyz, axis=2)
    norm_stats = np.stack([norm.mean(axis=1), norm.std(axis=1), np.sqrt(np.mean(norm ** 2, axis=1)),
                           *np.quantile(norm, [0, .1, .25, .5, .75, .9, 1], axis=1)], axis=1)
    difference = np.linalg.norm(np.diff(xyz, axis=1), axis=2)
    difference_stats = np.stack([difference.mean(axis=1), difference.std(axis=1), np.sqrt(np.mean(difference ** 2, axis=1))], axis=1)
    centered = xyz - xyz.mean(axis=1, keepdims=True)
    covariance = np.einsum("bti,btj->bij", centered, centered) / xyz.shape[1]
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0)
    eigen_fraction = eigenvalues / np.maximum(eigenvalues.sum(axis=1, keepdims=True), 1e-12)
    window = np.hanning(600)[None, :, None]
    xyz_power = np.abs(np.fft.rfft(centered * window, n=1024, axis=1)) ** 2
    norm_centered = norm - norm.mean(axis=1, keepdims=True)
    norm_power = np.abs(np.fft.rfft(norm_centered * window[:, :, 0], n=1024, axis=1)) ** 2
    energy_xyz = np.maximum(np.mean(np.sum(centered ** 2, axis=2), axis=1), 1e-12)
    energy_norm = np.maximum(np.mean(norm_centered ** 2, axis=1), 1e-12)
    correlations = []
    for lag in LAGS:
        correlations.append(np.mean(np.sum(centered[:, :-lag] * centered[:, lag:], axis=2), axis=1) / energy_xyz)
        correlations.append(np.mean(norm_centered[:, :-lag] * norm_centered[:, lag:], axis=1) / energy_norm)
    segments = norm.reshape(len(norm), 6, 100)
    segment_stats = np.stack([segments.mean(axis=2), segments.std(axis=2), np.sqrt(np.mean(segments ** 2, axis=2))], axis=2).reshape(len(norm), -1)
    invariant = np.concatenate([np.log10(norm_stats + 1e-12), np.log10(difference_stats + 1e-12),
                                np.log10(eigenvalues + 1e-12), eigen_fraction,
                                spectral_bands(xyz_power.sum(axis=2)), spectral_bands(norm_power),
                                np.stack(correlations, axis=1), np.log10(segment_stats + 1e-12)], axis=1)
    return {"audio_shape": shape.astype(np.float32), "audio_full": full.astype(np.float32),
            "accel_invariant": invariant.astype(np.float32), "fusion": np.concatenate([full, invariant], axis=1).astype(np.float32)}


def extract_features(arrays, output, hashes):
    directory = output / "engineered_features"
    directory.mkdir(exist_ok=True)
    marker_path = directory / "COMPLETED.json"
    spec = feature_spec()
    if marker_path.is_file():
        marker = read_json(marker_path)
        require(marker["input_hashes"] == hashes and marker["specification"] == spec, "Feature cache provenance mismatch; use a new output directory")
        for name, expected in marker["sha256"].items():
            require(sha256(directory / name) == expected, "Engineered feature hash mismatch")
        return {view: np.load(directory / (view + ".npy"), allow_pickle=False) for view in VIEWS}
    count = len(arrays["y"])
    pieces = {view: [] for view in VIEWS}
    for start in range(0, count, 128):
        rows = extract_chunk(np.asarray(arrays["audio"][start:start + 128]), np.asarray(arrays["accel"][start:start + 128]), np.asarray(arrays["level"][start:start + 128]))
        for view, value in rows.items():
            require(np.isfinite(value).all(), f"Nonfinite engineered {view}")
            pieces[view].append(value)
        if start % 2048 == 0:
            print(f"FEATURES {min(start + 128, count)}/{count}", flush=True)
    features = {view: np.concatenate(value, axis=0) for view, value in pieces.items()}
    for view, value in features.items():
        np.save(directory / (view + ".npy"), value, allow_pickle=False)
    write_json(marker_path, {"input_hashes": hashes, "specification": spec,
                            "sha256": {view + ".npy": sha256(directory / (view + ".npy")) for view in VIEWS},
                            "shapes": {view: list(value.shape) for view, value in features.items()}, "completed_at_utc": now()})
    return features


def load_extra_features(paths, features, hashes):
    provenance = []
    n = len(features["audio_full"])
    for path in paths:
        path = path.resolve()
        metadata = read_json(path.with_suffix(".json"))
        require(metadata.get("status") == "complete", f"Unfinished extra features: {path}")
        require(metadata.get("records_sha256") == hashes["records.json"], f"Extra feature record order mismatch: {path}")
        require(metadata.get("manifest_sha256") == hashes["manifest.json"], f"Extra feature source manifest mismatch: {path}")
        added = []
        with np.load(path, allow_pickle=False) as source:
            require(bool(source.files), f"Empty extra feature archive: {path}")
            for key in source.files:
                require(key and all(char.isascii() and (char.isalnum() or char in "_-") for char in key), f"Invalid extra view name: {key}")
                value = np.asarray(source[key], dtype=np.float32)
                require(value.ndim == 2 and value.shape[0] == n and value.shape[1] > 0 and np.isfinite(value).all(), f"Invalid extra view: {path}/{key}")
                require(key not in features and key + "_accel" not in features, f"Duplicate feature view: {key}")
                features[key] = value.copy()
                features[key + "_accel"] = np.concatenate([value, features["accel_invariant"]], axis=1)
                added.extend([key, key + "_accel"])
        provenance.append({"path": str(path), "npz_sha256": sha256(path), "metadata_sha256": sha256(path.with_suffix(".json")),
                           "metadata": metadata, "added_views": added,
                           "record_alignment": "Provider asserts exact canonical records.json row order through matching SHA256",
                           "fusion_rule": "For each external view, append the local centered rotation-invariant acceleration features as view_accel"})
    return provenance


def split_indices(groups, lookup, fold):
    ranks = np.asarray([lookup[int(group)]["within_surface_utc_rank"] for group in groups])
    test = np.flatnonzero(ranks == fold)
    val = np.flatnonzero(ranks == (fold + 1) % 4)
    train = np.flatnonzero((ranks != fold) & (ranks != (fold + 1) % 4))
    sets = [set(groups[index].tolist()) for index in (train, val, test)]
    require(tuple(map(len, sets)) == (8, 4, 4) and not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "Invalid whole-batch split")
    return train, val, test


def sample_weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return len(groups) / (len(counts) * counts[inverse])


def fit_norm(features, train, groups):
    moments = []
    for group in np.unique(groups[train]):
        value = features[train[groups[train] == group]].astype(np.float64)
        moments.append((value.mean(axis=0), (value ** 2).mean(axis=0)))
    mean = np.mean([value[0] for value in moments], axis=0)
    second = np.mean([value[1] for value in moments], axis=0)
    return mean.astype(np.float32), np.maximum(np.sqrt(np.maximum(second - mean ** 2, 0)), 1e-5).astype(np.float32)


def metrics(y, probabilities, groups):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    require(probabilities.shape == (len(y), 4) and np.isfinite(probabilities).all(), "Invalid model probabilities")
    prediction = probabilities.argmax(axis=1)
    weights = sample_weights(groups)
    results = {}
    for name, weight in (("pooled", np.ones(len(y))), ("batch_balanced", weights)):
        matrix = np.zeros((4, 4), dtype=np.float64)
        np.add.at(matrix, (y, prediction), weight)
        support = matrix.sum(axis=1)
        recall = np.divide(matrix.diagonal(), support, out=np.zeros(4), where=support > 0)
        precision = np.divide(matrix.diagonal(), matrix.sum(axis=0), out=np.zeros(4), where=matrix.sum(axis=0) > 0)
        f1 = np.divide(2 * recall * precision, recall + precision, out=np.zeros(4), where=recall + precision > 0)
        results[name] = {"accuracy": float(matrix.trace() / weight.sum()), "balanced_accuracy": float(recall.mean()),
                         "macro_f1": float(f1.mean()), "class_recall": dict(zip(CLASSES, recall.tolist())),
                         "class_f1": dict(zip(CLASSES, f1.tolist())), "confusion_matrix": matrix.tolist(),
                         "cross_entropy": float(np.average(-np.log(np.maximum(probabilities[np.arange(len(y)), y], 1e-12)), weights=weight))}
    return results


def preference(result):
    value = result["batch_balanced"]
    return value["balanced_accuracy"], -value["cross_entropy"]


class SmallMLP(nn.Module):
    def __init__(self, dimensions, hidden):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(dimensions, hidden), nn.ReLU(), nn.Dropout(.15), nn.Linear(hidden, 4))

    def forward(self, x):
        return self.network(x)


@torch.inference_mode()
def mlp_probabilities(model, x):
    model.eval()
    return torch.cat([model(chunk).softmax(dim=1) for chunk in x.split(1024)]).cpu().numpy()


def fit_mlp(x_train, y_train, train_weights, x_val, y_val, val_groups, config, args, seed):
    seed_all(seed)
    model = SmallMLP(x_train.shape[1], config["hidden"]).to(x_train.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=config["weight_decay"])
    generator = torch.Generator(device=x_train.device).manual_seed(seed)
    history = []
    best_loss, best_state, best_epoch, waiting = float("inf"), None, 0, 0
    for epoch in range(1, args.mlp_epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator, device=x_train.device)
        for positions in order.split(256):
            optimizer.zero_grad(set_to_none=True)
            losses = F.cross_entropy(model(x_train[positions]), y_train[positions], reduction="none")
            loss = (losses * train_weights[positions]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        probabilities = mlp_probabilities(model, x_val)
        value = metrics(y_val, probabilities, val_groups)
        loss = value["batch_balanced"]["cross_entropy"]
        history.append({"epoch": epoch, "validation": value})
        if loss < best_loss - 1e-6:
            best_loss, best_epoch, waiting = loss, epoch, 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        else:
            waiting += 1
        if waiting >= args.mlp_patience:
            break
    model.load_state_dict(best_state)
    return model, best_epoch, history


@torch.inference_mode()
def nearest_neighbors(x_query, templates, metric, max_k):
    if metric == "cosine":
        templates = F.normalize(templates, dim=1, eps=1e-8)
    squared_templates = (templates ** 2).sum(dim=1)[None]
    neighbors = []
    for query in x_query.split(512):
        if metric == "cosine":
            distance = 1 - F.normalize(query, dim=1, eps=1e-8) @ templates.T
        else:
            distance = (query ** 2).sum(dim=1, keepdim=True) + squared_templates - 2 * query @ templates.T
        neighbors.append(distance.topk(max_k, largest=False, sorted=True).indices)
    return torch.cat(neighbors)


def neighbor_probabilities(neighbors, labels, k):
    votes = F.one_hot(labels[neighbors[:, :k]], 4).float().sum(dim=1)
    return ((votes + .01) / (k + .04)).cpu().numpy()


def train_fold(args, fold, features, y, groups, lookup, records, provenance):
    train, val, test = split_indices(groups, lookup, fold)
    directory = args.output / f"fold_{fold}"
    directory.mkdir()
    split = {"fold_id": fold, "train_indices": train.tolist(), "val_indices": val.tolist(), "test_indices": test.tolist(),
             "train_groups": np.unique(groups[train]).tolist(), "val_groups": np.unique(groups[val]).tolist(),
             "test_groups": np.unique(groups[test]).tolist()}
    write_json(directory / "split.json", split)
    device = torch.device(args.device)
    view_data, norms = {}, {}
    for view in features:
        mean, std = fit_norm(features[view], train, groups)
        norms[view] = {"mean": mean, "std": std}
        # Test tensors are created only after family selection.
        view_data[view] = {"train": torch.as_tensor(np.clip((features[view][train] - mean) / std, -8, 8), device=device),
                           "val": torch.as_tensor(np.clip((features[view][val] - mean) / std, -8, 8), device=device)}
    target = torch.as_tensor(y[train], dtype=torch.long, device=device)
    weights = torch.as_tensor(sample_weights(groups[train]), dtype=torch.float32, device=device)
    rng = np.random.default_rng(args.seed + fold * 1009)
    template_positions = np.concatenate([rng.choice(np.flatnonzero(groups[train] == group),
                                                     min(args.templates_per_group, np.sum(groups[train] == group)), replace=False)
                                         for group in np.unique(groups[train])])
    template_positions_t = torch.as_tensor(template_positions, dtype=torch.long, device=device)
    grid, winners = [], {}

    def consider(family, config, probabilities, payload, **extras):
        validation = metrics(y[val], probabilities, groups[val])
        candidate = {"candidate_index": len(grid), "family": family, "config": config, "validation": validation, **extras}
        grid.append(candidate)
        if family not in winners or preference(validation) > preference(winners[family]["candidate"]["validation"]):
            winners[family] = {"candidate": copy.deepcopy(candidate), "payload": payload}

    for view in features:
        x_train, x_val = view_data[view]["train"], view_data[view]["val"]
        extended = torch.cat([x_train, torch.ones((len(x_train), 1), device=device)], dim=1)
        extended_val = torch.cat([x_val, torch.ones((len(x_val), 1), device=device)], dim=1)
        gram = extended.T @ (extended * weights[:, None]) / weights.sum()
        rhs = extended.T @ (F.one_hot(target, 4).float() * weights[:, None]) / weights.sum()
        identity = torch.eye(gram.shape[0], device=device)
        identity[-1, -1] = 0
        for alpha in RIDGE_ALPHAS:
            coefficients = torch.linalg.solve(gram + alpha * identity + torch.eye(gram.shape[0], device=device) * 1e-7, rhs)
            probabilities = (extended_val @ coefficients).softmax(dim=1).cpu().numpy()
            consider("ridge", {"view": view, "alpha": alpha, "objective": "mean equal-batch weighted squared one-hot error plus alpha times weight norm; unpenalized bias"},
                     probabilities, {"coefficients": coefficients.detach().cpu().clone()})
        templates = x_train[template_positions_t]
        template_labels = target[template_positions_t]
        for distance in ("euclidean", "cosine"):
            neighbors = nearest_neighbors(x_val, templates, distance, max(KNN_K))
            for k in KNN_K:
                consider("knn", {"view": view, "distance": distance, "k": k, "templates_per_group": args.templates_per_group,
                                 "vote_pseudocount": .01}, neighbor_probabilities(neighbors, template_labels, k),
                         {"templates": templates.detach().cpu().clone(), "labels": template_labels.detach().cpu().clone(),
                          "source_train_indices": train[template_positions].tolist()})
        print(f"FOLD {fold} classical view {view} complete", flush=True)
    mlp_views = args.resolved_mlp_views
    for view in mlp_views:
        for hidden, decay in ((64, .001), (128, .01)):
            config = {"view": view, "hidden": hidden, "weight_decay": decay, "dropout": .15,
                      "optimizer": "AdamW", "learning_rate": .001, "batch_size": 256,
                      "epoch_selection": "minimum batch-balanced validation cross-entropy"}
            model, best_epoch, history = fit_mlp(view_data[view]["train"], target, weights, view_data[view]["val"],
                                               y[val], groups[val], config, args, args.seed + fold * 1009 + hidden)
            payload = {"state_dict": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}}
            consider("mlp", config, mlp_probabilities(model, view_data[view]["val"]), payload,
                     selected_epoch=best_epoch, epochs_completed=len(history), history=history)
            print(f"FOLD {fold} MLP {view} h={hidden} best_epoch={best_epoch}", flush=True)
            del model
    write_json(directory / "validation_grid.json", {"candidate_count": len(grid), "selection": provenance["configuration_selection"], "candidates": grid})
    results = []
    for family, winner in winners.items():
        candidate, payload = winner["candidate"], winner["payload"]
        config = candidate["config"]
        view = config["view"]
        mean, std = norms[view]["mean"], norms[view]["std"]
        x_test = torch.as_tensor(np.clip((features[view][test] - mean) / std, -8, 8), device=device)
        model_dir = directory / family
        model_dir.mkdir()
        if family == "ridge":
            coefficients = payload["coefficients"].to(device)
            probabilities = (torch.cat([x_test, torch.ones((len(x_test), 1), device=device)], dim=1) @ coefficients).softmax(dim=1).cpu().numpy()
            np.savez(model_dir / "parameters.npz", coefficients=payload["coefficients"].numpy(), mean=mean, std=std)
            parameter_bytes = payload["coefficients"].numel() * 4 + mean.nbytes + std.nbytes
        elif family == "knn":
            templates, labels = payload["templates"].to(device), payload["labels"].to(device)
            neighbors = nearest_neighbors(x_test, templates, config["distance"], config["k"])
            probabilities = neighbor_probabilities(neighbors, labels, config["k"])
            np.savez(model_dir / "parameters.npz", templates=payload["templates"].numpy(), labels=payload["labels"].numpy(),
                     source_train_indices=payload["source_train_indices"], mean=mean, std=std)
            parameter_bytes = templates.numel() * 4 + labels.numel() * 8 + mean.nbytes + std.nbytes
        else:
            model = SmallMLP(features[view].shape[1], config["hidden"]).to(device)
            model.load_state_dict(payload["state_dict"])
            probabilities = mlp_probabilities(model, x_test)
            portable = {name: value.numpy() for name, value in payload["state_dict"].items()}
            np.savez(model_dir / "parameters.npz", **portable, mean=mean, std=std)
            parameter_bytes = sum(value.numel() * value.element_size() for value in payload["state_dict"].values()) + mean.nbytes + std.nbytes
            del model
        checkpoint = {"trained": True, "family": family, "fold_id": fold, "class_order": CLASSES,
                      "config": config, "feature_specification": provenance["feature_specification"], "normalization": {"mean": mean.tolist(), "std": std.tolist(),
                          "fitted_on": "training_batches_only", "training_groups": split["train_groups"], "clip": [-8, 8]},
                      "payload": payload, "split": split, "provenance": provenance,
                      "selected_candidate_index": candidate["candidate_index"], "test_used_for_selection": False}
        torch.save(checkpoint, model_dir / "checkpoint.pt")
        np.savez_compressed(model_dir / "test_outputs.npz", indices=test, y=y[test], groups=groups[test], probabilities=probabilities,
                            class_order=np.asarray(CLASSES), prefix_seconds=np.asarray(3.0))
        with (model_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["record_index", "record_id", "batch_index", "true_surface", "predicted_surface", *["prob_" + name for name in CLASSES]])
            for row, index in enumerate(test):
                writer.writerow([int(index), records[index]["record_id"], int(groups[index]), CLASSES[int(y[index])],
                                 CLASSES[int(probabilities[row].argmax())], *probabilities[row].tolist()])
        result = {"family": family, "fold_id": fold, "selected_config": config, "selected_candidate_index": candidate["candidate_index"],
                  "validation": candidate["validation"], "test": metrics(y[test], probabilities, groups[test]),
                  "parameter_and_normalization_bytes": parameter_bytes, "parameters_file_bytes": (model_dir / "parameters.npz").stat().st_size,
                  "n_test_records": len(test), "test_groups": split["test_groups"], "feature_dimensions": features[view].shape[1],
                  "selected_epoch": candidate.get("selected_epoch"), "test_used_for_selection": False}
        write_json(model_dir / "result.json", result)
        write_json(model_dir / "COMPLETED.json", {"finished_at_utc": now(), "family": family, "fold_id": fold,
                    "sha256": {name: sha256(model_dir / name) for name in ("checkpoint.pt", "parameters.npz", "test_outputs.npz", "predictions.csv", "result.json")}})
        results.append(result)
        print(f"TEST {family} fold {fold}: accuracy={result['test']['pooled']['accuracy']:.5f}; val-selected={config}", flush=True)
    return results


def aggregate(args, results, provenance, count):
    families = {}
    for family in ("ridge", "knn", "mlp"):
        outputs = []
        for fold in range(4):
            with np.load(args.output / f"fold_{fold}" / family / "test_outputs.npz", allow_pickle=False) as source:
                outputs.append({name: source[name].copy() for name in ("indices", "y", "groups", "probabilities")})
        combined = {name: np.concatenate([value[name] for value in outputs]) for name in outputs[0]}
        require(len(combined["indices"]) == count and len(np.unique(combined["indices"])) == count, "Invalid OOF coverage")
        require(len(np.unique(combined["groups"])) == 16, "Invalid OOF group coverage")
        value = metrics(combined["y"], combined["probabilities"], combined["groups"])
        families[family] = {"pooled_oof": value, "folds": [row for row in results if row["family"] == family]}
        np.savez_compressed(args.output / (family + "_oof.npz"), **combined)
    summary = {"version": VERSION, "completed_at_utc": now(), "provenance": provenance,
               "n_records": count, "n_groups": 16, "families": families,
               "interpretation": "Exploratory comparison using existing unchanged whole-batch folds. Configuration selection uses validation only. Four folds share training data; repeated records within batches are correlated. No independent-record confidence intervals. Paper-reported accuracies use different datasets/protocols and are context, not a matched superiority test. Device latency has not been measured."}
    write_json(args.output / "aggregate.json", summary)
    lines = ["# VibePlace 3 s statistical models", "", summary["interpretation"], "",
             f"{count:,} records, 16 batches, 4 whole-batch folds. Training host `{provenance['environment']['hostname']}`.", "",
             "Each family independently chooses a feature view and configuration by validation batch-balanced macro recall, then validation cross-entropy breaks ties. MLP epochs are selected by validation cross-entropy. Test scores are evaluated after selection.", "",
             "| Family | OOF raw accuracy | OOF batch-balanced macro recall | OOF batch-balanced macro F1 |", "|---|---:|---:|---:|"]
    for family, value in families.items():
        pooled = value["pooled_oof"]
        lines.append(f"| {family} | {pooled['pooled']['accuracy']:.2%} | {pooled['batch_balanced']['balanced_accuracy']:.2%} | {pooled['batch_balanced']['macro_f1']:.2%} |")
    lines += ["", "| Family | Fold | Validation-selected configuration | Test accuracy | Test bed / desk / shelf / sofa recall | Parameter + norm KiB |", "|---|---:|---|---:|---|---:|"]
    for result in results:
        recalls = " / ".join(f"{result['test']['pooled']['class_recall'][name]:.1%}" for name in CLASSES)
        lines.append(f"| {result['family']} | {result['fold_id']} | `{json.dumps(result['selected_config'], sort_keys=True)}` | {result['test']['pooled']['accuracy']:.2%} | {recalls} | {result['parameter_and_normalization_bytes'] / 1024:.1f} |")
    lines += ["", "Each fold's validation_grid.json records every tested configuration and MLP epoch. Per-family directories contain portable parameter arrays, a checkpoint, split/normalization provenance, test outputs, per-record CSV predictions and a hash completion marker. Features use signal values only; labels and metadata are used for split/audit/scoring. These models use the complete 3 s window; adaptive stopping and unknown-surface rejection remain separate evaluations.", ""]
    (args.output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(args.output / "COMPLETED.json", {"finished_at_utc": now(), "aggregate_sha256": sha256(args.output / "aggregate.json"),
                                               "report_sha256": sha256(args.output / "report.md")})
    print(json.dumps({family: value["pooled_oof"]["pooled"]["accuracy"] for family, value in families.items()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--mlp-epochs", type=int, default=60)
    parser.add_argument("--mlp-patience", type=int, default=10)
    parser.add_argument("--templates-per-group", type=int, default=128)
    parser.add_argument("--extra-features", type=Path, action="append", default=[], help="Repeatable NPZ of named [N,D] views with same-stem JSON source hashes")
    parser.add_argument("--views", type=comma_views, help="Comma-separated views retained after loading extra features; default: all")
    parser.add_argument("--mlp-views", type=comma_views, help="Comma-separated MLP views, all contained in --views; overrides the default audio_full/fusion/extra_accel subset")
    args = parser.parse_args()
    args.features, args.output = args.features.resolve(), args.output.resolve()
    require(args.features != args.output and args.features not in args.output.parents, "Keep outputs outside the read-only feature cache")
    require(args.mlp_epochs > 0 and args.mlp_patience > 0 and args.templates_per_group >= max(KNN_K), "Invalid training/search bounds")
    require(not args.output.exists() or not any(args.output.glob("fold_*")), "Output already contains folds; use a new experiment directory")
    if args.device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable; choose --device cpu explicitly on Linux if required")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    seed_all(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    arrays, manifest, lookup, records, hashes = load_features(args.features)
    environment = {"hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
                   "numpy": np.__version__, "torch": str(torch.__version__), "device": args.device,
                   "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
                   "cuda_runtime": str(torch.version.cuda), "command": sys.argv,
                   "runtime_scope": "Laboratory experiment; no phone latency claim"}
    started = time.monotonic()
    features = extract_features(arrays, args.output, hashes)
    external = load_extra_features(args.extra_features, features, hashes)
    available_views = list(features)
    if args.views is not None:
        require(set(args.views).issubset(features), f"Unknown --views entries; available: {available_views}")
        features = {view: features[view] for view in args.views}
    all_views = list(features)
    if args.mlp_views is None:
        default_mlp_views = ["audio_full", "fusion"] + [view for view in all_views if view not in VIEWS and view.endswith("_accel")]
        mlp_views = [view for view in default_mlp_views if view in features]
    else:
        require(set(args.mlp_views).issubset(features), f"--mlp-views must be contained in the retained views: {all_views}")
        mlp_views = list(args.mlp_views)
    require(bool(mlp_views), "No default MLP view survives filtering; explicitly set --mlp-views to a retained view")
    args.resolved_mlp_views = mlp_views
    specification = feature_spec()
    specification["external_features"] = external
    provenance = {"version": VERSION, "started_at_utc": now(), "feature_directory": str(args.features), "feature_hashes": hashes,
                  "source_sha256": sha256(Path(__file__)), "environment": environment, "seed": args.seed,
                  "prefix_seconds": 3.0, "feature_specification": specification,
                  "available_views_before_filter": available_views,
                  "view_filter": args.views, "mlp_view_override": args.mlp_views,
                  "split_rule": "Whole batches: fold i test rank i, validation rank (i+1)%4, train remaining two ranks per surface",
                  "configuration_selection": "Maximum validation equal-batch macro recall, then minimum validation equal-batch cross-entropy; first enumerated exact tie wins",
                  "search_grid": {"ridge": {"views": all_views, "alphas": RIDGE_ALPHAS},
                                  "knn": {"views": all_views, "k": KNN_K, "distance": ["euclidean", "cosine"], "templates_per_training_group": args.templates_per_group},
                                  "mlp": {"views": mlp_views, "hidden_and_weight_decay": [[64, .001], [128, .01]],
                                          "max_epochs": args.mlp_epochs, "patience": args.mlp_patience}},
                  "candidates_per_fold": len(all_views) * (len(RIDGE_ALPHAS) + 2 * len(KNN_K)) + len(mlp_views) * 2,
                  "test_used_for_config_selection": False,
                  "study_status": "Further exploratory model search after existing test inspection; no untouched confirmatory claim"}
    write_json(args.output / "protocol.json", provenance)
    write_json(args.output / "feature_dimensions.json", {view: value.shape[1] for view, value in features.items()})
    y, groups = np.asarray(arrays["y"]), np.asarray(arrays["group"])
    results = []
    for fold in range(4):
        results.extend(train_fold(args, fold, features, y, groups, lookup, records, provenance))
    aggregate(args, results, provenance, len(y))
    print(f"Complete in {time.monotonic() - started:.1f} laboratory seconds: {args.output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()

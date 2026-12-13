#!/usr/bin/env python3
"""Exploratory, batch-held-out VibePlace baselines. Run on the research Linux host.

Only reads source ZIPs. Requirements: Python >=3.9, numpy; matplotlib is optional.
Example: python3 probe_baselines.py --data-root /path/to/zips --output /path/to/results
"""

import argparse
import collections
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import sys
import time
import wave
import zipfile

import numpy as np


LABELS = ("bed", "desk", "shelf", "sofa")
DURATIONS = (0.5, 1.0, 2.0, 3.0)
ALPHAS = (0.1, 1.0, 10.0)
AUDIO_EDGES = np.geomspace(20.0, 20000.0, 33)
ACCEL_EDGES = np.linspace(0.0, 40.0, 21)
PRE_SECONDS = 0.20
PRE_GUARD_SECONDS = 0.020
NFFT_AUDIO = 2048
HOP_AUDIO = 1024
ACCEL_HZ = 200
EPS = 1e-12
MAX_MEMBER_BYTES = 20 * 1024 * 1024
FEATURE_VERSION = "vibeplace-batch-prefix-probe-v1"


class Excluded(Exception):
    """A documented data-quality exclusion, not an implementation failure."""

    def __init__(self, reason, detail=""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def member_bytes(archive, name):
    try:
        info = archive.getinfo(name)
    except KeyError as error:
        raise Excluded("missing_zip_member", name) from error
    if info.file_size > MAX_MEMBER_BYTES:
        raise Excluded("oversize_zip_member", name)
    return archive.read(info)


def member_json(archive, name):
    try:
        return json.loads(member_bytes(archive, name).decode("utf-8-sig"))
    except (ValueError, UnicodeError) as error:
        raise Excluded("invalid_json", name) from error


def context_value(metadata, key, default=None):
    context = metadata.get("context") or {}
    return context.get(key, metadata.get(key, default))


def timestamp_key(batch, filename):
    for key in ("created_at_utc", "created_at"):
        value = batch.get(key)
        if isinstance(value, str):
            try:
                parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    continue
                return parsed.astimezone(dt.timezone.utc).isoformat(), key
            except ValueError:
                pass
    for value in (str(batch.get("batch_id", "")), filename):
        match = re.search(r"(20\d{6}T\d{6})(\d{0,6})Z", value)
        if match:
            parsed = dt.datetime.strptime(match[1], "%Y%m%dT%H%M%S")
            parsed = parsed.replace(microsecond=int(match[2].ljust(6, "0") or "0"),
                                    tzinfo=dt.timezone.utc)
            return parsed.isoformat(), "UTC timestamp in batch_id/ZIP name"
    raise ValueError(f"Cannot determine a UTC batch timestamp: {filename}")


def inventory(data_root):
    batches, ignored = [], []
    for path in sorted(data_root.rglob("*.zip")):
        match = re.match(r"^(bed|desk|shelf|sofa)(?=[^a-z]|$)", path.name, re.I)
        if not match:
            ignored.append(str(path))
            continue
        with zipfile.ZipFile(path, "r") as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError(f"ZIP contains duplicate member names: {path}")
            batch = member_json(archive, "batch.json")
            manifest = member_json(archive, "dataset_manifest.json")
            utc, utc_source = timestamp_key(batch, path.name)
            batch_id = batch.get("batch_id") or manifest.get("batch_id")
            if not batch_id:
                raise ValueError(f"Missing batch_id: {path}")
            if manifest.get("batch_id") not in (None, batch_id):
                raise ValueError(f"Batch/manifest batch_id mismatch: {path}")
            context = batch.get("context") or {}
        batches.append({
            "path": str(path.resolve()), "zip_name": path.name, "surface": match[1].lower(),
            "batch_id": batch_id, "utc": utc, "utc_source": utc_source,
            "bytes": path.stat().st_size, "sha256": sha256_file(path),
            "manifest_record_count": manifest.get("record_count"),
            "metadata_surface_name": context.get("surface_name"),
            "metadata_surface_id": context.get("surface_id"),
            "metadata_orientation_degrees": context.get("orientation_degrees"),
            "label_source": "ZIP filename prefix ONLY; metadata surface labels are not used",
            "orientation_note": "Orientation is not a model feature. Apply user-confirmed filename corrections only in the separate dataset inventory.",
        })
    for surface in LABELS:
        members = sorted((batch for batch in batches if batch["surface"] == surface),
                         key=lambda batch: (batch["utc"], batch["batch_id"]))
        if len(members) != 4:
            raise ValueError(f"Need exactly four ZIP batches for {surface}; found {len(members)}")
        for rank, batch in enumerate(members):
            batch["within_surface_utc_rank"] = rank
    if len({batch["batch_id"] for batch in batches}) != len(batches):
        raise ValueError("Repeated batch_id across ZIPs; duplicated data cannot form separate folds")
    if len({batch["sha256"] for batch in batches}) != len(batches):
        raise ValueError("Byte-identical ZIPs detected; duplicated data cannot form separate folds")
    batches.sort(key=lambda batch: (LABELS.index(batch["surface"]), batch["within_surface_utc_rank"]))
    for index, batch in enumerate(batches):
        batch["batch_index"] = index
    return batches, ignored


def indexed_records(archive, batch_id):
    manifest = member_json(archive, "dataset_manifest.json")
    entries = manifest.get("records", [])
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"No manifest records for {batch_id}")
    by_id = {}
    for entry in entries:
        record_id = entry.get("record_id")
        if not isinstance(record_id, str) or record_id in by_id:
            raise ValueError(f"Missing/duplicated record ID in batch {batch_id}")
        by_id[record_id] = entry
    index_rows = {}
    if "index.csv" in archive.namelist():
        text = member_bytes(archive, "index.csv").decode("utf-8-sig")
        for row in csv.DictReader(io.StringIO(text)):
            record_id = row.get("record_id")
            if record_id in index_rows:
                raise ValueError(f"Duplicate index.csv record ID in {batch_id}")
            index_rows[record_id] = row
    records = []
    for record_id, entry in by_id.items():
        row = index_rows.get(record_id, {})
        try:
            sample_index = int(row.get("sample_index", ""))
        except (ValueError, TypeError):
            metadata = member_json(archive, entry.get("metadata", record_id + "/metadata.json"))
            try:
                sample_index = int(context_value(metadata, "sample_index"))
            except (ValueError, TypeError) as error:
                raise ValueError(f"Missing valid sample_index in {batch_id}/{record_id}") from error
        if sample_index < 1:
            raise ValueError(f"Nonpositive sample_index in {batch_id}/{record_id}")
        records.append((sample_index, record_id, entry))
    records.sort(key=lambda record: record[0])
    if len({record[0] for record in records}) != len(records):
        raise ValueError(f"Repeated sample_index in batch {batch_id}")
    return records


_BAND_CACHE = {}


def band_weights(rate, nfft, edges):
    key = (float(rate), int(nfft), tuple(edges))
    if key not in _BAND_CACHE:
        freq = np.fft.rfftfreq(nfft, 1.0 / rate)
        width = rate / nfft
        low = np.maximum(0.0, freq - width / 2.0)
        high = np.minimum(rate / 2.0, freq + width / 2.0)
        overlap = np.maximum(0.0, np.minimum(edges[1:, None], high[None, :])
                             - np.maximum(edges[:-1, None], low[None, :]))
        _BAND_CACHE[key] = overlap / np.maximum(high - low, EPS)[None, :]
    return _BAND_CACHE[key]


def audio_feature_names():
    names = []
    for stat in ("mean", "std"):
        names.extend(f"audio_log10_band_energy_{stat}_{left:.3f}_{right:.3f}Hz"
                     for left, right in zip(AUDIO_EDGES[:-1], AUDIO_EDGES[1:]))
    names.extend(["audio_log10_rms", "audio_log10_abs_peak", "envelope_log10_mean_rms",
                  "envelope_log10_std_rms", "envelope_cv", "envelope_log10_p10_rms",
                  "envelope_log10_p50_rms", "envelope_log10_p90_rms"])
    return names


def audio_features(signal, rate):
    if len(signal) < NFFT_AUDIO:
        raise Excluded("audio_window_too_short")
    if rate / 2.0 < AUDIO_EDGES[-1]:
        raise Excluded("audio_nyquist_below_20kHz", str(rate))
    frames = np.lib.stride_tricks.sliding_window_view(signal, NFFT_AUDIO)[::HOP_AUDIO]
    window = np.hanning(NFFT_AUDIO)
    power = np.abs(np.fft.rfft(frames * window[None, :], axis=1)) ** 2
    power /= NFFT_AUDIO * np.sum(window ** 2)
    power[:, 1:-1] *= 2.0
    energies = power @ band_weights(rate, NFFT_AUDIO, AUDIO_EDGES).T
    log_energies = np.log10(energies + EPS)
    envelope_size = max(1, int(round(0.02 * rate)))
    envelope_blocks = signal[:len(signal) // envelope_size * envelope_size].reshape(-1, envelope_size)
    envelope = np.sqrt(np.mean(envelope_blocks ** 2, axis=1))
    stats = [np.log10(np.sqrt(np.mean(signal ** 2)) + EPS),
             np.log10(np.max(np.abs(signal)) + EPS),
             np.log10(np.mean(envelope) + EPS), np.log10(np.std(envelope) + EPS),
             np.std(envelope) / (np.mean(envelope) + EPS)]
    stats.extend(np.log10(np.quantile(envelope, [0.1, 0.5, 0.9]) + EPS))
    return np.concatenate([log_energies.mean(axis=0), log_energies.std(axis=0), stats])


def read_audio(archive, name):
    try:
        with wave.open(io.BytesIO(member_bytes(archive, name)), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise Excluded("unsupported_wav_format")
            rate, frames = wav.getframerate(), wav.getnframes()
            raw = wav.readframes(frames)
    except (wave.Error, EOFError) as error:
        raise Excluded("invalid_wav", str(error)) from error
    if len(raw) != frames * 2:
        raise Excluded("truncated_wav")
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0, rate


def read_accelerometer(archive, name, onset_ns):
    try:
        text = member_bytes(archive, name).decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(text)))
        timestamps = np.asarray([int(row["event_boottime_ns"]) for row in rows], dtype=np.int64)
        xyz = np.asarray([[float(row[key]) for key in ("x_m_s2", "y_m_s2", "z_m_s2")]
                          for row in rows], dtype=np.float64)
    except (KeyError, ValueError, UnicodeError, OverflowError) as error:
        raise Excluded("invalid_accelerometer_csv", str(error)) from error
    if len(timestamps) < 4 or xyz.shape != (len(timestamps), 3):
        raise Excluded("insufficient_accelerometer_events")
    if np.any(np.diff(timestamps) <= 0):
        raise Excluded("nonmonotonic_accelerometer_timestamps")
    if not np.isfinite(xyz).all():
        raise Excluded("nonfinite_accelerometer")
    return (timestamps - int(onset_ns)).astype(np.float64) / 1e9, xyz


def accel_feature_names():
    names = [f"dynamic_log10_rms_{axis}" for axis in "xyz"]
    names += [f"dynamic_log10_abs_peak_{axis}" for axis in "xyz"]
    names += [f"dynamic_cov_{left}{right}" for left, right in ("xx", "xy", "xz", "yy", "yz", "zz")]
    names += ["dynamic_magnitude_log10_mean", "dynamic_magnitude_log10_std",
              "dynamic_magnitude_log10_p50", "dynamic_magnitude_log10_p90"]
    names += [f"dynamic_log10_summed_xyz_band_energy_{left:.1f}_{right:.1f}Hz"
              for left, right in zip(ACCEL_EDGES[:-1], ACCEL_EDGES[1:])]
    return names


def accel_features(timestamps, xyz, duration):
    # Every feature uses only samples available inside the current prefix.
    visible = (timestamps >= 0.0) & (timestamps < duration)
    t, values = timestamps[visible], xyz[visible]
    if len(t) < max(8, int(duration * 90)):
        raise Excluded("accelerometer_prefix_too_few_events", str(duration))
    if t[0] > 0.03 or duration - t[-1] > 0.03 or np.max(np.diff(t)) > 0.05:
        raise Excluded("accelerometer_prefix_coverage_or_gap", str(duration))
    observed_hz = (len(t) - 1) / (t[-1] - t[0])
    if observed_hz < 100.0:
        raise Excluded("accelerometer_rate_below_100Hz", str(observed_hz))
    # Subtract the prefix's own DC/gravity; never use a full-record mean or gravity as an input.
    dynamic = values - values.mean(axis=0, keepdims=True)
    grid = np.arange(math.ceil(t[0] * ACCEL_HZ), math.floor(t[-1] * ACCEL_HZ) + 1) / ACCEL_HZ
    if len(grid) < max(8, int(duration * 150)):
        raise Excluded("accelerometer_resampling_coverage", str(duration))
    interpolated = np.column_stack([np.interp(grid, t, dynamic[:, axis]) for axis in range(3)])
    interpolated -= interpolated.mean(axis=0, keepdims=True)
    rms = np.sqrt(np.mean(interpolated ** 2, axis=0))
    peaks = np.max(np.abs(interpolated), axis=0)
    covariance = interpolated.T @ interpolated / len(interpolated)
    cov = covariance[np.triu_indices(3)]
    magnitude = np.sqrt(np.sum(interpolated ** 2, axis=1))
    mag_stats = [magnitude.mean(), magnitude.std(), *np.quantile(magnitude, [0.5, 0.9])]
    nfft = max(512, 1 << (len(interpolated) - 1).bit_length())
    window = np.hanning(len(interpolated))
    power = np.abs(np.fft.rfft(interpolated * window[:, None], n=nfft, axis=0)) ** 2
    power /= nfft * np.sum(window ** 2)
    power[1:-1] *= 2.0
    energies = band_weights(ACCEL_HZ, nfft, ACCEL_EDGES) @ power.sum(axis=1)
    features = np.concatenate([np.log10(rms + EPS), np.log10(peaks + EPS), cov,
                               np.log10(np.asarray(mag_stats) + EPS), np.log10(energies + EPS)])
    return features, {"visible_events": len(t), "observed_hz": float(observed_hz),
                      "resampled_events": len(grid), "first_event_seconds": float(t[0]),
                      "last_event_seconds": float(t[-1])}


def extract_record(archive, record, expected_batch):
    sample_index, record_id, entry = record
    metadata = member_json(archive, entry.get("metadata", record_id + "/metadata.json"))
    if metadata.get("status") != "complete":
        raise Excluded("record_not_complete")
    if metadata.get("record_id") != record_id:
        raise Excluded("record_id_mismatch")
    if context_value(metadata, "batch_id") != expected_batch:
        raise Excluded("record_batch_id_mismatch")
    if context_value(metadata, "sample_index") != sample_index:
        raise Excluded("record_sample_index_mismatch")
    if context_value(metadata, "is_test", False) is not False:
        raise Excluded("record_marked_test")
    vibration = metadata.get("vibration") or {}
    if vibration.get("requested") is not True or vibration.get("requested_duration_ms", 0) < 3000:
        raise Excluded("not_active_3s_capture")
    timing = metadata.get("timing") or {}
    anchor = timing.get("excitation_request_frame_estimate")
    onset_ns = timing.get("excitation_request_boottime_ns")
    if not isinstance(anchor, (int, float)) or not math.isfinite(anchor) or anchor < 0:
        raise Excluded("missing_or_invalid_audio_frame_estimate")
    if not isinstance(onset_ns, int) or onset_ns <= 0:
        raise Excluded("missing_or_invalid_excitation_timestamp")
    signal, rate = read_audio(archive, entry.get("audio", record_id + "/audio.wav"))
    if metadata.get("audio", {}).get("sample_rate_hz") != rate:
        raise Excluded("wav_metadata_rate_mismatch")
    if metadata.get("audio", {}).get("frames") not in (None, len(signal)):
        raise Excluded("wav_metadata_frames_mismatch")
    start = int(math.ceil(anchor))
    if math.floor(anchor + max(DURATIONS) * rate) > len(signal):
        raise Excluded("insufficient_audio_for_3s_prefix")
    pre_end = int(math.floor(anchor - PRE_GUARD_SECONDS * rate))
    pre_start = pre_end - int(round(PRE_SECONDS * rate))
    if pre_start < 0:
        raise Excluded("insufficient_pure_pre_audio_200ms_plus_20ms_guard")
    pre_features = audio_features(signal[pre_start:pre_end], rate)
    timestamps, xyz = read_accelerometer(
        archive, entry.get("accelerometer", record_id + "/accelerometer.csv"), onset_ns)
    audio, acceleration, diagnostics = [], [], []
    for duration in DURATIONS:
        # Ceil(start) and floor(end) exclude frames beyond this timestamp checkpoint.
        end = int(math.floor(anchor + duration * rate))
        if end <= start or end > len(signal):
            raise Excluded("insufficient_audio_prefix", str(duration))
        audio.append(audio_features(signal[start:end], rate))
        acc, diagnostic = accel_features(timestamps, xyz, duration)
        acceleration.append(acc)
        diagnostics.append(diagnostic)
    audio, acceleration = np.asarray(audio), np.asarray(acceleration)
    if not all(np.isfinite(array).all() for array in (audio, acceleration, pre_features)):
        raise Excluded("nonfinite_features")
    return audio, acceleration, pre_features, {
        "sample_rate_hz": rate, "anchor_frame_estimate": float(anchor),
        "pre_audio_start_frame": pre_start, "pre_audio_end_frame_exclusive": pre_end,
        "accelerometer_prefix_diagnostics": diagnostics,
        "metadata_surface_name": context_value(metadata, "surface_name"),
    }


def collect_features(batches, samples_per_batch, output):
    audio, acceleration, pre, records, exclusions = [], [], [], [], []
    record_ids = set()
    for batch in batches:
        print(f"Extracting {batch['zip_name']}", flush=True)
        with zipfile.ZipFile(batch["path"], "r") as archive:
            indexed = indexed_records(archive, batch["batch_id"])
            if batch["manifest_record_count"] not in (None, len(indexed)):
                raise ValueError(f"Manifest count mismatch in {batch['zip_name']}")
            positions = np.rint(np.linspace(0, len(indexed) - 1,
                                           min(samples_per_batch, len(indexed)))).astype(int)
            selected = [indexed[position] for position in np.unique(positions)]
            batch["available_indexed_records"] = len(indexed)
            batch["selected_sample_indices"] = [record[0] for record in selected]
            batch["selected_count"] = len(selected)
            batch["included_count"] = 0
            reasons = collections.Counter()
            for record in selected:
                sample_index, record_id, _ = record
                provenance = {"batch_index": batch["batch_index"], "batch_id": batch["batch_id"],
                              "zip_name": batch["zip_name"], "surface": batch["surface"],
                              "record_id": record_id, "sample_index": sample_index}
                if record_id in record_ids:
                    raise ValueError(f"Selected record_id shared across ZIPs: {record_id}")
                record_ids.add(record_id)
                try:
                    a, acc, background, diagnostic = extract_record(archive, record, batch["batch_id"])
                    audio.append(a)
                    acceleration.append(acc)
                    pre.append(background)
                    records.append(dict(provenance, **diagnostic))
                    batch["included_count"] += 1
                except Excluded as excluded:
                    exclusions.append(dict(provenance, reason=excluded.reason, detail=excluded.detail))
                    reasons[excluded.reason] += 1
                except (zipfile.BadZipFile, OSError) as error:
                    exclusions.append(dict(provenance, reason="zip_read_error", detail=str(error)))
                    reasons["zip_read_error"] += 1
            batch["excluded_count"] = sum(reasons.values())
            batch["exclusion_reasons"] = dict(reasons)
        write_json(output / "dataset_inventory.json", batches)
        write_json(output / "exclusions.json", exclusions)
        print(f"  retained {batch['included_count']}/{batch['selected_count']}; exclusions {dict(reasons)}", flush=True)
    if any(batch["included_count"] < 2 for batch in batches):
        raise ValueError("Every batch needs >=2 complete multimodal records; see exclusions.json")
    return np.asarray(audio), np.asarray(acceleration), np.asarray(pre), records, exclusions


def batch_weights(batch_ids):
    unique, counts = np.unique(batch_ids, return_counts=True)
    sizes = dict(zip(unique.tolist(), counts.tolist()))
    # Every batch has equal total weight; each class has the same number of training batches.
    return np.asarray([len(batch_ids) / (len(unique) * sizes[index]) for index in batch_ids])


def fit_ridge(x, y, groups, alpha):
    weights = batch_weights(groups)
    mean = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights))
    scale[scale < 1e-10] = 1.0
    standardized = (x - mean) / scale
    target = np.eye(len(LABELS))[y]
    intercept = np.average(target, axis=0, weights=weights)
    root_weights = np.sqrt(weights)[:, None]
    design = standardized * root_weights
    rhs = (target - intercept) * root_weights
    coefficients = np.linalg.solve(design.T @ design + alpha * np.eye(x.shape[1]), design.T @ rhs)
    return mean, scale, coefficients, intercept


def predict_ridge(model, x):
    mean, scale, coefficients, intercept = model
    scores = ((x - mean) / scale) @ coefficients + intercept
    return np.argmax(scores, axis=1), scores


def metrics(y, prediction, weights=None):
    if weights is None:
        weights = np.ones(len(y))
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.float64)
    np.add.at(confusion, (y, prediction), weights)
    support = confusion.sum(axis=1)
    true_positive = np.diag(confusion)
    recall = np.divide(true_positive, support, out=np.zeros_like(support), where=support > 0)
    precision = np.divide(true_positive, confusion.sum(axis=0), out=np.zeros_like(support),
                          where=confusion.sum(axis=0) > 0)
    f1 = np.divide(2 * recall * precision, recall + precision, out=np.zeros_like(recall),
                   where=recall + precision > 0)
    observed = support > 0
    return {"accuracy": float(true_positive.sum() / max(confusion.sum(), EPS)),
            "balanced_accuracy": float(recall[observed].mean()),
            "macro_f1": float(f1[observed].mean()), "class_order": list(LABELS),
            "confusion_matrix": confusion.tolist(), "class_recall": recall.tolist(),
            "class_f1": f1.tolist(), "support": support.tolist(), "n_records": int(len(y))}


def grouped_baselines(audio, acceleration, pre, records, batches, output):
    y = np.asarray([LABELS.index(record["surface"]) for record in records], dtype=np.int64)
    groups = np.asarray([record["batch_index"] for record in records], dtype=np.int64)
    rank_lookup = np.asarray([batch["within_surface_utc_rank"] for batch in batches])
    ranks = rank_lookup[groups]
    branches = {"audio_only": audio, "accel_only": acceleration,
                "fused": np.concatenate([audio, acceleration], axis=2),
                "pre_audio": np.repeat(pre[:, None, :], len(DURATIONS), axis=1)}
    fold_plan = []
    for fold in range(4):
        fold_plan.append({"fold": fold, "test_rank": fold, "validation_rank": (fold + 1) % 4,
                          "train_batches": [b["batch_id"] for b in batches if b["within_surface_utc_rank"] not in (fold, (fold + 1) % 4)],
                          "validation_batches": [b["batch_id"] for b in batches if b["within_surface_utc_rank"] == (fold + 1) % 4],
                          "test_batches": [b["batch_id"] for b in batches if b["within_surface_utc_rank"] == fold]})
    results, batch_results = [], []
    prediction_fields = ["branch", "prefix_duration_s", "input_duration_s", "fold", "batch_id",
                         "zip_name", "record_id", "sample_index", "true_surface", "predicted_surface",
                         "alpha", *["ridge_score_" + label for label in LABELS]]
    with open(output / "predictions.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=prediction_fields)
        writer.writeheader()
        for branch, data in branches.items():
            for prefix_index, duration in enumerate(DURATIONS):
                x = data[:, prefix_index, :]
                pooled_prediction = np.full(len(y), -1, dtype=np.int64)
                folds = []
                for fold in range(4):
                    test = ranks == fold
                    validation = ranks == (fold + 1) % 4
                    training = ~(test | validation)
                    candidates = []
                    models = {}
                    for alpha in ALPHAS:
                        model = fit_ridge(x[training], y[training], groups[training], alpha)
                        val_prediction, _ = predict_ridge(model, x[validation])
                        validation_metrics = metrics(y[validation], val_prediction, batch_weights(groups[validation]))
                        candidates.append({"alpha": alpha, "validation_batch_balanced_metrics": validation_metrics})
                        models[alpha] = model
                    best = max(candidates, key=lambda item: (item["validation_batch_balanced_metrics"]["balanced_accuracy"],
                                                             item["validation_batch_balanced_metrics"]["macro_f1"], item["alpha"]))
                    alpha = best["alpha"]
                    prediction, scores = predict_ridge(models[alpha], x[test])
                    pooled_prediction[test] = prediction
                    folds.append({"fold": fold, "selected_alpha": alpha, "validation_candidates": candidates,
                                  "train_records": int(training.sum()), "validation_records": int(validation.sum()),
                                  "test_metrics": metrics(y[test], prediction),
                                  "test_batch_balanced_metrics": metrics(y[test], prediction, batch_weights(groups[test]))})
                    for position, global_index in enumerate(np.flatnonzero(test)):
                        record = records[global_index]
                        row = {"branch": branch, "prefix_duration_s": duration,
                               "input_duration_s": PRE_SECONDS if branch == "pre_audio" else duration,
                               "fold": fold, "batch_id": record["batch_id"], "zip_name": record["zip_name"],
                               "record_id": record["record_id"], "sample_index": record["sample_index"],
                               "true_surface": LABELS[y[global_index]], "predicted_surface": LABELS[prediction[position]],
                               "alpha": alpha}
                        row.update({"ridge_score_" + label: float(scores[position, column])
                                    for column, label in enumerate(LABELS)})
                        writer.writerow(row)
                    for batch_index in np.unique(groups[test]):
                        positions = groups[test] == batch_index
                        batch = batches[int(batch_index)]
                        batch_results.append({"branch": branch, "prefix_duration_s": duration, "fold": fold,
                                              "batch_id": batch["batch_id"], "zip_name": batch["zip_name"],
                                              "surface": batch["surface"], "n_records": int(positions.sum()),
                                              "accuracy": float(np.mean(prediction[positions] == y[test][positions])),
                                              "predicted_counts": {label: int(np.sum(prediction[positions] == label_index))
                                                                   for label_index, label in enumerate(LABELS)}})
                if np.any(pooled_prediction < 0):
                    raise RuntimeError("Some records did not receive exactly one held-out prediction")
                results.append({"branch": branch, "prefix_duration_s": duration,
                                "input_duration_s": PRE_SECONDS if branch == "pre_audio" else duration,
                                "feature_dimensions": x.shape[1], "folds": folds,
                                "pooled_out_of_fold": metrics(y, pooled_prediction),
                                "pooled_batch_balanced_out_of_fold": metrics(y, pooled_prediction, batch_weights(groups))})
                print(f"{branch:12s} {duration:g}s: batch-balanced accuracy "
                      f"{results[-1]['pooled_batch_balanced_out_of_fold']['balanced_accuracy']:.4f}", flush=True)
    return results, fold_plan, batch_results, y, groups


def make_plots(results, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {"status": "skipped", "reason": "matplotlib is not installed"}
    fig, axis = plt.subplots(figsize=(7.2, 4.5))
    for branch in ("audio_only", "accel_only", "fused", "pre_audio"):
        rows = [row for row in results if row["branch"] == branch]
        name = "pre_audio (fixed 0.20 s, pre-request)" if branch == "pre_audio" else branch
        axis.plot([row["prefix_duration_s"] for row in rows],
                  [row["pooled_batch_balanced_out_of_fold"]["balanced_accuracy"] for row in rows],
                  "o--" if branch == "pre_audio" else "o-", label=name)
    axis.axhline(0.25, color="gray", linestyle=":", label="4-class chance reference")
    axis.set(xlabel="Excitation prefix / checkpoint (s)", ylabel="Batch-balanced held-out balanced accuracy",
             ylim=(0, 1.03), xticks=DURATIONS, title="Exploratory batch holdout: four surfaces, 16 batches")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "duration_vs_balanced_accuracy.png", dpi=180)
    fig.savefig(output / "duration_vs_balanced_accuracy.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.7))
    for axis, branch in zip(axes, ("audio_only", "accel_only", "fused", "pre_audio")):
        row = next(row for row in results if row["branch"] == branch and row["prefix_duration_s"] == 3.0)
        confusion = np.asarray(row["pooled_batch_balanced_out_of_fold"]["confusion_matrix"])
        proportions = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), EPS)
        axis.imshow(proportions, vmin=0, vmax=1, cmap="Blues")
        for i in range(4):
            for j in range(4):
                axis.text(j, i, f"{proportions[i,j]:.2f}", ha="center", va="center",
                          color="white" if proportions[i, j] > 0.5 else "black", fontsize=8)
        axis.set(xticks=range(4), yticks=range(4), xticklabels=LABELS, yticklabels=LABELS,
                 xlabel="Predicted", ylabel="True", title=branch + (" (0.20s pre)" if branch == "pre_audio" else " (3s)"))
        axis.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output / "confusion_at_3s.png", dpi=180)
    plt.close(fig)
    return {"status": "created", "matplotlib_version": matplotlib.__version__,
            "files": ["duration_vs_balanced_accuracy.png", "duration_vs_balanced_accuracy.pdf", "confusion_at_3s.png"]}


def report(result, output):
    lines = ["# VibePlace exploratory grouped baselines", "",
             f"Run: {result['environment']['started_at_utc']} on `{result['environment']['hostname']}`.", "",
             "Four surfaces × four batches. Labels come only from the ZIP filename prefix. "
             "The metadata surface label is known to be unreliable (recorded as a). Orientation tokens "
             "and the user-confirmed sofa filename correction are handled in the separate data inventory; "
             "neither orientation nor those filename tokens are model inputs.", "",
             "Each batch is one continuous collection under shared contact conditions. Its records are "
             "correlated repeats. This analysis assesses these held-out batches, with no claim of "
             "independent re-placement, cross-phone, cross-day or open-set performance.", "",
             "## Protocol", "",
             "For each surface, order its four batches by recorded UTC. Fold i tests rank i, validates "
             "rank (i+1) mod 4, and trains on the other two. All prefixes and all records of a batch stay "
             "together. There is no record-level random split. Different surfaces' rank-i batches need "
             "not represent the same calendar day or orientation.", "",
             "Fit weighted mean/standard deviation on training batches only. Fit a ridge classifier "
             "with equal total weight per training batch. Choose alpha from 0.1, 1, 10 by validation "
             "batch-balanced balanced accuracy, then macro-F1, then larger alpha. The selected model "
             "remains trained on the two training batches; validation records are not refitted. "
             "Ridge scores are uncalibrated decision scores, not confidence probabilities.", "",
             "Read-only deterministic subsampling is uniform over sample_index-sorted records, including "
             "the first and last. A record must support all four audio/accelerometer prefixes and the "
             "pre-audio window, so all branches compare the same complete cases. Exclusions are not replaced. "
             "This common-case restriction and any uneven exclusions can affect representativeness.", "",
             "Audio uses the valid excitation_request_frame_estimate; there is no fallback to buffer "
             "read counts. Prefixes contain only frames from ceil(anchor) through floor(anchor+T×rate), "
             "exclusive of the latter. The software request is an estimated alignment, not a measured "
             "physical vibration onset. Timing gaps and unsupported/short records are excluded.", "",
             "Audio features: Hann 2048 FFT / 1024 hop; 32 logarithmic bands over 20–20,000 Hz; "
             "mean and standard deviation of log10 band energy; RMS, peak and 20 ms envelope statistics. "
             "Fractional-bin weighting prevents empty low-frequency bands; it adds no spectral resolution. "
             "At 44.1 kHz, the FFT bin spacing is about 21.5 Hz.", "",
             "Acceleration uses only timestamped events inside each prefix. Subtract that prefix's mean "
             "on each axis, interpolate inside the observed event interval at 200 Hz, and extract dynamic "
             "axis RMS/peaks/covariance, dynamic magnitude statistics and 20 summed-axis energy bands "
             "from 0–40 Hz. No raw mean gravity, pose, filenames, dates or other metadata enter the model. "
             "The requested/resampled 200 Hz does not establish effective sensor bandwidth; interpolating "
             "or zero-padding adds no information. A >=100 Hz observed rate and bounded gaps are required.", "",
             "The pre_audio diagnostic uses a fixed 0.20 s immediately before a 20 ms pre-request guard. "
             "It is a short pre-vibration segment from the same recording, not a separately collected "
             "passive control. It can reflect room, placement, preceding-trial vibration or capture startup. "
             "Its identical feature input is repeated at all four checkpoint labels for comparison.", "",
             "## Data inventory", "",
             "| ZIP / ground-truth label | UTC rank | Indexed | Selected | Included | Excluded |",
             "|---|---:|---:|---:|---:|---:|"]
    for batch in result["batches"]:
        lines.append(f"| {batch['zip_name']} → {batch['surface']} | {batch['within_surface_utc_rank']} | "
                     f"{batch['available_indexed_records']} | {batch['selected_count']} | {batch['included_count']} | {batch['excluded_count']} |")
    lines.extend(["", f"Total included: **{result['included_records']}**. Total selected exclusions: "
                  f"**{result['excluded_records']}**. Source SHA256 hashes and exact sample indices are in "
                  "`dataset_inventory.json`; individual reasons are in `exclusions.json`.", "",
                  "## Out-of-fold results", "",
                  "BA = mean recall across the four surfaces. Primary BA gives every batch equal "
                  "weight, so exclusions do not grant a larger batch more influence. Raw pooled "
                  "record accuracy/F1 are descriptive and do not treat records as independent replicates.", "",
                  "| Branch | Checkpoint (s) | Batch-balanced BA | Raw pooled accuracy | Raw pooled macro-F1 |",
                  "|---|---:|---:|---:|---:|"])
    for row in result["baselines"]:
        balanced = row["pooled_batch_balanced_out_of_fold"]["balanced_accuracy"]
        raw = row["pooled_out_of_fold"]
        lines.append(f"| {row['branch']} | {row['prefix_duration_s']:g} | {balanced:.4f} | {raw['accuracy']:.4f} | {raw['macro_f1']:.4f} |")
    lines.extend(["", "Per-fold alpha choices, accuracies, macro-F1 and confusion matrices, plus every "
                  "held-out batch's result, are in `results.json`. `predictions.csv` contains auditable "
                  "record-level predictions and uncalibrated scores. `feature_cache.npz` contains numeric "
                  "features plus separate provenance arrays; metadata/provenance arrays were not model inputs.", ""])
    if result["plots"]["status"] == "created":
        lines.extend(["![Prefix effect](duration_vs_balanced_accuracy.png)", "",
                      "![Confusions at 3 s / fixed pre-audio](confusion_at_3s.png)", ""])
    lines.extend(["## Interpretation limits", "",
                  "These 16 held-out batch units support an exploratory check, with overlapping training "
                  "sets across folds. No p-values, independent-sample confidence intervals or claims of "
                  "statistical superiority are made. Review per-batch results and the short pre-audio "
                  "diagnostic for environmental or capture confounding. A high closed-set score cannot "
                  "establish rejection reliability for unseen surfaces.", "",
                  "The prefix curve can motivate further adaptive-stopping work; it does not itself "
                  "evaluate an adaptive stop policy, rejection thresholds, phone runtime latency, "
                  "energy use or real actuation stopping. This script trains a simple baseline, not a "
                  "deep-learning model. Keep later confirmatory data separate from this exploratory choice "
                  "of features, hyperparameters and duration.", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples-per-batch", type=int, default=100)
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Research probes must run on the authorized laboratory Linux host; Windows execution is disabled.")
    if args.samples_per_batch < 2:
        parser.error("--samples-per-batch must be >=2")
    if not args.data_root.is_dir():
        parser.error("--data-root must be a directory containing the source ZIPs")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    script = Path(__file__).resolve()
    environment = {"started_at_utc": utc_now(), "hostname": socket.gethostname(),
                   "platform": platform.platform(), "machine": platform.machine(),
                   "processor": platform.processor(), "python": sys.version, "numpy": np.__version__,
                   "script_path": str(script), "script_sha256": sha256_file(script),
                   "command": sys.argv, "working_directory": os.getcwd(),
                   "thread_environment": {key: os.environ.get(key) for key in
                                          ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                   "execution_note": "Host-specific analysis runtime only; not smartphone latency or a cross-host benchmark"}
    config = {"feature_version": FEATURE_VERSION, "samples_per_batch": args.samples_per_batch,
              "durations_seconds": DURATIONS, "ridge_alpha_grid": ALPHAS,
              "audio_band_edges_hz": AUDIO_EDGES.tolist(), "audio_nfft": NFFT_AUDIO,
              "audio_hop": HOP_AUDIO, "accel_band_edges_hz": ACCEL_EDGES.tolist(),
              "accel_resample_hz": ACCEL_HZ, "pre_audio_seconds": PRE_SECONDS,
              "pre_audio_guard_seconds": PRE_GUARD_SECONDS,
              "audio_feature_names": audio_feature_names(), "accel_feature_names": accel_feature_names(),
              "label_source": "ZIP filename prefix", "unit_of_holdout": "entire batch",
              "random_seed": None, "selection": "deterministic uniform sample_index-sorted positions, endpoints included",
              "complete_case_rule": "all prefixes plus both modalities plus short pre-audio must be valid"}
    write_json(output / "environment.json", environment)
    write_json(output / "configuration.json", config)
    try:
        batches, ignored = inventory(args.data_root.resolve())
        write_json(output / "dataset_inventory.json", batches)
        audio, acceleration, pre, records, exclusions = collect_features(batches, args.samples_per_batch, output)
        y = np.asarray([LABELS.index(record["surface"]) for record in records], dtype=np.int64)
        groups = np.asarray([record["batch_index"] for record in records], dtype=np.int64)
        np.savez_compressed(output / "feature_cache.npz", audio=audio, accel=acceleration, pre_audio=pre,
                            y=y, batch_index=groups, durations_seconds=np.asarray(DURATIONS),
                            sample_index=np.asarray([record["sample_index"] for record in records]),
                            record_id=np.asarray([record["record_id"] for record in records], dtype=str),
                            batch_id=np.asarray([record["batch_id"] for record in records], dtype=str),
                            labels=np.asarray(LABELS), audio_feature_names=np.asarray(audio_feature_names()),
                            accel_feature_names=np.asarray(accel_feature_names()),
                            source_zip_sha256=np.asarray([batch["sha256"] for batch in batches]),
                            feature_version=np.asarray(FEATURE_VERSION), script_sha256=np.asarray(environment["script_sha256"]))
        write_json(output / "included_records.json", records)
        baselines, folds, batch_results, _, _ = grouped_baselines(audio, acceleration, pre, records, batches, output)
        plots = make_plots(baselines, output)
        environment["finished_at_utc"] = utc_now()
        environment["elapsed_analysis_seconds"] = time.monotonic() - started
        result = {"environment": environment, "configuration": config, "batches": batches,
                  "ignored_nonmatching_zip_files": ignored, "included_records": len(records),
                  "excluded_records": len(exclusions), "exclusion_counts": dict(collections.Counter(item["reason"] for item in exclusions)),
                  "fold_plan": folds, "baselines": baselines, "held_out_batch_results": batch_results, "plots": plots}
        write_json(output / "environment.json", environment)
        write_json(output / "results.json", result)
        report(result, output)
        print(f"Finished: {output / 'report.md'}", flush=True)
    except Exception as error:
        write_json(output / "failure.json", {"time_utc": utc_now(), "error_type": type(error).__name__,
                                            "message": str(error), "environment": environment})
        raise


if __name__ == "__main__":
    main()

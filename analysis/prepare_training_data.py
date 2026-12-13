#!/usr/bin/env python3
"""Prepare every VibePlace record for batch-held-out CNN training on Linux.

Only source ZIPs and the user-confirmed label mapping are read. No extraction,
normalization fitted to data, model training, or record-level splitting occurs.
An atomic manifest.json with status=complete is the cache completion marker.
Requirements: Python >=3.9, numpy (no scipy).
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
from pathlib import Path, PurePosixPath
import platform
import re
import socket
import stat
import sys
import time
import wave
import zipfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
np = None
CLASSES = ("bed", "desk", "shelf", "sofa")
DURATIONS = (0.5, 1.0, 2.0, 3.0)
PREFIX_FRAMES = (48, 98, 198, 298)
RATE = 44100
WINDOW = 1024
NFFT = 2048
HOP = 441
MAX_MEMBER_BYTES = 32 * 1024 * 1024
VERSION = "vibeplace-training-cache-v1"


class Excluded(Exception):
    def __init__(self, reason, detail=""):
        super().__init__(detail or reason)
        self.reason, self.detail = reason, detail


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def progress(message):
    print(f"[{now()}] {message}", flush=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".pending")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def value(metadata, key, default=None):
    context = metadata.get("context")
    return context.get(key, metadata.get(key, default)) if isinstance(context, dict) else metadata.get(key, default)


def finite(value, reason):
    if isinstance(value, bool):
        raise Excluded(reason)
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise Excluded(reason) from error
    if not math.isfinite(result):
        raise Excluded(reason)
    return result


def member(archive, name):
    try:
        info = archive.getinfo(name)
    except KeyError as error:
        raise Excluded("missing_zip_member", name) from error
    parts = PurePosixPath(name)
    if parts.is_absolute() or ".." in parts.parts or "\\" in name or stat.S_ISLNK(info.external_attr >> 16):
        raise Excluded("unsafe_zip_member", name)
    if info.file_size > MAX_MEMBER_BYTES:
        raise Excluded("oversized_zip_member", name)
    try:
        return archive.read(info)  # Full read checks ZIP CRC.
    except (OSError, zipfile.BadZipFile, RuntimeError, EOFError) as error:
        raise Excluded("zip_member_integrity_error", name + ": " + str(error)) from error


def member_json(archive, name):
    try:
        result = json.loads(member(archive, name).decode("utf-8-sig"))
    except (ValueError, UnicodeError) as error:
        raise Excluded("invalid_json", name) from error
    if not isinstance(result, dict):
        raise Excluded("invalid_json_object", name)
    return result


def timestamp_key(batch, filename):
    # Same ordering rule as probe_baselines.py.
    for key in ("created_at_utc", "created_at"):
        stamp = batch.get(key)
        if isinstance(stamp, str):
            try:
                parsed = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                if parsed.tzinfo is not None:
                    return parsed.astimezone(dt.timezone.utc).isoformat()
            except ValueError:
                pass
    for stamp in (str(batch.get("batch_id", "")), filename):
        match = re.search(r"(20\d{6}T\d{6})(\d{0,6})Z", stamp)
        if match:
            parsed = dt.datetime.strptime(match[1], "%Y%m%dT%H%M%S")
            return parsed.replace(microsecond=int(match[2].ljust(6, "0") or "0"), tzinfo=dt.timezone.utc).isoformat()
    raise ValueError("Cannot establish UTC batch order: " + filename)


def inventory(root, labels):
    if tuple(labels.get("model_classes", [])) != CLASSES:
        raise ValueError("Label mapping model_classes must be bed, desk, shelf, sofa in that order")
    aliases = labels.get("filename_aliases", {})
    batches, ignored, seen_records = [], [], set()
    for path in sorted(root.rglob("*.zip")):
        if path.is_symlink():
            raise ValueError("Symbolic-link ZIP is not accepted: " + str(path))
        corrected = aliases.get(path.name, path.name)
        match = re.fullmatch(r"(bed|desk|shelf|sofa)_(front|back)_(horizontally|vertically)\.zip", corrected)
        if not match:
            ignored.append(str(path))
            continue
        surface, side, orientation = match.groups()
        progress("Inventory and SHA-256: " + path.name)
        with zipfile.ZipFile(path, "r") as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate ZIP member names: " + path.name)
            batch = member_json(archive, "batch.json")
            manifest = member_json(archive, "dataset_manifest.json")
        batch_id = batch.get("batch_id")
        if not batch_id or manifest.get("batch_id") != batch_id:
            raise ValueError("Batch identity mismatch: " + path.name)
        correction = labels.get("correction_evidence", {}).get(path.name, {})
        if correction.get("batch_id") and correction["batch_id"] != batch_id:
            raise ValueError("User label correction belongs to another batch: " + path.name)
        entries = manifest.get("records")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Missing record manifest: " + path.name)
        if manifest.get("record_count") != len(entries) or batch.get("completed_count") != len(entries):
            raise ValueError("Manifest or batch count mismatch: " + path.name)
        ids = [entry.get("record_id") for entry in entries]
        if any(not isinstance(record_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", record_id) for record_id in ids):
            raise ValueError("Invalid record ID: " + path.name)
        if len(set(ids)) != len(ids) or seen_records.intersection(ids):
            raise ValueError("Repeated record ID within/across ZIPs; resolve before creating training groups")
        seen_records.update(ids)
        if set(batch.get("record_ids", [])) != set(ids):
            raise ValueError("Batch record list differs from manifest: " + path.name)
        semantics = labels.get("contact_semantics", {}).get(side)
        if not isinstance(semantics, dict) or not semantics.get("contact_side") or not semantics.get("screen_face"):
            raise ValueError("Contact semantics missing for " + side)
        batches.append({"path": str(path.resolve()), "raw_archive_name": path.name,
                        "canonical_archive_name": corrected, "surface": surface,
                        "class_index": CLASSES.index(surface), "batch_id": batch_id,
                        "utc": timestamp_key(batch, path.name), "sha256": sha256_file(path),
                        "bytes": path.stat().st_size, "entries": sorted(entries, key=lambda entry: entry["record_id"]),
                        "manifest_record_count": len(entries), "side_token": side,
                        "contact_side": semantics["contact_side"], "screen_face": semantics["screen_face"],
                        "inplane_orientation": orientation,
                        "placement_group_id": value(batch, "placement_group_id", batch_id),
                        "metadata_surface_id": value(batch, "surface_id"),
                        "metadata_surface_name": value(batch, "surface_name")})
    for surface in CLASSES:
        same_class = sorted((batch for batch in batches if batch["surface"] == surface), key=lambda batch: (batch["utc"], batch["batch_id"]))
        if len(same_class) != 4:
            raise ValueError(f"Expected four batches for {surface}; found {len(same_class)}")
        for rank, batch in enumerate(same_class):
            batch["within_surface_utc_rank"] = rank
    for key in ("batch_id", "sha256", "placement_group_id"):
        if len({batch[key] for batch in batches}) != len(batches):
            raise ValueError("Non-independent/duplicated batches share " + key + "; merge groups before training")
    batches.sort(key=lambda batch: (batch["class_index"], batch["within_surface_utc_rank"]))
    for index, batch in enumerate(batches):
        batch["batch_index"] = index
    return batches, ignored


def dsp_configuration():
    window = np.hanning(WINDOW).astype(np.float64)
    frequencies = np.fft.rfftfreq(NFFT, 1.0 / RATE)
    bin_width = RATE / NFFT
    left = np.maximum(0.0, frequencies - bin_width / 2)
    right = np.minimum(RATE / 2, frequencies + bin_width / 2)
    edges = np.geomspace(20.0, 20000.0, 65)
    overlap = np.maximum(0, np.minimum(edges[1:, None], right) - np.maximum(edges[:-1, None], left))
    weights = overlap / (right - left)[None, :]
    tap_time = np.arange(63, dtype=np.float64) - 31
    fir = 2 * 80 / 400 * np.sinc(2 * 80 / 400 * tap_time) * np.hamming(63)
    fir /= np.sum(fir)
    return window, edges, weights, fir


def audio_features(archive, record_id, metadata, window, weights):
    raw = member(archive, record_id + "/audio.wav")
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise Excluded("unsupported_wav_format")
            rate, frames = wav.getframerate(), wav.getnframes()
            payload = wav.readframes(frames)
    except (wave.Error, EOFError) as error:
        raise Excluded("invalid_wav", str(error)) from error
    if rate != RATE:
        raise Excluded("unsupported_audio_sample_rate", str(rate))
    if len(payload) != frames * 2:
        raise Excluded("truncated_wav")
    audio = metadata.get("audio") or {}
    if audio.get("sample_rate_hz") != rate or audio.get("frames") != frames or audio.get("channels") != 1:
        raise Excluded("wav_metadata_mismatch")
    pcm = np.frombuffer(payload, dtype="<i2")
    if not np.any(pcm):
        raise Excluded("audio_silenced")
    signal = pcm.astype(np.float64) / 32768.0
    quality = metadata.get("quality")
    if not isinstance(quality, dict):
        raise Excluded("missing_quality_metadata")
    if quality.get("capture_silencing_detected") is True:
        raise Excluded("audio_silencing_detected_metadata")
    if quality.get("read_stall_warning") is True:
        raise Excluded("audio_read_stall")
    actual_clip = float(np.mean((pcm <= -32768) | (pcm >= 32767)))
    declared_clip = finite(quality.get("clipped_fraction"), "missing_or_invalid_clipped_fraction")
    if not 0 <= declared_clip <= 1:
        raise Excluded("invalid_clipped_fraction_range")
    if max(actual_clip, declared_clip) > 0.001:
        raise Excluded("clipped_fraction_exceeds_0p001", str(max(actual_clip, declared_clip)))
    estimate = finite((metadata.get("timing") or {}).get("excitation_request_frame_estimate"), "invalid_audio_frame_estimate")
    if estimate < 0:
        raise Excluded("negative_audio_frame_estimate")
    start = math.ceil(estimate)
    full_frames = 3 * RATE
    if start + full_frames > frames:
        raise Excluded("insufficient_audio_for_3s_prefix")
    active = signal[start:start + full_frames]
    view = np.lib.stride_tricks.sliding_window_view(active, WINDOW)[::HOP]
    if view.shape != (298, WINDOW):
        raise Excluded("unexpected_stft_frame_count", str(view.shape))
    spectrum = np.fft.rfft(view * window, n=NFFT, axis=1)
    power = np.abs(spectrum) ** 2 / (NFFT * float(np.sum(window ** 2)))
    power[:, 1:-1] *= 2.0
    features = np.log10(weights @ power.T + 1e-12).astype(np.float32)
    levels = np.asarray([math.log10(float(np.sqrt(np.mean(active[:int(round(seconds * RATE))] ** 2))) + 1e-12)
                         for seconds in DURATIONS], dtype=np.float32)
    flags = []
    if max(actual_clip, declared_clip) > 0:
        flags.append("small_clipping_retained")
    if quality.get("low_level_warning") is True:
        flags.append("low_level_warning_retained")
    if abs(actual_clip - declared_clip) > 1 / max(1, frames):
        flags.append("clipping_fraction_metadata_disagreement")
    return features, levels, {"audio_start_frame_ceil": start, "audio_frame_estimate": estimate,
                              "wav_frames": frames, "actual_clipped_fraction": actual_clip,
                              "declared_clipped_fraction": declared_clip, "flags": flags}


def accel_features(archive, record_id, metadata, fir):
    raw = member(archive, record_id + "/accelerometer.csv")
    timestamps, values = [], []
    try:
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
            timestamps.append(int(row["event_boottime_ns"]))
            values.append([float(row[key]) for key in ("x_m_s2", "y_m_s2", "z_m_s2")])
    except (UnicodeError, KeyError, ValueError, OverflowError) as error:
        raise Excluded("invalid_accelerometer_csv", str(error)) from error
    if len(timestamps) < 10:
        raise Excluded("too_few_accelerometer_samples")
    try:
        times = np.asarray(timestamps, dtype=np.int64)
    except (OverflowError, ValueError) as error:
        raise Excluded("invalid_accelerometer_timestamp_range") from error
    xyz = np.asarray(values, dtype=np.float64)
    if not np.isfinite(xyz).all():
        raise Excluded("nonfinite_accelerometer")
    if np.any(np.diff(times) <= 0):
        raise Excluded("nonmonotonic_accelerometer_timestamps")
    timing = metadata.get("timing") or {}
    request = timing.get("excitation_request_boottime_ns")
    if not isinstance(request, int) or isinstance(request, bool) or request <= 0:
        raise Excluded("missing_or_invalid_excitation_timestamp")
    pre_mask = (times >= request - 200_000_000) & (times <= request - 20_000_000)
    if int(np.sum(pre_mask)) < 10:
        raise Excluded("insufficient_pre_gravity_samples")
    gravity = np.median(xyz[pre_mask], axis=0)
    # Each grid point uses only an event whose measurement timestamp <= that point.
    # Include 200 ms of measured pre-roll to exhaust FIR startup before t=0.
    grid = request + np.arange(-80, 1200, dtype=np.int64) * 2_500_000
    indices = np.searchsorted(times, grid, side="right") - 1
    if np.any(indices < 0):
        raise Excluded("accelerometer_pre_grid_coverage_missing")
    ages = grid - times[indices]
    if np.any(ages > 50_000_000):
        raise Excluded("accelerometer_stale_zoh_over_50ms")
    relevant_times = times[indices[0]:indices[-1] + 1]
    if relevant_times.size < 2 or np.max(np.diff(relevant_times)) > 50_000_000:
        raise Excluded("accelerometer_timestamp_gap_over_50ms")
    sensor = metadata.get("accelerometer") or {}
    if sensor.get("event_count") != len(times):
        raise Excluded("accelerometer_event_count_mismatch")
    if sensor.get("dropped_events", 0) != 0:
        raise Excluded("accelerometer_dropped_events")
    dynamic_grid = xyz[indices] - gravity
    filtered = np.column_stack([np.convolve(dynamic_grid[:, axis], fir, mode="full")[:len(grid)] for axis in range(3)])
    dynamic_200 = filtered[80:1280:2]
    if dynamic_200.shape != (600, 3):
        raise Excluded("unexpected_accelerometer_shape")
    features = np.column_stack((dynamic_200, np.linalg.norm(dynamic_200, axis=1))).astype(np.float32)
    relevant_hz = (len(relevant_times) - 1) * 1e9 / int(relevant_times[-1] - relevant_times[0])
    quality = {"pre_gravity_median_xyz_m_s2": gravity.tolist(), "pre_gravity_sample_count": int(np.sum(pre_mask)),
               "accel_event_count": len(times), "accel_observed_hz_relevant": float(relevant_hz),
               "accel_zoh_max_age_ms": float(np.max(ages)) / 1e6,
               "accel_zoh_mean_age_ms": float(np.mean(ages)) / 1e6,
               "accel_max_event_gap_ms": float(np.max(np.diff(relevant_times))) / 1e6,
               "accel_fir_group_delay_ms": 77.5}
    return features, quality


def prepare_record(archive, batch, entry, window, weights, fir):
    record_id = entry["record_id"]
    for key, filename in (("metadata", "metadata.json"), ("audio", "audio.wav"), ("accelerometer", "accelerometer.csv")):
        if entry.get(key) != record_id + "/" + filename:
            raise Excluded("manifest_member_path_mismatch", key)
    metadata = member_json(archive, record_id + "/metadata.json")
    if metadata.get("status") != "complete" or metadata.get("record_id") != record_id:
        raise Excluded("incomplete_or_mismatched_record_identity")
    if value(metadata, "batch_id") != batch["batch_id"]:
        raise Excluded("record_batch_id_mismatch")
    if value(metadata, "is_test") is not False:
        raise Excluded("record_test_or_test_status_missing")
    if value(metadata, "placement_group_id", batch["batch_id"]) != batch["placement_group_id"]:
        raise Excluded("record_placement_group_mismatch")
    sample_index = value(metadata, "sample_index")
    if not isinstance(sample_index, int) or isinstance(sample_index, bool) or sample_index < 1:
        raise Excluded("invalid_sample_index")
    vibration = metadata.get("vibration") or {}
    if vibration.get("requested") is not True or vibration.get("requested_duration_ms") != 3000:
        raise Excluded("not_active_3s_capture")
    audio, level, audio_quality = audio_features(archive, record_id, metadata, window, weights)
    accel, accel_quality = accel_features(archive, record_id, metadata, fir)
    if not all(np.isfinite(array).all() for array in (audio, accel, level)):
        raise Excluded("nonfinite_prepared_features")
    record = {"record_id": record_id, "sample_index": sample_index, "batch_id": batch["batch_id"],
              "batch_index": batch["batch_index"], "group": batch["batch_index"],
              "placement_group_id": batch["placement_group_id"], "surface": batch["surface"],
              "label": batch["class_index"], "class_index": batch["class_index"],
              "raw_archive_name": batch["raw_archive_name"], "canonical_archive_name": batch["canonical_archive_name"],
              "side_token": batch["side_token"], "contact_side": batch["contact_side"],
              "screen_face": batch["screen_face"], "inplane_orientation": batch["inplane_orientation"],
              "saved_at_utc": metadata.get("saved_at_utc"), "batch_utc": batch["utc"],
              "within_surface_utc_rank": batch["within_surface_utc_rank"],
              "raw_context": {key: value(metadata, key) for key in ("surface_id", "surface_name", "session_label", "placement", "orientation_degrees", "screen_orientation", "notes", "phone_case")},
              "quality": {"audio": audio_quality, "accelerometer": accel_quality, "metadata": metadata.get("quality", {})}}
    return audio, accel, level, record


def save_array(path, array):
    temporary = path.with_name(path.name + ".pending")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def main():
    global np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Run research preprocessing on the authorized Linux host; Windows execution is disabled")
    import numpy as numpy_module
    np = numpy_module
    root, label_path = args.data_root.expanduser().resolve(strict=True), args.labels.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    if not root.is_dir() or output == root or root in output.parents:
        parser.error("Use a data directory and an output directory outside the raw data tree")
    if output.exists() and any(output.iterdir()):
        parser.error("Output must be new or empty; completed and partial caches are never overwritten")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    labels = json.loads(label_path.read_text(encoding="utf-8-sig"))
    batches, ignored = inventory(root, labels)
    window, edges, weights, fir = dsp_configuration()
    audio_list, accel_list, level_list, records, exclusions = [], [], [], [], []
    for batch in batches:
        progress(f"Batch {batch['batch_index'] + 1}/{len(batches)} {batch['raw_archive_name']}: all {len(batch['entries'])} records")
        begin = len(records)
        excluded_begin = len(exclusions)
        sample_indices = set()
        with zipfile.ZipFile(batch["path"], "r") as archive:
            for entry in batch["entries"]:
                try:
                    audio, accel, level, record = prepare_record(archive, batch, entry, window, weights, fir)
                    if record["sample_index"] in sample_indices:
                        raise Excluded("duplicate_successful_sample_index")
                    sample_indices.add(record["sample_index"])
                    record["row_index"] = len(records)
                    audio_list.append(audio)
                    accel_list.append(accel)
                    level_list.append(level)
                    records.append(record)
                except Excluded as error:
                    exclusions.append({"record_id": entry["record_id"], "batch_index": batch["batch_index"],
                                       "batch_id": batch["batch_id"], "raw_archive_name": batch["raw_archive_name"],
                                       "reason": error.reason, "detail": error.detail})
        batch["included_count"] = len(records) - begin
        batch["excluded_count"] = len(exclusions) - excluded_begin
        batch["cache_start_index"] = begin
        batch["cache_end_index_exclusive"] = len(records)
        del batch["entries"]
        progress(f"Batch complete: included={batch['included_count']} excluded={batch['excluded_count']}")
        if not batch["included_count"]:
            raise RuntimeError("No usable records in batch " + batch["batch_id"])
    if not records:
        raise RuntimeError("No usable records; no completed cache published")
    progress(f"Write arrays: {len(records)} included, {len(exclusions)} excluded")
    arrays = {"audio": np.stack(audio_list), "accel": np.stack(accel_list), "level": np.stack(level_list),
              "y": np.asarray([row["class_index"] for row in records], dtype=np.int64),
              "group": np.asarray([row["batch_index"] for row in records], dtype=np.int64)}
    shapes = {}
    for name, array in arrays.items():
        save_array(output / (name + ".npy"), array)
        shapes[name] = {"file": name + ".npy", "shape": list(array.shape), "dtype": str(array.dtype)}
    atomic_json(output / "records.json", records)
    manifest = {"status": "complete", "cache_version": VERSION, "completed_at_utc": now(),
                "hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
                "numpy_version": np.__version__, "elapsed_wall_seconds": time.monotonic() - started,
                "data_root": str(root), "output": str(output), "classes": list(CLASSES),
                "record_count": len(records), "input_record_count": sum(batch["manifest_record_count"] for batch in batches),
                "prefix_seconds": list(DURATIONS), "prefix_frames": list(PREFIX_FRAMES),
                "prefix_accel_samples": [100, 200, 400, 600], "arrays": shapes, "records_file": "records.json",
                "batches": batches, "ignored_zip_paths": ignored,
                "sourcehashes": {batch["raw_archive_name"]: batch["sha256"] for batch in batches},
                "label_mapping": labels, "label_mapping_sha256": sha256_file(label_path),
                "preprocessing_code_sha256": sha256_file(Path(__file__)),
                "exclusion_counts": dict(collections.Counter(row["reason"] for row in exclusions)),
                "exclusions": exclusions,
                "preprocessing": {
                    "audio": {"input": "mono PCM16 / 32768", "sample_rate_hz": RATE,
                              "alignment": "ceil(excitation_request_frame_estimate); no onset estimation from future signal",
                              "duration_seconds": 3, "window_samples": WINDOW, "window": "numpy.hanning(1024), symmetric",
                              "n_fft": NFFT, "hop_samples": HOP, "center": False, "pad_end": False,
                              "detrend": False, "power": "abs(rfft(window*x,n=2048))**2 / (2048*sum(window**2)); double interior one-sided bins",
                              "band_edges_hz": edges.tolist(), "band_integration": "fractional overlap with clipped half-bin cells, sum weighted bin power; no bandwidth division",
                              "log": "log10(band_power + 1e-12)", "prefix_frames": list(PREFIX_FRAMES)},
                    "level": {"columns_seconds": list(DURATIONS), "formula": "log10(sqrt(mean(prefix_pcm_normalized**2)) + 1e-12)"},
                    "accelerometer": {"gravity": "per-axis median of events in request-relative [-0.20,-0.02] seconds; subtract once before filtering",
                                      "min_pre_events": 10, "internal_rate_hz": 400,
                                      "resampling": "causal zero-order hold: latest event timestamp <= each grid point; no future interpolation",
                                      "grid_ns": "request_ns + arange(-80,1200)*2500000",
                                      "maximum_timestamp_gap_ms": 50, "maximum_zoh_age_ms": 50,
                                      "fir": "63 taps: 2*80/400*sinc(2*80/400*(arange(63)-31))*hamming(63), normalized to unit sum",
                                      "fir_taps": fir.tolist(), "fir_cutoff_hz": 80, "fir_group_delay_ms": 77.5,
                                      "startup": "causal convolution zero state at -0.2s; 200ms pre-roll exceeds 155ms FIR support",
                                      "output_rate_hz": 200, "output_times_seconds": "0,0.005,...,2.995",
                                      "channels": ["dynamic_x_m_s2", "dynamic_y_m_s2", "dynamic_z_m_s2", "filtered_xyz_norm_m_s2"],
                                      "delay_note": "77.5ms FIR group delay remains uncompensated; causal ZOH adds variable event age recorded per record. No extra fixed 5ms interpolation delay.",
                                      "causality_limit": "SensorEvent timestamps provide measurement-time causality; callback delivery times are unavailable, so real-time availability/latency is not verified."},
                    "quality": {"exclude": ["missing/corrupt required members or metadata", "not complete or test status unknown/true", "not active 3s", "missing alignment or short audio", "audio silenced", "read_stall_warning", "max(actual,declared) clipped_fraction > 0.001", "invalid/short/nonmonotonic/gapped acceleration"],
                                "retain_with_flag": ["0 < clipped_fraction <= 0.001", "low_level_warning"],
                                "selection_note": "Integrity/quality selection uses the complete recorded trial. Prefix features themselves use only pre-roll and data available by that prefix."},
                    "split": "No split assigned. group.npy=batch_index, class then UTC rank exactly as baseline. Keep each physical placement batch and all derived prefixes together.",
                    "normalization": "None fitted here; fit normalization using training groups only."}}
    # Consumers must require this completion marker before opening any cache arrays.
    atomic_json(output / "manifest.json", manifest)
    progress(f"Complete cache published: {output} ({len(records)} rows)")


if __name__ == "__main__":
    main()

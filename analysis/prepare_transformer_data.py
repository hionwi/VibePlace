#!/usr/bin/env python3
"""Build a fresh seven-surface Transformer cache from the audited 2026-10-07 ZIPs.

Run only on the authorized laboratory Linux host. Source ZIPs are read-only.
Per-record fixed DSP is reused; no old model, fitted normalization, or split is
loaded. Each physical placement remains one group. manifest.json is published
only after every output array passes finite/shape checks and has a SHA-256 hash.
"""

import argparse
import collections
import concurrent.futures
import datetime as dt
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

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

VERSION = "vibeplace-transformer-seven-surfaces-v1"
POSES = (("face_up", "vertical"), ("face_down", "vertical"),
         ("face_up", "horizontal"), ("face_down", "horizontal"))
ARRAY_CONTRACT = {
    "audio": ((64, 298), "float32"),
    "accel": ((600, 4), "float32"),
    "level": ((4,), "float32"),
    "tabular": ((108,), "float32"),
    "y": ((), "int64"),
    "groups": ((), "int64"),
    "pose": ((), "int64"),
}


def initialize_dsp():
    import numpy as np
    import prepare_training_data as dsp
    import probe_baselines as stats
    dsp.np = np  # Its normal CLI sets this; worker imports must do so explicitly.
    return np, dsp, stats


def read_audio_features(archive, record_id, metadata, window, weights, np, dsp):
    """Identical v1 transform, with clipping retained and recorded as a flag."""
    raw = dsp.member(archive, record_id + "/audio.wav")
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise dsp.Excluded("unsupported_wav_format")
            rate, frames = wav.getframerate(), wav.getnframes()
            payload = wav.readframes(frames)
    except (wave.Error, EOFError) as error:
        raise dsp.Excluded("invalid_wav", str(error)) from error
    if rate != dsp.RATE:
        raise dsp.Excluded("unsupported_audio_sample_rate", str(rate))
    if len(payload) != frames * 2:
        raise dsp.Excluded("truncated_wav")
    audio_metadata = metadata.get("audio") or {}
    if (audio_metadata.get("sample_rate_hz") != rate or
            audio_metadata.get("frames") != frames or audio_metadata.get("channels") != 1):
        raise dsp.Excluded("wav_metadata_mismatch")
    quality = metadata.get("quality")
    if not isinstance(quality, dict):
        raise dsp.Excluded("missing_quality_metadata")
    if quality.get("read_stall_warning") is True:
        raise dsp.Excluded("audio_read_stall")
    pcm = np.frombuffer(payload, dtype="<i2")
    if not np.any(pcm) or quality.get("capture_silencing_detected") is True:
        raise dsp.Excluded("audio_silenced_or_capture_silencing_detected")
    signal = pcm.astype(np.float64) / 32768.0
    anchor = dsp.finite((metadata.get("timing") or {}).get("excitation_request_frame_estimate"),
                        "invalid_audio_frame_estimate")
    if anchor < 0:
        raise dsp.Excluded("negative_audio_frame_estimate")
    start = math.ceil(anchor)
    if start + 3 * rate > len(signal):
        raise dsp.Excluded("insufficient_audio_for_3s_prefix")
    active = signal[start:start + 3 * rate]
    windows = np.lib.stride_tricks.sliding_window_view(active, dsp.WINDOW)[::dsp.HOP]
    if windows.shape != (298, dsp.WINDOW):
        raise dsp.Excluded("unexpected_stft_frame_count", str(windows.shape))
    spectrum = np.fft.rfft(windows * window, n=dsp.NFFT, axis=1)
    power = np.abs(spectrum) ** 2 / (dsp.NFFT * float(np.sum(window ** 2)))
    power[:, 1:-1] *= 2.0
    features = np.log10(weights @ power.T + 1e-12).astype(np.float32)
    levels = np.asarray([math.log10(float(np.sqrt(np.mean(active[:int(round(s * rate))] ** 2))) + 1e-12)
                         for s in dsp.DURATIONS], dtype=np.float32)
    actual_clip = float(np.mean((pcm <= -32768) | (pcm >= 32767)))
    declared_clip = quality.get("clipped_fraction")
    flags = []
    if actual_clip > 0 or (isinstance(declared_clip, (int, float)) and declared_clip > 0):
        flags.append("clipping_retained")
    if quality.get("low_level_warning") is True:
        flags.append("low_level_warning_retained")
    pre_end = math.floor(anchor - 0.02 * rate)
    pre_start = pre_end - round(0.20 * rate)
    active_pre_db = None
    if pre_start >= 0:
        pre_power = float(np.mean(signal[pre_start:pre_end] ** 2))
        active_pre_db = float(10 * np.log10((float(np.mean(active ** 2)) + 1e-12) / (pre_power + 1e-12)))
        if active_pre_db < 0:
            flags.append("background_louder_than_active_retained")
    return features, levels, active, {
        "audio_start_frame_ceil": start, "audio_frame_estimate": anchor,
        "wav_frames": frames, "actual_clipped_fraction": actual_clip,
        "declared_clipped_fraction": declared_clip,
        "active_pre_ratio_db": active_pre_db, "flags": flags,
    }


def inventory(root, label_document, dsp):
    labels = label_document.get("labels")
    if not isinstance(labels, list) or len(labels) != 28:
        raise ValueError("Expected exactly 28 audited archive labels")
    classes = sorted({row["surface"] for row in labels})
    if len(classes) != 7:
        raise ValueError("Expected seven surfaces")
    batches, seen = [], collections.defaultdict(set)
    for row in labels:
        name = row["archive"]
        if not isinstance(name, str) or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Archive label must be a basename")
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or symlink archive: " + name)
        sha = row["sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", sha):
            raise ValueError("Invalid audited SHA-256: " + name)
        pose = POSES.index((row["screen_face"], row["inplane_orientation"]))
        class_index = classes.index(row["surface"])
        group = 4 * class_index + pose
        for key, value in (("archive", name), ("sha256", sha), ("batch_id", row["batch_id"]),
                           ("placement_group_id", row["placement_group_id"]), ("group", group)):
            if value in seen[key]:
                raise ValueError("Repeated label " + key + ": " + str(value))
            seen[key].add(value)
        if row["records"] != 1000:
            raise ValueError("Audited archive should contain 1000 records: " + name)
        batches.append({
            "path": str(path.resolve()), "raw_archive_name": name,
            "canonical_archive_name": row["canonical_filename"], "surface": row["surface"],
            "class_index": class_index, "batch_index": group, "group": group,
            "pose": pose, "within_surface_pose_rank": pose,
            "screen_face": row["screen_face"], "contact_side": row["contact_side"],
            "inplane_orientation": row["inplane_orientation"], "batch_id": row["batch_id"],
            "placement_group_id": row["placement_group_id"], "sha256": sha,
            "bytes": path.stat().st_size, "manifest_record_count": row["records"],
            "new_old_status": row.get("new_old_status"),
            "independent_replacement": False,
        })
    if seen["group"] != set(range(28)):
        raise ValueError("Every surface must contain all four confirmed poses")
    actual = {p.name for p in root.glob("*.zip")}
    if actual != seen["archive"]:
        raise ValueError("ZIP inventory differs from audited label table: " + str(actual ^ seen["archive"]))
    return classes, sorted(batches, key=lambda row: row["batch_index"])


def process_batch(task):
    batch, parts_directory = task
    np, dsp, stats = initialize_dsp()
    started = time.monotonic()
    path = Path(batch["path"])
    if dsp.sha256_file(path) != batch["sha256"]:
        raise ValueError("Archive changed since audit: " + path.name)
    part = Path(parts_directory) / ("group_%02d" % batch["batch_index"])
    part.mkdir()
    window, _, weights, fir = dsp.dsp_configuration()
    records, exclusions = [], []
    arrays = {key: np.empty((1000,) + shape, dtype=dtype)
              for key, (shape, dtype) in ARRAY_CONTRACT.items()}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate member names: " + path.name)
        raw_batch = dsp.member_json(archive, "batch.json")
        manifest = dsp.member_json(archive, "dataset_manifest.json")
        if raw_batch.get("batch_id") != batch["batch_id"] or manifest.get("batch_id") != batch["batch_id"]:
            raise ValueError("Audited batch identity mismatch: " + path.name)
        if dsp.value(raw_batch, "placement_group_id", batch["batch_id"]) != batch["placement_group_id"]:
            raise ValueError("Audited placement group mismatch: " + path.name)
        entries = manifest.get("records")
        if not isinstance(entries, list) or len(entries) != 1000:
            raise ValueError("Archive does not contain 1000 manifest records: " + path.name)
        if manifest.get("record_count") != 1000 or raw_batch.get("completed_count") != 1000:
            raise ValueError("Count metadata mismatch: " + path.name)
        ids = [entry.get("record_id") for entry in entries]
        if any(not isinstance(rid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", rid) for rid in ids):
            raise ValueError("Invalid record ID: " + path.name)
        if len(set(ids)) != 1000 or set(raw_batch.get("record_ids", [])) != set(ids):
            raise ValueError("Duplicated or mismatched record list: " + path.name)
        seen_samples = set()
        for entry in sorted(entries, key=lambda item: item["record_id"]):
            record_id = entry["record_id"]
            try:
                for key, filename in (("metadata", "metadata.json"), ("audio", "audio.wav"),
                                      ("accelerometer", "accelerometer.csv")):
                    if entry.get(key) != record_id + "/" + filename:
                        raise dsp.Excluded("manifest_member_path_mismatch", key)
                metadata = dsp.member_json(archive, record_id + "/metadata.json")
                if metadata.get("status") != "complete" or metadata.get("record_id") != record_id:
                    raise dsp.Excluded("incomplete_or_mismatched_record_identity")
                if dsp.value(metadata, "batch_id") != batch["batch_id"]:
                    raise dsp.Excluded("record_batch_id_mismatch")
                if dsp.value(metadata, "is_test") is not False:
                    raise dsp.Excluded("record_test_or_test_status_missing")
                if dsp.value(metadata, "placement_group_id", batch["batch_id"]) != batch["placement_group_id"]:
                    raise dsp.Excluded("record_placement_group_mismatch")
                sample = dsp.value(metadata, "sample_index")
                if not isinstance(sample, int) or isinstance(sample, bool) or not 1 <= sample <= 1000:
                    raise dsp.Excluded("invalid_sample_index")
                if sample in seen_samples:
                    raise ValueError("Duplicate sample index within batch: " + path.name)
                seen_samples.add(sample)
                vibration = metadata.get("vibration") or {}
                if vibration.get("requested") is not True or vibration.get("requested_duration_ms") != 3000:
                    raise dsp.Excluded("not_active_3s_capture")
                audio, level, active, audio_quality = read_audio_features(
                    archive, record_id, metadata, window, weights, np, dsp)
                accel, accel_quality = dsp.accel_features(archive, record_id, metadata, fir)
                times, xyz = stats.read_accelerometer(archive, record_id + "/accelerometer.csv",
                                                    metadata["timing"]["excitation_request_boottime_ns"])
                stat_accel, stat_quality = stats.accel_features(times, xyz, 3.0)
                tabular = np.concatenate((stats.audio_features(active, dsp.RATE), stat_accel)).astype(np.float32)
                data = {"audio": audio, "accel": accel, "level": level, "tabular": tabular,
                        "y": np.asarray(batch["class_index"], np.int64),
                        "groups": np.asarray(batch["group"], np.int64), "pose": np.asarray(batch["pose"], np.int64)}
                for key, arr in data.items():
                    if arr.shape != ARRAY_CONTRACT[key][0] or not np.isfinite(arr).all():
                        raise dsp.Excluded("nonfinite_or_invalid_feature_shape", key + ": " + str(arr.shape))
                index = len(records)
                for key, arr in data.items():
                    arrays[key][index] = arr
                records.append({
                    "record_id": record_id, "sample_index": sample, "batch_id": batch["batch_id"],
                    "batch_index": batch["batch_index"], "group": batch["group"],
                    "placement_group_id": batch["placement_group_id"], "surface": batch["surface"],
                    "class_index": batch["class_index"], "label": batch["class_index"],
                    "pose": batch["pose"], "within_surface_pose_rank": batch["pose"],
                    "screen_face": batch["screen_face"], "contact_side": batch["contact_side"],
                    "inplane_orientation": batch["inplane_orientation"],
                    "raw_archive_name": path.name, "canonical_archive_name": batch["canonical_archive_name"],
                    "quality": {"audio": audio_quality, "accelerometer": accel_quality,
                                "tabular_accelerometer": stat_quality, "metadata": metadata.get("quality", {})},
                })
            except (dsp.Excluded, stats.Excluded) as error:
                exclusions.append({"record_id": record_id, "batch_index": batch["batch_index"],
                                   "batch_id": batch["batch_id"], "raw_archive_name": path.name,
                                   "reason": error.reason, "detail": error.detail})
    if not records:
        raise ValueError("No accepted records: " + path.name)
    for key, arr in arrays.items():
        dsp.save_array(part / (key + ".npy"), arr[:len(records)])
    batch["included_count"] = len(records)
    batch["excluded_count"] = len(exclusions)
    batch["preparation_elapsed_seconds"] = time.monotonic() - started
    dsp.atomic_json(part / "records.json", records)
    dsp.atomic_json(part / "exclusions.json", exclusions)
    dsp.atomic_json(part / "batch.json", batch)
    print(f"batch={batch['batch_index']:02d} archive={path.name} included={len(records)} "
          f"excluded={len(exclusions)} seconds={time.monotonic() - started:.1f}", flush=True)
    return batch, str(part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--keep-batch-cache", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Run research preprocessing on the authorized laboratory Linux host")
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be in [1,16]")
    np, dsp, stats = initialize_dsp()
    root = args.data_root.expanduser().resolve(strict=True)
    label_path = args.labels.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    if not root.is_dir() or output == root or root in output.parents:
        parser.error("Output must be outside the raw archive directory")
    if output.exists() and any(output.iterdir()):
        parser.error("Output must be new or empty; never overwrite an existing cache")
    started = time.monotonic()
    label_document = json.loads(label_path.read_text(encoding="utf-8-sig"))
    classes, batches = inventory(root, label_document, dsp)
    output.mkdir(parents=True, exist_ok=True)
    parts = output / ".batch-cache"
    parts.mkdir()
    dsp.atomic_json(output / "PREPARING.json", {
        "cache_version": VERSION, "started_at_utc": dsp.now(), "hostname": socket.gethostname(),
        "classes": classes, "expected_records": 28000, "workers": args.workers,
        "label_mapping_sha256": dsp.sha256_file(label_path),
        "selection_policy": "All audited records; exclude read_stall_warning and structural signal/metadata failures. Retain clipping, low-level, and low SNR flags.",
    })
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        completed = list(pool.map(process_batch, [(batch, str(parts)) for batch in batches]))
    completed.sort(key=lambda item: item[0]["batch_index"])
    records, exclusions, seen_record_ids = [], [], set()
    for batch, part_string in completed:
        part = Path(part_string)
        local_rows = json.loads((part / "records.json").read_text())
        local_exclusions = json.loads((part / "exclusions.json").read_text())
        batch["cache_start_index"] = len(records)
        for row in local_rows + local_exclusions:
            if row["record_id"] in seen_record_ids:
                raise ValueError("Record ID repeats across batches: " + row["record_id"])
            seen_record_ids.add(row["record_id"])
        for row in local_rows:
            row["row_index"] = len(records)
            records.append(row)
        exclusions.extend(local_exclusions)
        batch["cache_end_index_exclusive"] = len(records)
    if len(seen_record_ids) != 28000 or len(records) + len(exclusions) != 28000:
        raise ValueError("Accepted/excluded records do not partition all 28000 inputs")
    array_info = {}
    for key, (tail, dtype) in ARRAY_CONTRACT.items():
        temporary = output / (key + ".npy.pending")
        destination = output / (key + ".npy")
        mapped = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype,
                                         shape=(len(records),) + tail)
        for batch, part_string in completed:
            source = np.load(Path(part_string) / (key + ".npy"), mmap_mode="r", allow_pickle=False)
            start, end = batch["cache_start_index"], batch["cache_end_index_exclusive"]
            if source.shape != (end - start,) + tail or str(source.dtype) != dtype:
                raise ValueError("Batch array shape/dtype mismatch")
            for offset in range(0, len(source), 128):
                chunk = source[offset:offset + 128]
                if not np.isfinite(chunk).all():
                    raise ValueError("Nonfinite output array")
                mapped[start + offset:start + offset + len(chunk)] = chunk
            # A sliced memmap keeps its parent mapping open. Release it before
            # deleting the source; NFS otherwise retains an .nfs* file on unlink.
            del chunk
            del source
        mapped.flush()
        del mapped
        os.replace(temporary, destination)
        array_info[key] = {"file": destination.name, "shape": [len(records), *tail],
                           "dtype": dtype, "sha256": dsp.sha256_file(destination),
                           "finite_checked": True, "bytes": destination.stat().st_size}
        print("merged", key, array_info[key]["shape"], flush=True)
    dsp.atomic_json(output / "records.json", records)
    dsp.atomic_json(output / "exclusions.json", exclusions)
    _, edges, _, fir = dsp.dsp_configuration()
    code_paths = [Path(__file__), Path(dsp.__file__), Path(stats.__file__)]
    manifest = {
        "status": "complete", "cache_version": VERSION, "completed_at_utc": dsp.now(),
        "hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
        "numpy_version": np.__version__, "elapsed_wall_seconds": time.monotonic() - started,
        "data_root": str(root), "output": str(output), "classes": classes, "class_order": classes,
        "record_count": len(records), "input_record_count": 28000, "group_count": 28,
        "duration_seconds": 3.0, "prefix_seconds": list(dsp.DURATIONS),
        "prefix_frames": list(dsp.PREFIX_FRAMES), "prefix_accel_samples": [100, 200, 400, 600],
        "arrays": array_info, "records_file": "records.json",
        "records_sha256": dsp.sha256_file(output / "records.json"),
        "exclusions_sha256": dsp.sha256_file(output / "exclusions.json"),
        "batches": [batch for batch, _ in completed],
        "sourcehashes": {batch["raw_archive_name"]: batch["sha256"] for batch, _ in completed},
        "label_mapping": label_document, "label_mapping_path": str(label_path),
        "label_mapping_sha256": dsp.sha256_file(label_path),
        "source_code_sha256": {path.name: dsp.sha256_file(path) for path in code_paths},
        "exclusion_counts": dict(collections.Counter(row["reason"] for row in exclusions)),
        "exclusions": exclusions,
        "pose_order": [{"pose": index, "screen_face": face, "inplane_orientation": direction}
                       for index, (face, direction) in enumerate(POSES)],
        "preprocessing": {
            "audio": {"source": "prepare_training_data.py DSP, copied transformation exactly",
                      "input": "44.1 kHz mono PCM16 / 32768", "alignment": "ceil(excitation_request_frame_estimate)",
                      "window_samples": 1024, "window": "symmetric numpy.hanning", "fft_samples": 2048,
                      "hop_samples": 441, "center": False, "pad_end": False, "detrend": False,
                      "band_edges_hz": edges.tolist(), "band_integration": "fractional overlap with clipped half-bin cells",
                      "power": "abs(rfft(window*x,n=2048))**2/(2048*sum(window**2)); double interior one-sided bins",
                      "output": "log10(band_power + 1e-12), 64 bands by 298 frames"},
            "accelerometer": {"source": "prepare_training_data.accel_features unchanged",
                              "gravity": "per-axis median of request-relative [-0.20,-0.02] second events",
                              "resampling": "400 Hz causal ZOH, 50 ms maximum event age/gap; 63 tap 80 Hz FIR then decimate to 200 Hz",
                              "fir_taps": fir.tolist(), "group_delay_ms": 77.5,
                              "channels": ["dynamic_x", "dynamic_y", "dynamic_z", "dynamic_xyz_norm"],
                              "times_seconds": "0,0.005,...,2.995"},
            "level": {"columns_seconds": list(dsp.DURATIONS), "formula": "log10(prefix RMS + 1e-12)"},
            "tabular": {"source": "probe_baselines.audio_features and accel_features unchanged",
                        "columns": stats.audio_feature_names() + stats.accel_feature_names(),
                        "audio_dimensions": 72, "accelerometer_dimensions": 36,
                        "duration_seconds": 3.0,
                        "note": "Accelerometer uses prefix-own DC centering and prefix-contained interpolation. Separate from causal sequence DSP; Android feature parity requires implementation."},
            "quality": {"selection": "Exclude read stalls and corrupt/missing/incomplete/invalid or uncovered required data",
                        "retained": "Clipping, low-level audio, background louder than active, and all valid weak signals; no amplitude/SNR threshold selection",
                        "selection_timing": "Integrity checks inspect the full recorded trial; no model/prediction used"},
            "grouping": "groups.npy = 4*class_index + pose; pose is confirmed label rank, not UTC order. Each group is one stationary physical placement with correlated automatic repetitions.",
            "normalization": "No dataset-fitted transform here; fit using training groups only",
            "model_inputs": "Only audio, accel, optional level/tabular. Class/group/pose metadata is for labels and splits; filenames, timestamps, and surface metadata are not signal inputs.",
            "weights": "No pretrained or earlier VibePlace model weights used",
        },
    }
    dsp.atomic_json(output / "manifest.json", manifest)
    if not args.keep_batch_cache:
        cleanup_warnings = []
        for _, part_string in completed:
            part = Path(part_string)
            for key in ARRAY_CONTRACT:
                try:
                    (part / (key + ".npy")).unlink()
                except OSError as error:
                    cleanup_warnings.append({"path": str(part / (key + ".npy")), "error": str(error)})
            for filename in ("records.json", "exclusions.json", "batch.json"):
                try:
                    (part / filename).unlink()
                except OSError as error:
                    cleanup_warnings.append({"path": str(part / filename), "error": str(error)})
            try:
                part.rmdir()
            except OSError as error:
                cleanup_warnings.append({"path": str(part), "error": str(error)})
        try:
            parts.rmdir()
        except OSError as error:
            cleanup_warnings.append({"path": str(parts), "error": str(error)})
        # Private staging cleanup has no effect on the completed cache contract.
        # Keep the completion manifest immutable and document any cleanup issue.
        dsp.atomic_json(output / "staging_cleanup.json", {
            "status": "complete" if not cleanup_warnings else "retained_staging_files",
            "warnings": cleanup_warnings,
        })
        if cleanup_warnings:
            print("WARNING: valid cache complete; private staging cleanup left files", flush=True)
    print("complete", json.dumps({"rows": len(records), "excluded": len(exclusions),
                                  "classes": classes, "seconds": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    main()

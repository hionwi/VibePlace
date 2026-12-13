#!/usr/bin/env python3
"""Recompute fixed statistical features directly from request-relative [0,1.5) s.

Use exactly the accepted 27,999 parents in the existing seven-surface cache.
One prefix inherits each parent's placement group; no prefix is independently
selected or silently excluded. Raw archives and the parent cache are read-only.
Research computation is restricted to the authorized laboratory Linux host.
"""

import argparse
import collections
import concurrent.futures
import json
import math
import os
from pathlib import Path
import platform
import socket
import sys
import time
import zipfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

VERSION = "vibeplace-transformer-first-1500ms-v1"
CLASSES = ["bed", "clothes", "computerIron", "desk", "plasticChair", "sofa", "stone"]
KNOWN_STALL = "20260926T212624035Z_c32dfaf3-fbe2-4f25-8249-71749839a0bf"
PARENTS = 27999
CHILDREN = PARENTS
RATE = 44100
DURATION_SECONDS = 1.5
AUDIO_SAMPLES = 66150
DURATION_NS = 1500000000
ARRAYS = {"tabular": ((108,), "float32"), "y": ((), "int64"),
          "groups": ((), "int64"), "pose": ((), "int64"),
          "parent_index": ((), "int64"), "segment_index": ((), "int64")}


def initialize():
    import numpy as np
    import prepare_training_data as io_helpers
    import probe_baselines as dsp
    io_helpers.np = np
    return np, io_helpers, dsp


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_parent_cache(parent_cache, data_root, np, helper):
    manifest_path, records_path = parent_cache / "manifest.json", parent_cache / "records.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    require(manifest.get("status") == "complete", "Parent cache is incomplete")
    require(manifest.get("duration_seconds") == 3.0, "Use the original complete three-second parent cache")
    require(manifest["classes"] == CLASSES and manifest["class_order"] == CLASSES,
            "Unexpected parent class order")
    require(manifest["record_count"] == PARENTS and manifest["input_record_count"] == 28000,
            "Unexpected parent count")
    exclusions = manifest["exclusions"]
    require(len(exclusions) == 1 and exclusions[0]["record_id"] == KNOWN_STALL and
            exclusions[0]["raw_archive_name"] == "bed_front_vertically.zip" and
            exclusions[0]["reason"] == "audio_read_stall", "Parent exclusions differ from frozen selection")
    require(manifest["exclusion_counts"] == {"audio_read_stall": 1}, "Unexpected parent exclusion counts")
    require(helper.sha256_file(parent_cache / "exclusions.json") == manifest["exclusions_sha256"],
            "Parent exclusion file hash mismatch")
    require(json.loads((parent_cache / "exclusions.json").read_text()) == exclusions,
            "Parent exclusion manifest/file mismatch")
    require(helper.sha256_file(records_path) == manifest["records_sha256"], "Parent record manifest hash mismatch")
    records = json.loads(records_path.read_text(encoding="utf-8-sig"))
    require(len(records) == PARENTS and len({row["record_id"] for row in records}) == PARENTS,
            "Parent rows are missing or duplicated")
    arrays = {}
    for name in ("y", "groups", "pose"):
        info = manifest["arrays"][name]
        path = (parent_cache / info["file"]).resolve()
        require(path.parent == parent_cache, "Unsafe parent array path")
        require(helper.sha256_file(path) == info["sha256"], "Parent identity array hash mismatch: " + name)
        array = np.load(path, allow_pickle=False)
        require(array.shape == (PARENTS,) and array.dtype == np.int64, "Invalid parent identity array")
        arrays[name] = array
    require(np.array_equal(arrays["groups"], 4 * arrays["y"] + arrays["pose"]), "Parent group/class/pose mismatch")
    require(set(arrays["groups"].tolist()) == set(range(28)), "Parent groups are incomplete")
    counts = collections.Counter(arrays["groups"].tolist())
    require(dict(counts) == {group: (999 if group == 0 else 1000) for group in range(28)},
            "Unexpected parent group sizes")
    for index, row in enumerate(records):
        require(row["row_index"] == index and row["class_index"] == int(arrays["y"][index]) and
                row["group"] == int(arrays["groups"][index]) and row["pose"] == int(arrays["pose"][index]),
                "Parent record and label arrays disagree at row " + str(index))
    batches = manifest["batches"]
    require(len(batches) == 28 and {batch["batch_index"] for batch in batches} == set(range(28)),
            "Unexpected parent batch inventory")
    label_hashes = {row["archive"]: row["sha256"] for row in manifest["label_mapping"]["labels"]}
    require(len(label_hashes) == 28 and label_hashes == manifest["sourcehashes"],
            "Parent archive hashes differ from audited labels")
    by_group = {group: [] for group in range(28)}
    for row in records:
        by_group[row["group"]].append(row)
    for batch in batches:
        name = batch["raw_archive_name"]
        require(Path(name).name == name and "/" not in name and "\\" not in name, "Unsafe source archive name")
        path = data_root / name
        require(path.is_file() and not path.is_symlink(), "Missing or symbolic-link archive: " + name)
        require(batch["sha256"] == label_hashes[name], "Batch hash differs from audited labels")
        require(batch["included_count"] == len(by_group[batch["batch_index"]]), "Parent batch size mismatch")
    return manifest, records, by_group


def batch_task(task, duration_seconds=DURATION_SECONDS):
    data_root, batch, parents = task
    audio_samples = round(RATE * duration_seconds)
    duration_ns = round(1e9 * duration_seconds)
    duration_ms = round(1000 * duration_seconds)
    np, helper, dsp = initialize()
    started = time.monotonic()
    path = Path(data_root) / batch["raw_archive_name"]
    require(helper.sha256_file(path) == batch["sha256"], "Raw archive changed: " + path.name)
    values = np.empty((len(parents), 108), dtype=np.float32)
    children = []
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "Duplicated archive members: " + path.name)
        raw_batch = helper.member_json(archive, "batch.json")
        raw_manifest = helper.member_json(archive, "dataset_manifest.json")
        require(raw_batch.get("batch_id") == batch["batch_id"] and raw_manifest.get("batch_id") == batch["batch_id"],
                "Raw batch identity differs from parent cache")
        entries = raw_manifest.get("records")
        require(isinstance(entries, list) and len(entries) == 1000, "Raw batch record count differs")
        entries_by_id = {entry["record_id"]: entry for entry in entries}
        require(len(entries_by_id) == 1000 and raw_manifest["record_count"] == 1000 and raw_batch["completed_count"] == 1000,
                "Raw batch count/identity metadata differs")
        expected_parent_ids = set(entries_by_id) - ({KNOWN_STALL} if batch["batch_index"] == 0 else set())
        require({row["record_id"] for row in parents} == expected_parent_ids, "Raw/parent record identity set differs")
        for parent in sorted(parents, key=lambda row: row["row_index"]):
            parent_id = parent["record_id"]
            entry = entries_by_id[parent_id]
            for key, filename in (("metadata", "metadata.json"), ("audio", "audio.wav"), ("accelerometer", "accelerometer.csv")):
                require(entry.get(key) == parent_id + "/" + filename, "Unexpected source member path")
            metadata = helper.member_json(archive, parent_id + "/metadata.json")
            require(metadata.get("status") == "complete" and metadata.get("record_id") == parent_id,
                    "Incomplete or mismatched raw record: " + parent_id)
            require(helper.value(metadata, "batch_id") == batch["batch_id"] and
                    helper.value(metadata, "sample_index") == parent["sample_index"] and
                    helper.value(metadata, "is_test") is False, "Raw parent metadata identity differs")
            require(helper.value(metadata, "placement_group_id", batch["batch_id"]) == parent["placement_group_id"],
                    "Raw/parent placement group differs")
            require((metadata.get("quality") or {}).get("read_stall_warning") is not True,
                    "Accepted parent has unexpected read-stall warning")
            vibration = metadata.get("vibration") or {}
            require(vibration.get("requested") is True and vibration.get("requested_duration_ms") == 3000,
                    "Parent was not an active three-second recording")
            # Recompute directly from raw data; no shorter-window features are combined.
            signal, rate = dsp.read_audio(archive, parent_id + "/audio.wav")
            require(rate == RATE, "Unexpected raw sample rate")
            audio_metadata = metadata.get("audio") or {}
            require(audio_metadata.get("sample_rate_hz") == rate and audio_metadata.get("frames") == len(signal) and
                    audio_metadata.get("channels") == 1, "Raw WAV metadata differs")
            timing = metadata.get("timing") or {}
            anchor = helper.finite(timing.get("excitation_request_frame_estimate"), "invalid_audio_frame_estimate")
            require(anchor >= 0, "Negative request-aligned audio frame")
            start = math.ceil(anchor)
            require(start == parent["quality"]["audio"]["audio_start_frame_ceil"], "Raw/parent audio alignment differs")
            require(start + audio_samples <= len(signal), "Audio does not cover the requested prefix")
            onset = timing.get("excitation_request_boottime_ns")
            require(isinstance(onset, int) and not isinstance(onset, bool) and onset > 0, "Invalid excitation timestamp")
            timestamps, xyz = dsp.read_accelerometer(archive, parent_id + "/accelerometer.csv", onset)
            audio_end = start + audio_samples
            sound = dsp.audio_features(signal[start:audio_end], rate)
            motion, diagnostics = dsp.accel_features(timestamps, xyz, duration_seconds)
            features = np.concatenate((sound, motion)).astype(np.float32)
            require(features.shape == (108,) and np.isfinite(features).all(),
                    "Invalid prefix features; stop without excluding this sample: " + parent_id)
            local_index = len(children)
            values[local_index] = features
            segment_id = f"{parent_id}__first{duration_ms}ms"
            children.append({
                "row_index": parent["row_index"], "source_parent_row_index": parent["row_index"],
                "record_id": segment_id, "segment_id": segment_id,
                "parent_id": parent_id, "parent_record_id": parent_id,
                "parent_saved_at_utc": metadata.get("saved_at_utc"),
                "parent_index": parent["row_index"], "segment_index": 0,
                "sample_index": parent["sample_index"], "batch_id": parent["batch_id"],
                "placement_group_id": parent["placement_group_id"],
                "batch_index": parent["batch_index"], "group": parent["group"],
                "class_index": parent["class_index"], "label": parent["class_index"],
                "surface": parent["surface"], "pose": parent["pose"],
                "screen_face": parent["screen_face"], "contact_side": parent["contact_side"],
                "inplane_orientation": parent["inplane_orientation"],
                "raw_archive_name": batch["raw_archive_name"], "canonical_archive_name": batch["canonical_archive_name"],
                "offset_seconds": 0, "duration_seconds": duration_seconds, "input_interval_seconds": [0, duration_seconds],
                "audio_start_frame": start, "audio_end_frame_exclusive": audio_end,
                "audio_sample_count": audio_samples,
                "accelerometer_start_boottime_ns_inclusive": onset,
                "accelerometer_end_boottime_ns_exclusive": onset + duration_ns,
                "accelerometer_feature_diagnostics": diagnostics,
                "quality_flags_retained_from_parent": parent["quality"]["audio"].get("flags", []),
                "parent_quality": parent["quality"],
            })
    print(f"group={batch['batch_index']:02d} archive={path.name} parents={len(parents)} "
          f"first_{duration_ms}ms_prefixes={len(children)} seconds={time.monotonic() - started:.1f}", flush=True)
    return batch["batch_index"], values, children


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Run research preprocessing on the authorized laboratory Linux host")
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between one and four")
    np, helper, dsp = initialize()
    parent_cache, data_root = args.parent_cache.resolve(strict=True), args.data_root.resolve(strict=True)
    output = args.output.resolve()
    require(parent_cache.is_dir() and data_root.is_dir(), "Expected parent-cache and raw-data directories")
    require(output != parent_cache and parent_cache not in output.parents and
            output != data_root and data_root not in output.parents, "Output must be outside read-only input trees")
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())), "Output must be new or empty")
    started = time.monotonic()
    manifest, parents, by_group = load_parent_cache(parent_cache, data_root, np, helper)
    output.mkdir(parents=True, exist_ok=True)
    helper.atomic_json(output / "PREPARING.json", {
        "version": VERSION, "hostname": socket.gethostname(), "started_at_utc": helper.now(),
        "parent_cache_manifest_sha256": helper.sha256_file(parent_cache / "manifest.json"),
        "expected_parents": PARENTS, "expected_segments": CHILDREN,
        "duration_seconds": DURATION_SECONDS, "input_interval_seconds": [0, 1.5],
        "selection": "Exactly one first-1.5-second prefix of every accepted parent; any structural failure halts preparation",
    })
    arrays = {name: np.empty((CHILDREN,) + shape, dtype=dtype) for name, (shape, dtype) in ARRAYS.items()}
    records = [None] * CHILDREN
    visited = np.zeros(CHILDREN, dtype=np.int64)
    tasks = [(str(data_root), batch, by_group[batch["batch_index"]]) for batch in manifest["batches"]]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(batch_task, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            group, features, children = future.result()
            require(len(features) == len(children), "Worker feature/record count mismatch")
            for local_index, child in enumerate(children):
                index = child["row_index"]
                require(0 <= index < CHILDREN and visited[index] == 0 and child["group"] == group,
                        "Duplicate or misplaced derived row")
                visited[index] += 1
                records[index] = child
                arrays["tabular"][index] = features[local_index]
                for name, field in (("y", "class_index"), ("groups", "group"), ("pose", "pose"),
                                    ("parent_index", "parent_index"), ("segment_index", "segment_index")):
                    arrays[name][index] = child[field]
    require(np.all(visited == 1) and all(row is not None for row in records), "Prefixes do not cover every parent exactly once")
    require(np.array_equal(arrays["parent_index"], np.arange(PARENTS)) and
            np.array_equal(arrays["segment_index"], np.zeros(PARENTS, dtype=np.int64)), "Prefix row ordering mismatch")
    require(len({row["record_id"] for row in records}) == CHILDREN, "Derived segment IDs are not unique")
    require(np.array_equal(arrays["groups"], 4 * arrays["y"] + arrays["pose"]), "Derived group mapping mismatch")
    for name in ("y", "groups", "pose"):
        parent_values = np.load(parent_cache / manifest["arrays"][name]["file"], allow_pickle=False)
        require(np.array_equal(arrays[name], parent_values), "Prefixes do not inherit parent " + name)
    array_info = {}
    for name, array in arrays.items():
        require(np.isfinite(array).all(), "Nonfinite prepared array: " + name)
        path = output / (name + ".npy")
        helper.save_array(path, array)
        array_info[name] = {"file": path.name, "shape": list(array.shape), "dtype": str(array.dtype),
                            "sha256": helper.sha256_file(path), "finite_checked": True, "bytes": path.stat().st_size}
        if name == "tabular":
            array_info[name]["feature_names"] = dsp.audio_feature_names() + dsp.accel_feature_names()
    helper.atomic_json(output / "records.json", records)
    helper.atomic_json(output / "exclusions.json", [])
    batches = []
    for original in sorted(manifest["batches"], key=lambda batch: batch["batch_index"]):
        batch = dict(original)
        prefix_rows = np.flatnonzero(arrays["groups"] == original["batch_index"])
        require(len(prefix_rows) == original["included_count"] and
                int(prefix_rows[0]) == original["cache_start_index"] and
                int(prefix_rows[-1]) + 1 == original["cache_end_index_exclusive"] and
                np.array_equal(prefix_rows, np.arange(original["cache_start_index"], original["cache_end_index_exclusive"])),
                "Parent batch range does not match newly constructed 27,999-row prefix cache")
        batch.update(parent_included_count=original["included_count"],
                     parent_cache_start_index=original["cache_start_index"],
                     parent_cache_end_index_exclusive=original["cache_end_index_exclusive"],
                     included_count=original["included_count"], excluded_count=0,
                     cache_start_index=original["cache_start_index"],
                     cache_end_index_exclusive=original["cache_end_index_exclusive"])
        batch.pop("preparation_elapsed_seconds", None)
        batches.append(batch)
    source_paths = [Path(__file__), Path(helper.__file__), Path(dsp.__file__)]
    result = {
        "status": "complete", "cache_version": VERSION, "completed_at_utc": helper.now(),
        "hostname": socket.gethostname(), "platform": platform.platform(), "python": sys.version,
        "numpy_version": np.__version__, "elapsed_wall_seconds": time.monotonic() - started,
        "classes": CLASSES, "class_order": CLASSES, "record_count": CHILDREN,
        "parent_record_count": PARENTS, "distinct_parent_record_count": PARENTS,
        "independence_note": "The 27999 parent recordings remain correlated within 28 stationary placement groups; one prefix per parent does not create additional independent placements.",
        "group_count": 28, "independent_placement_count": 28,
        "duration_seconds": DURATION_SECONDS, "input_interval_seconds": [0, 1.5],
        "segment_offsets_seconds": [0], "segments_per_parent": 1,
        "input_raw_record_count": 28000, "parent_cache": str(parent_cache), "data_root": str(data_root),
        "parent_cache_manifest_sha256": helper.sha256_file(parent_cache / "manifest.json"),
        "parent_cache_records_sha256": manifest["records_sha256"],
        "parent_cache_arrays": {name: manifest["arrays"][name] for name in ("y", "groups", "pose")},
        "parent_exclusions": manifest["exclusions"], "parent_exclusion_counts": manifest["exclusion_counts"],
        "exclusions": [], "exclusion_counts": {}, "arrays": array_info, "batches": batches,
        "records_file": "records.json", "records_sha256": helper.sha256_file(output / "records.json"),
        "exclusions_sha256": helper.sha256_file(output / "exclusions.json"),
        "sourcehashes": manifest["sourcehashes"], "label_mapping": manifest["label_mapping"],
        "label_mapping_sha256": manifest["label_mapping_sha256"], "pose_order": manifest["pose_order"],
        "source_code_sha256": {path.name: helper.sha256_file(path) for path in source_paths},
        "preprocessing": {
            "duration_seconds": DURATION_SECONDS, "input_interval_seconds": [0, 1.5],
            "tabular": {"dimensions": 108, "audio_dimensions": 72, "accelerometer_dimensions": 36,
                        "columns": dsp.audio_feature_names() + dsp.accel_feature_names(),
                        "source": "Unchanged probe_baselines.audio_features and accel_features recomputed directly from each raw [0,1.5) prefix; no concatenation, averaging, or reuse of one-second summary features"},
            "audio": {"rate_hz": RATE, "samples_per_segment": AUDIO_SAMPLES,
                      "alignment": "start=ceil(parent excitation_request_frame_estimate); use [start,start+66150)",
                      "segment_offsets_seconds": [0], "window_samples": 2048, "hop_samples": 1024,
                      "method": "32 fractional-overlap log spectral bands, 2048-sample symmetric Hann FFT with 1024 hop; band mean/std and eight prefix-only envelope/amplitude statistics"},
            "accelerometer": {"alignment": "Request-relative sensor timestamps; call accel_features(timestamps,xyz,1.5)",
                              "selection": "Only events at timestamps t satisfying 0 <= t < 1.5 seconds",
                              "centering": "Prefix-own xyz mean removed; 200 Hz interpolation confined to prefix events; interpolated mean removed again",
                              "interpolation_rate_hz": 200, "nominal_1500ms_grid_points": 300,
                              "actual_grid_rule": "arange(ceil(first_visible_t*200),floor(last_visible_t*200)+1)/200; endpoint coverage is event-constrained, so actual resampled count may be less than300 and is recorded for each prefix; no endpoint padding or future events",
                              "spectrum_rule": "FFT length max(512,next_power_of_two(actual resampled count)); 20 bands from0 to40Hz, summed xyz power",
                              "checks": "At least135 visible events, >=100Hz observed rate, <=30ms missing endpoints, <=50ms internal gaps, at least225 resampled events; any failure halts the entire cache"},
            "normalization": "No dataset-fitted transform; fit training groups only in trainer",
            "split": "One first-1.5-second prefix per parent; parent_index, original groups, and pose survive unchanged; all correlated parent recordings of a placement remain together",
            "selection": "No new exclusions. Only the previously excluded known read-stall parent is absent. All prior valid clipping, low-level, low SNR, tilt, and ringer flags retained.",
            "weights": "No model weights loaded or used during preprocessing",
            "independence": "27999 first-1.5-second prefixes derive from27999 distinct parent recordings and28 stationary placements",
            "capture_limit": "Prefix data came from recordings with a planned three-second vibration; actual stop-at-1.5-second capture and phone latency remain unmeasured",
        },
    }
    helper.atomic_json(output / "manifest.json", result)
    print("complete", json.dumps({"parents": PARENTS, "prefixes": CHILDREN, "groups": 28,
                                  "duration_seconds": DURATION_SECONDS, "input_interval_seconds": [0, 1.5],
                                  "seconds": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    main()

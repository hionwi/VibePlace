#!/usr/bin/env python3
"""Read-only full-record VibePlace signal audit; run on laboratory Linux."""
import argparse
import collections
import concurrent.futures
import csv
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import platform
import socket
import sys
import time
import wave
import zipfile

LIMIT = 64 * 1024 * 1024
PREFIXES = (0.5, 1.0, 2.0, 3.0)
THRESHOLDS = {
    "audio_low_rms": 1e-4, "pcm_clipped_low": -32768, "pcm_clipped_high": 32767,
    "accel_gap_warning_ms": 25.0, "flat_pose_max_tilt_degrees": 30.0,
    "gravity_norm_min_m_s2": 7.0, "gravity_norm_max_m_s2": 12.0,
    "pre_rms_minimum_window_s": 0.05,
}


def num(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError, OverflowError):
        return None


def obj(value):
    return value if isinstance(value, dict) else {}


def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def bounded_read(z, name, members):
    entries = members.get(name, [])
    if len(entries) != 1:
        raise ValueError(f"Expected one {name}; found {len(entries)}")
    info = entries[0]
    if info.file_size > LIMIT:
        raise ValueError(f"Member exceeds {LIMIT} byte audit bound: {name}")
    data = z.read(info)  # Reading the complete ZIP entry validates its CRC.
    if len(data) != info.file_size:
        raise ValueError(f"Length mismatch: {name}")
    return data


def audit_record(z, name, members, archive):
    import numpy as np
    row = {"archive": archive, "metadata_member": name, "flags": [], "errors": []}
    flags = row["flags"]
    raw_parts = {}
    parent = str(PurePosixPath(name).parent)
    prefix = "" if parent == "." else parent + "/"
    m = {}
    for filename in ("metadata.json", "audio.wav", "accelerometer.csv"):
        try:
            raw_parts[filename] = bounded_read(z, prefix + filename, members)
            row[filename.replace(".", "_") + "_crc_verified"] = True
        except Exception as error:
            row[filename.replace(".", "_") + "_crc_verified"] = False
            row["errors"].append(f"{filename}: {type(error).__name__}: {error}")
    if "metadata.json" in raw_parts:
        try:
            m = json.loads(raw_parts["metadata.json"].decode("utf-8-sig"),
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            if not isinstance(m, dict):
                raise ValueError("Metadata root must be object")
        except Exception as error:
            m = {}
            row["errors"].append(f"metadata_parse: {type(error).__name__}: {error}")
    context = obj(m.get("context"))
    for key in ("surface_id", "surface_name", "surface_kind", "session_label", "placement",
                "orientation_degrees", "screen_orientation", "phone_case", "notes", "is_test",
                "batch_id", "placement_group_id", "sample_index", "collection_mode",
                "automatic_repetition", "independent_replacement", "placement_protocol",
                "app_version", "app_version_code", "timezone_id"):
        row[key] = context.get(key, m.get(key))
    row.update(record_id=m.get("record_id"), status=m.get("status"), saved_at_utc=m.get("saved_at_utc"))
    a, t, v, q, acc = (obj(m.get(key)) for key in ("audio", "timing", "vibration", "quality", "accelerometer"))
    for key, value in {
        "device": obj(m.get("device")), "audio_source": a.get("source"),
        "audio_routed_inputs": a.get("routed_inputs"), "audio_effect_disable_requests": a.get("effect_disable_requests"),
        "audio_active_recording_configuration": a.get("active_recording_configuration"),
        "vibration_policy_start": v.get("policy_at_start"), "vibration_policy_end": v.get("policy_at_end"),
        "vibration_policy_observations": v.get("policy_observations"),
        "vibration_requested": v.get("requested"), "requested_duration_ms": v.get("requested_duration_ms"),
        "maximum_read_gap_ms": t.get("maximum_read_gap_ms"), "audio_buffer_frames": a.get("buffer_frames"),
        "request_frame_estimate": t.get("excitation_request_frame_estimate"),
        "request_boottime_ns": t.get("excitation_request_boottime_ns"),
        "capture_start_wall_time_ms": t.get("capture_start_wall_time_ms"),
        "metadata_accel_count": acc.get("event_count"), "accel_sensor_name": acc.get("name"),
        "accel_sensor_vendor": acc.get("vendor"), "accel_requested_rate_hz": acc.get("requested_rate_hz"),
        "metadata_quality": q,
    }.items():
        row[key] = value
    for key in ("low_level_warning", "clipping_warning", "read_stall_warning", "capture_silencing_detected"):
        if q.get(key) is True:
            flags.append("metadata_" + key)
    duration = num(v.get("requested_duration_ms"))
    if duration != 3000:
        flags.append("requested_duration_not_3000_ms")
    request = num(t.get("excitation_request_boottime_ns"))
    for key in ("excitation_request_return_boottime_ns", "excitation_nominal_end_boottime_ns",
                "excitation_cancel_call_boottime_ns", "audio_stop_call_boottime_ns"):
        value = num(t.get(key))
        row[key + "_after_request_ms"] = (value - request) / 1e6 if value is not None and request is not None else None
        if value is not None and request is not None and value < request:
            flags.append("timing_precedes_request:" + key)
    if all(key in raw_parts for key in ("metadata.json", "audio.wav", "accelerometer.csv")):
        digest = hashlib.sha256()
        for key in ("metadata.json", "audio.wav", "accelerometer.csv"):
            digest.update(key.encode() + b"\0" + len(raw_parts[key]).to_bytes(8, "big") + raw_parts[key])
        row["record_files_sha256"] = digest.hexdigest()
    if "audio.wav" in raw_parts:
        raw = raw_parts["audio.wav"]
        row["audio_wav_sha256"] = hashlib.sha256(raw).hexdigest()
        try:
            with wave.open(io.BytesIO(raw), "rb") as wav:
                rate, frames = wav.getframerate(), wav.getnframes()
                row.update(sample_rate_hz=rate, audio_frames=frames, audio_duration_s=frames / rate,
                           audio_channels=wav.getnchannels(), audio_sample_width=wav.getsampwidth())
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                    raise ValueError("Expected mono PCM16")
                payload = wav.readframes(frames)
            if len(payload) != frames * 2 or frames == 0:
                raise ValueError("Audio payload empty or shorter than declared frames")
            row["audio_pcm_sha256"] = hashlib.sha256(payload).hexdigest()
            pcm = np.frombuffer(payload, dtype="<i2")
            signal = pcm.astype(np.float64) / 32768.0
            clipped = (pcm <= -32768) | (pcm >= 32767)
            row.update(full_rms=float(np.sqrt(np.mean(signal ** 2))), full_clipped_count=int(clipped.sum()),
                       full_clipped_fraction=float(clipped.mean()), full_zero_fraction=float(np.mean(pcm == 0)))
            if clipped.any(): flags.append("exact_saturated_audio_samples")
            if row["full_rms"] < THRESHOLDS["audio_low_rms"]: flags.append("audio_low_rms")
            for key, actual in (("sample_rate_hz", rate), ("frames", frames), ("channels", 1)):
                if num(a.get(key)) != actual: flags.append("audio_metadata_mismatch:" + key)
            if num(q.get("clipped_samples")) != row["full_clipped_count"]:
                flags.append("clipped_count_metadata_mismatch_or_missing")
            estimate = num(t.get("excitation_request_frame_estimate"))
            start = math.ceil(estimate) if estimate is not None and 0 <= estimate < frames else None
            row["audio_start_frame_ceil"] = start
            for seconds in PREFIXES:
                row[f"audio_prefix_{seconds:g}s_covered"] = (start + round(seconds * rate) <= frames) if start is not None else None
            if start is None:
                flags.append("audio_request_alignment_unavailable")
            else:
                row["audio_available_after_request_s"] = (frames - start) / rate
                if duration is not None:
                    stop = start + round(duration * rate / 1000)
                    row["requested_audio_window_covered"] = stop <= frames
                    if stop > frames: flags.append("requested_audio_window_incomplete")
                    active = signal[start:min(stop, frames)]
                    active_clips = clipped[start:min(stop, frames)]
                    if active.size:
                        row["active_rms"] = float(np.sqrt(np.mean(active ** 2)))
                        row["active_clipped_count"] = int(active_clips.sum())
                        row["active_clipped_fraction"] = float(active_clips.mean())
                row["pre_window_s"] = start / rate
                row["pre_rms"] = float(np.sqrt(np.mean(signal[:start] ** 2))) if start else None
                if start >= rate * THRESHOLDS["pre_rms_minimum_window_s"] and row.get("pre_rms", 0) > 0 and row.get("active_rms", 0) > 0:
                    row["active_pre_rms_db_proxy"] = 20 * math.log10(row["active_rms"] / row["pre_rms"])
        except Exception as error:
            row["errors"].append(f"audio_analysis: {type(error).__name__}: {error}")
    if "accelerometer.csv" in raw_parts:
        try:
            events = list(csv.DictReader(io.StringIO(raw_parts["accelerometer.csv"].decode("utf-8-sig"))))
            timestamps = np.asarray([int(e["event_boottime_ns"]) for e in events], dtype=np.int64)
            xyz = np.asarray([[float(e[key]) for key in ("x_m_s2", "y_m_s2", "z_m_s2")] for e in events])
            if len(events) < 2 or not np.isfinite(xyz).all(): raise ValueError("Insufficient or nonfinite accelerometer data")
            gaps = np.diff(timestamps)
            row.update(accel_count=len(events), accel_nonpositive_intervals=int((gaps <= 0).sum()),
                       accel_max_gap_ms=float(gaps.max()) / 1e6, accel_median_gap_ms=float(np.median(gaps)) / 1e6,
                       accel_event_rate_hz=(len(events)-1)*1e9/int(timestamps[-1]-timestamps[0]) if timestamps[-1]>timestamps[0] else None)
            if np.any(gaps <= 0): flags.append("accel_nonmonotonic_timestamps")
            if row["accel_max_gap_ms"] > THRESHOLDS["accel_gap_warning_ms"]: flags.append("accel_gap_over_diagnostic_threshold")
            if num(acc.get("event_count")) != len(events): flags.append("accel_count_metadata_mismatch_or_missing")
            if request is not None:
                request_int = int(request)
                row["accel_first_after_request_ms"] = int(timestamps[0] - request_int) / 1e6
                row["accel_last_after_request_ms"] = int(timestamps[-1] - request_int) / 1e6
                for seconds in PREFIXES:
                    end = request_int + round(seconds * 1e9)
                    row[f"accel_prefix_{seconds:g}s_covered"] = bool(timestamps.min() <= request_int and timestamps.max() >= end and np.all(gaps > 0))
                    selected = timestamps[(timestamps >= request_int) & (timestamps <= end)]
                    row[f"accel_prefix_{seconds:g}s_count"] = len(selected)
                    row[f"accel_prefix_{seconds:g}s_max_internal_gap_ms"] = float(np.diff(selected).max())/1e6 if len(selected)>1 else None
                pre = xyz[timestamps < request_int]
                row["pregravity_event_count"] = len(pre)
                if len(pre):
                    gravity = np.median(pre, axis=0)
                    norm = float(np.linalg.norm(gravity))
                    for axis, value in zip("xyz", gravity): row["pregravity_" + axis + "_m_s2"] = float(value)
                    row["pregravity_norm_m_s2"] = norm
                    pose = "unknown"
                    if THRESHOLDS["gravity_norm_min_m_s2"] <= norm <= THRESHOLDS["gravity_norm_max_m_s2"]:
                        pose = ("face_up" if gravity[2] > 0 else "face_down") if abs(gravity[2])/norm >= math.cos(math.radians(THRESHOLDS["flat_pose_max_tilt_degrees"])) else "tilted"
                    row["gravity_pose_candidate"] = pose
                    if pose in ("face_up", "face_down") and row.get("screen_orientation") in ("face_up", "face_down") and pose != row["screen_orientation"]:
                        flags.append("gravity_pose_differs_from_metadata")
        except Exception as error:
            row["errors"].append(f"accelerometer_analysis: {type(error).__name__}: {error}")
    row["flags"] = sorted(set(flags))
    row["primary_files_read_and_crc_verified"] = all(row.get(key.replace(".", "_") + "_crc_verified") for key in ("metadata.json", "audio.wav", "accelerometer.csv"))
    return row


def audit_archive(path):
    rows, errors = [], []
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""): digest.update(block)
        with zipfile.ZipFile(path) as z:
            members = collections.defaultdict(list)
            for info in z.infolist():
                if not info.is_dir(): members[info.filename].append(info)
            names = sorted(name for name in members if PurePosixPath(name).name == "metadata.json")
            for name in names:
                try: rows.append(audit_record(z, name, members, str(path)))
                except Exception as error: rows.append({"archive": str(path), "metadata_member": name, "flags": [], "errors": [f"record_error: {type(error).__name__}: {error}"]})
    except Exception as error:
        errors.append(f"{type(error).__name__}: {error}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest() if not errors else None, "errors": errors, "rows": rows}


def summarize(rows):
    import numpy as np
    result = {"records": len(rows), "records_with_errors": sum(bool(r["errors"]) for r in rows),
              "primary_files_crc_verified": sum(r.get("primary_files_read_and_crc_verified", False) for r in rows),
              "flag_counts": dict(collections.Counter(flag for r in rows for flag in r["flags"]))}
    for field in ("surface_name", "surface_id", "batch_id", "placement_group_id", "session_label", "sample_rate_hz", "audio_source", "gravity_pose_candidate", "requested_duration_ms", "device", "app_version", "accel_sensor_name", "vibration_requested", "independent_replacement"):
        result[field + "_counts"] = dict(collections.Counter(canon(r.get(field)) for r in rows))
    for field in ("full_rms", "active_rms", "full_clipped_fraction", "active_pre_rms_db_proxy", "audio_available_after_request_s", "accel_event_rate_hz", "accel_max_gap_ms", "maximum_read_gap_ms", "pregravity_z_m_s2"):
        values = [num(r.get(field)) for r in rows]
        values = [v for v in values if v is not None]
        result[field] = {"count": len(values), "min": min(values), "median": float(np.median(values)), "max": max(values)} if values else {"count": 0}
    result["prefix_coverage"] = {kind: {str(sec): dict(collections.Counter(canon(r.get(f"{kind}_prefix_{sec:g}s_covered")) for r in rows)) for sec in PREFIXES} for kind in ("audio", "accel")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if platform.system() != "Linux": parser.error("Run research audits only on the authorized laboratory Linux host")
    root, output = args.data_root.resolve(strict=True), args.output.resolve()
    if not root.is_dir() or output == root or root in output.parents: parser.error("Output must be outside the original data directory")
    if args.workers < 1: parser.error("workers must be positive")
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() == ".zip" and p.is_file() and not p.is_symlink())
    if not paths: parser.error("No ZIP archives found")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    archives, rows = [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(audit_archive, path): path for path in paths}
        for future in concurrent.futures.as_completed(futures):
            item = future.result()
            current = item.pop("rows")
            item["summary"] = summarize(current)
            archives.append(item)
            rows.extend(current)
            print(f"{len(archives)}/{len(paths)} {Path(item['path']).name}: {len(current)} records, {item['summary']['records_with_errors']} record errors", flush=True)
    rows.sort(key=lambda r: (r["archive"], r["metadata_member"]))
    fields = sorted({key for row in rows for key in row})
    with (output / "signal_records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows: writer.writerow({k: canon(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    duplicates = {}
    for field in ("record_id", "audio_pcm_sha256", "record_files_sha256"):
        groups = collections.defaultdict(list)
        for row in rows:
            if row.get(field): groups[str(row[field])].append({"record_id": row.get("record_id"), "archive": row["archive"], "metadata_member": row["metadata_member"]})
        duplicates[field] = {key: group for key, group in groups.items() if len(group)>1}
    import numpy as np
    summary = {"host": socket.gethostname(), "python": sys.version, "numpy_version": np.__version__,
               "utc": dt.datetime.now(dt.timezone.utc).isoformat(), "data_root": str(root), "workers": args.workers,
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "elapsed_seconds": time.monotonic()-started, "diagnostic_thresholds": THRESHOLDS,
               "total": summarize(rows), "archives": sorted(archives, key=lambda a: a["path"]), "duplicate_groups": duplicates,
               "limits": ["Descriptive diagnostic flags; no automatic exclusion or model training", "Stationary batch repeats do not establish independent replacement", "Request anchor is software timing; physical vibration onset unverified", "Prefix coverage checks endpoint bracketing; internal sensor gaps are reported separately", "Active/pre RMS is a mixed signal/background proxy", "CRC validation covers primary record files; use verify_archives.py for every ZIP entry", "No audio fallback anchor when request frame estimate is unavailable"]}
    (output / "signal_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    if not rows: raise SystemExit("No record metadata found; inspect archive errors")
    print(f"Finished: {len(rows)} records; {output}", flush=True)


if __name__ == "__main__":
    main()

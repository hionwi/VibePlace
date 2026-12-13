#!/usr/bin/env python3
"""Read-only VibePlace audit. Run on the research Linux host, never on Windows.

Example:
  python3 audit_dataset.py --data-root ../vibeplace-data \
      --output results/vibeplace-audit

Requires Python >= 3.9 and numpy. ZIPs remain compressed; no extraction, data
modification, model fitting, or train/test assignment is performed. Central-
directory audio CRCs are compared across copies; full audio CRC verification
is limited to sampled ZIP records. Expanded duplicate audio is streamed for CRC.
"""

import argparse
import collections
import contextlib
import csv
import datetime as dt
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import socket
import stat
import sys
import time
import wave
import zipfile
import zlib
from zoneinfo import ZoneInfo

np = None  # Loaded only after the Linux execution guard in main().
JSON_LIMIT = 8 * 1024 * 1024
SIGNAL_LIMIT = 32 * 1024 * 1024
PREFIXES = (("0p5", 0.5), ("1", 1.0), ("2", 2.0), ("3", 3.0))
BANDS = (("0_250", 0, 250), ("250_500", 250, 500),
         ("500_1000", 500, 1000), ("1000_2000", 1000, 2000),
         ("2000_4000", 2000, 4000), ("4000_8000", 4000, 8000),
         ("8000_plus", 8000, math.inf))
RAW_LABELS = ("surface_id", "surface_name", "surface_kind", "session_label",
              "placement", "orientation_degrees", "screen_orientation",
              "phone_case", "notes", "placement_group_id", "collection_mode",
              "app_version", "timezone_id")


def progress(message):
    print(f"[{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}] {message}", flush=True)


def number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError, OverflowError):
        return None


def integer(value):
    value = number(value)
    return int(value) if value is not None and value.is_integer() else None


def boolean(value):
    if isinstance(value, bool):
        return value
    if value in ("true", "True", "1", 1):
        return True
    if value in ("false", "False", "0", 0):
        return False
    return None


def group(metadata, key):
    value = metadata.get(key)
    return value if isinstance(value, dict) else {}


def context_value(metadata, key, default=None):
    context = group(metadata, "context")
    return context[key] if key in context else metadata.get(key, default)


def text(value):
    return "" if value is None else str(value)


def canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json_bytes(raw):
    value = json.loads(raw.decode("utf-8-sig"), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
    if not isinstance(value, dict):
        raise ValueError("JSON root is not an object")
    return value


def safe_zip_name(info):
    path = PurePosixPath(info.filename)
    mode = info.external_attr >> 16
    return (not path.is_absolute() and ".." not in path.parts
            and "\\" not in info.filename and "\x00" not in info.filename
            and not stat.S_ISLNK(mode))


class Source:
    """One metadata occurrence and its sibling files, with an open ZIP handle."""
    def __init__(self, metadata_path=None, archive=None, zip_handle=None, info=None,
                 index=None, member_map=None):
        self.metadata_path = metadata_path
        self.archive = archive
        self.zip_handle = zip_handle
        self.info = info
        self.flags = []
        if archive is not None:
            parent = str(PurePosixPath(info.filename).parent)
            prefix = "" if parent == "." else parent + "/"
            self.members = {"metadata.json": info}
            for name in ("audio.wav", "accelerometer.csv"):
                options = member_map.get(prefix + name, [])
                self.members[name] = options[0] if options else None
                if len(options) > 1:
                    self.flags.append("ambiguous_zip_" + name.replace(".", "_"))
            self.location = f"{archive}!/{info.filename}#entry={index}"
            self.record_directory_name = PurePosixPath(info.filename).parent.name
        else:
            self.location = str(metadata_path)
            self.record_directory_name = metadata_path.parent.name

    def file_path(self, name):
        path = self.metadata_path.parent / name
        if path.is_symlink():
            raise ValueError("Symbolic-link member is excluded")
        return path

    def exists(self, name):
        if self.archive is not None:
            return self.members.get(name) is not None
        try:
            return self.file_path(name).is_file()
        except ValueError:
            return False

    def size(self, name):
        if not self.exists(name):
            return None
        return self.members[name].file_size if self.archive is not None else self.file_path(name).stat().st_size

    @contextlib.contextmanager
    def open(self, name):
        if not self.exists(name):
            raise FileNotFoundError(name)
        stream = self.zip_handle.open(self.members[name], "r") if self.archive is not None else self.file_path(name).open("rb")
        with stream:
            yield stream

    def read(self, name, limit):
        size = self.size(name)
        if size is None:
            raise FileNotFoundError(name)
        if size > limit:
            raise ValueError(f"{name} exceeds audit bound ({size} > {limit})")
        with self.open(name) as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit or len(raw) != size:
            raise ValueError(f"{name} length inconsistent")
        return raw

    def audio_crc(self, verify=False):
        if not self.exists("audio.wav"):
            return None
        if self.archive is not None and not verify:
            return self.members["audio.wav"].CRC
        value = 0
        with self.open("audio.wav") as stream:
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                value = zlib.crc32(block, value)
        return value & 0xFFFFFFFF


def discover(root, stack, issues):
    sources, claims, archives = [], [], []
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        for name in list(dirs):
            path = Path(directory) / name
            if path.is_symlink() or name.startswith(".pending-"):
                dirs.remove(name)
                issues.append({"kind": "excluded_symlink_or_pending_directory", "source": str(path)})
        for name in sorted(files):
            path = Path(directory) / name
            if path.is_symlink():
                issues.append({"kind": "excluded_symlink_file", "source": str(path)})
                continue
            if name.endswith((".zip.pending", ".part")):
                issues.append({"kind": "unpublished_archive", "source": str(path)})
            if name == "metadata.json":
                sources.append(Source(metadata_path=path))
            if name == "batch.json" or (Path(directory).name == "batches" and name.startswith("batch_") and name.endswith(".json")):
                try:
                    if path.stat().st_size > JSON_LIMIT:
                        raise ValueError("Oversized batch metadata")
                    claims.append({"source": str(path), "metadata": read_json_bytes(path.read_bytes())})
                except Exception as error:
                    issues.append({"kind": "batch_metadata_error", "source": str(path), "detail": str(error)})
            if path.suffix.lower() != ".zip":
                continue
            progress(f"Index ZIP {path.name}")
            archive_row = {"path": str(path), "raw_archive_name": name, "bytes": path.stat().st_size}
            archives.append(archive_row)
            try:
                archive = stack.enter_context(zipfile.ZipFile(path, "r"))
                members = collections.defaultdict(list)
                infos = archive.infolist()
                for info in infos:
                    if not safe_zip_name(info):
                        issues.append({"kind": "unsafe_zip_member_excluded", "source": str(path), "member": info.filename})
                    elif not info.is_dir():
                        members[info.filename].append(info)
                for member, entries in members.items():
                    if len(entries) > 1:
                        issues.append({"kind": "duplicate_zip_member_name", "source": str(path),
                                       "member": member, "crc32_values": [f"{entry.CRC:08x}" for entry in entries]})
                found = 0
                for index, info in enumerate(infos):
                    if not safe_zip_name(info) or info.is_dir():
                        continue
                    parts = PurePosixPath(info.filename).parts
                    if any(part.startswith(".pending-") for part in parts):
                        continue
                    if parts[-1] == "metadata.json":
                        sources.append(Source(archive=path, zip_handle=archive, info=info,
                                              index=index, member_map=members))
                        found += 1
                    elif parts[-1] in ("batch.json", "dataset_manifest.json"):
                        try:
                            if info.file_size > JSON_LIMIT:
                                raise ValueError("Oversized archive metadata")
                            value = read_json_bytes(archive.read(info))
                            claims.append({"source": f"{path}!/{info.filename}", "archive": str(path),
                                           "metadata": value, "is_manifest": parts[-1] == "dataset_manifest.json"})
                        except Exception as error:
                            issues.append({"kind": "archive_metadata_error", "source": str(path),
                                           "member": info.filename, "detail": str(error)})
                archive_row["metadata_occurrences"] = found
                archive_row["central_directory_entries"] = len(infos)
            except Exception as error:
                archive_row["error"] = str(error)
                issues.append({"kind": "unreadable_zip", "source": str(path), "detail": str(error)})
    return sources, claims, archives


def record_date(metadata, row, flags):
    wall = number(group(metadata, "timing").get("capture_start_wall_time_ms"))
    try:
        if wall is not None:
            instant = dt.datetime.fromtimestamp(wall / 1000, dt.timezone.utc)
            row["date_source"] = "capture_start_wall_time_ms"
        else:
            instant = dt.datetime.fromisoformat(text(metadata.get("saved_at_utc")).replace("Z", "+00:00"))
            if instant.tzinfo is None:
                raise ValueError("Timestamp lacks timezone")
            row["date_source"] = "saved_at_utc"
        row["date_utc"] = instant.astimezone(dt.timezone.utc).date().isoformat()
        timezone = text(context_value(metadata, "timezone_id"))
        if not timezone:
            timezone = "UTC"
            flags.append("timezone_missing_using_utc")
        row["date_local"] = instant.astimezone(ZoneInfo(timezone)).date().isoformat()
    except (ValueError, OverflowError, OSError, KeyError) as error:
        flags.append("date_unavailable")
        row["date_error"] = str(error)


def inspect_source(source):
    raw = source.read("metadata.json", JSON_LIMIT)
    metadata = read_json_bytes(raw)
    semantic = dict(metadata)
    semantic.pop("recordDirectory", None)
    flags = list(source.flags)
    row = {key: context_value(metadata, key) for key in RAW_LABELS}
    row.update({"record_id": text(metadata.get("record_id")), "source": source.location,
                "source_archive": str(source.archive) if source.archive else "",
                "raw_archive_name": source.archive.name if source.archive else "",
                "status": metadata.get("status"), "is_test": boolean(context_value(metadata, "is_test")),
                "saved_at_utc": metadata.get("saved_at_utc"),
                "batch_id": text(context_value(metadata, "batch_id")),
                "sample_index": integer(context_value(metadata, "sample_index")),
                "batch_target_count": integer(context_value(metadata, "batch_target_count")),
                "metadata_crc32": f"{zlib.crc32(raw) & 0xFFFFFFFF:08x}",
                "metadata_semantic_sha256": canonical_hash(semantic), "sampled": False})
    if not row["record_id"]:
        flags.append("missing_record_id")
    elif row["record_id"] != source.record_directory_name:
        flags.append("record_directory_id_mismatch")
    if row["status"] != "complete":
        flags.append("status_not_complete")
    if row["is_test"] is None:
        flags.append("is_test_missing_or_invalid")
    if row["is_test"] is True:
        flags.append("test_record")
    if not row["surface_id"]:
        flags.append("missing_surface_id")
    for key in RAW_LABELS + ("batch_id", "sample_index", "is_test"):
        context = group(metadata, "context")
        if key in context and key in metadata and metadata[key] != context[key]:
            flags.append("context_top_level_conflict:" + key)
    record_date(metadata, row, flags)
    for name in ("audio.wav", "accelerometer.csv"):
        row[name.replace(".", "_") + "_bytes"] = source.size(name)
        if not source.exists(name):
            flags.append("missing_" + name)
    audio, quality, timing = (group(metadata, key) for key in ("audio", "quality", "timing"))
    acceleration, vibration = group(metadata, "accelerometer"), group(metadata, "vibration")
    row.update({"audio_source": audio.get("source"), "metadata_sample_rate_hz": audio.get("sample_rate_hz"),
                "metadata_audio_frames": audio.get("frames"), "metadata_audio_duration_ms": audio.get("duration_ms"),
                "rms_normalized_metadata": quality.get("rms_normalized"),
                "clipped_fraction_metadata": quality.get("clipped_fraction"),
                "maximum_read_gap_ms": timing.get("maximum_read_gap_ms"),
                "excitation_request_frame_estimate": timing.get("excitation_request_frame_estimate"),
                "vibration_requested": boolean(vibration.get("requested")),
                "requested_duration_ms": vibration.get("requested_duration_ms"),
                "accel_requested_rate_hz": acceleration.get("requested_rate_hz"),
                "accel_observed_mean_hz_metadata": acceleration.get("observed_mean_hz"),
                "accel_event_count_metadata": acceleration.get("event_count"),
                "wav_header_valid": False, "audio_crc_verification": "not_read"})
    for key in ("low_level_warning", "clipping_warning", "read_stall_warning", "capture_silencing_detected"):
        if boolean(quality.get(key)) is True:
            flags.append(key)
    rms, clipping = number(quality.get("rms_normalized")), number(quality.get("clipped_fraction"))
    if rms is not None and rms < 0.0001:
        flags.append("metadata_rms_below_1e-4")
    if clipping is not None and clipping > 0:
        flags.append("metadata_clipped_samples_present")
    if number(acceleration.get("dropped_events")) not in (None, 0):
        flags.append("accelerometer_dropped_events")
    if number(acceleration.get("nonmonotonic_event_timestamps")) not in (None, 0):
        flags.append("accelerometer_nonmonotonic_metadata")
    if source.exists("audio.wav"):
        crc = source.audio_crc()
        row["audio_crc32"] = f"{crc:08x}" if crc is not None else None
        row["audio_crc_verification"] = "zip_central_directory_only" if source.archive else "streamed_expanded_file"
        try:
            with source.open("audio.wav") as stream, wave.open(stream, "rb") as wav:
                row.update({"wav_sample_rate_hz": wav.getframerate(), "wav_channels": wav.getnchannels(),
                            "wav_sample_width_bytes": wav.getsampwidth(), "wav_frames": wav.getnframes(),
                            "wav_compression": wav.getcomptype(), "wav_header_valid": True})
            if row["wav_compression"] != "NONE" or row["wav_sample_width_bytes"] != 2 or row["wav_channels"] != 1:
                flags.append("unexpected_wav_format")
            for wave_key, meta_key in (("wav_sample_rate_hz", "sample_rate_hz"), ("wav_frames", "frames"), ("wav_channels", "channels")):
                expected = integer(audio.get(meta_key))
                if expected is None:
                    flags.append("missing_audio_metadata:" + meta_key)
                elif row[wave_key] != expected:
                    flags.append("wav_metadata_mismatch:" + meta_key)
            duration = 1000 * row["wav_frames"] / row["wav_sample_rate_hz"]
            row["wav_duration_ms"] = duration
            if number(audio.get("duration_ms")) is not None and abs(duration - float(audio["duration_ms"])) > 1:
                flags.append("wav_metadata_mismatch:duration_ms")
            minimum_bytes = row["wav_frames"] * row["wav_channels"] * row["wav_sample_width_bytes"]
            if minimum_bytes + 44 > source.size("audio.wav"):
                flags.append("wav_payload_truncated_by_file_size")
        except Exception as error:
            flags.append("wav_header_error")
            row["wav_header_error"] = str(error)
    return {"row": row, "metadata": metadata, "source": source, "flags": flags}


def deduplicate(occurrences, issues):
    grouped = collections.defaultdict(list)
    for item in occurrences:
        key = item["row"]["record_id"] or "missing-id:" + item["source"].location
        grouped[key].append(item)
    records, duplicates = [], []
    for key, copies in sorted(grouped.items()):
        copies.sort(key=lambda item: (item["row"]["status"] != "complete",
                                     not item["row"]["wav_header_valid"], item["source"].location))
        chosen = copies[0]
        row = chosen["row"]
        row["audit_record_key"] = key
        row["occurrence_count"] = len(copies)
        row["all_sources"] = [item["source"].location for item in copies]
        row["raw_archive_names"] = sorted({item["source"].archive.name for item in copies if item["source"].archive})
        if len(copies) > 1:
            detail = {"record_id": key, "sources": row["all_sources"]}
            for field, label in (("metadata_crc32", "metadata_crc_mismatch"),
                                 ("metadata_semantic_sha256", "metadata_semantic_mismatch")):
                values = sorted({item["row"][field] for item in copies})
                detail[label] = len(values) > 1
                if len(values) > 1:
                    chosen["flags"].append("duplicate_" + label)
            signatures = {(item["row"].get("audio_wav_bytes"), item["row"].get("audio_crc32")) for item in copies}
            detail["audio_crc_or_size_mismatch"] = len(signatures) > 1
            detail["audio_signatures"] = [list(value) for value in sorted(signatures, key=str)]
            if len(signatures) > 1:
                chosen["flags"].append("duplicate_audio_crc_or_size_mismatch")
            chosen["flags"].append("duplicate_record_id")
            duplicates.append(detail)
        row["basic_candidate"] = (row["status"] == "complete" and row["is_test"] is False
                                  and row["wav_header_valid"] and bool(row["surface_id"])
                                  and chosen["source"].exists("accelerometer.csv")
                                  and not any(flag.startswith(("duplicate_audio_crc", "duplicate_metadata_semantic",
                                                              "wav_metadata_mismatch", "context_top_level_conflict",
                                                              "ambiguous_zip_", "wav_payload_truncated"))
                                              for flag in chosen["flags"]))
        row["batch_key"] = row["batch_id"] or "unbatched:" + "|".join(text(row.get(key)) for key in ("surface_id", "session_label", "date_local"))
        records.append(chosen)
    return records, duplicates


def sample_signal(item):
    row, metadata, source, flags = (item[key] for key in ("row", "metadata", "source", "flags"))
    row["sampled"] = True
    for name, _ in PREFIXES:
        row["prefix_" + name + "s_available"] = None
    try:
        raw = source.read("audio.wav", SIGNAL_LIMIT)  # Full read verifies ZIP CRC.
        row["audio_crc32"] = f"{zlib.crc32(raw) & 0xFFFFFFFF:08x}"
        row["audio_crc_verification"] = "full_sampled_payload"
        with wave.open(io.BytesIO(raw), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise ValueError("Signal audit requires mono PCM16 WAV")
            rate, frames = wav.getframerate(), wav.getnframes()
            payload = wav.readframes(frames)
        if len(payload) != frames * 2:
            raise ValueError("WAV payload shorter than declared frame count")
        signal = np.frombuffer(payload, dtype="<i2").astype(np.float64) / 32768.0
        row["sampled_full_rms"] = float(np.sqrt(np.mean(signal ** 2))) if signal.size else None
        row["sampled_full_clipped_fraction"] = float(np.mean(np.abs(signal) >= 32760 / 32768)) if signal.size else None
        start_estimate = number(group(metadata, "timing").get("excitation_request_frame_estimate"))
        duration_ms = number(group(metadata, "vibration").get("requested_duration_ms"))
        if start_estimate is None or not 0 <= start_estimate < frames:
            row["alignment_status"] = "missing_or_invalid_request_frame_estimate"
            flags.append("sampled_audio_unalignable")
        elif duration_ms is None or duration_ms <= 0:
            row["alignment_status"] = "missing_or_invalid_requested_duration"
            flags.append("sampled_duration_unavailable")
        else:
            start = int(round(start_estimate))
            row["alignment_status"] = "software_request_estimate_not_physical_onset"
            row["aligned_start_frame"] = start
            row["available_active_window_s"] = max(0.0, min(duration_ms / 1000, (frames - start) / rate))
            for name, seconds in PREFIXES:
                row["prefix_" + name + "s_available"] = (duration_ms >= seconds * 1000
                                                               and start + int(round(seconds * rate)) <= frames)
            end = min(frames, start + int(round(duration_ms * rate / 1000)))
            active, before = signal[start:end], signal[:start]
            row["pre_window_s"] = before.size / rate
            row["active_window_s"] = active.size / rate
            pre_rms = float(np.sqrt(np.mean(before ** 2))) if before.size else None
            active_rms = float(np.sqrt(np.mean(active ** 2))) if active.size else None
            row["pre_rms"], row["active_rms"] = pre_rms, active_rms
            if before.size >= 0.05 * rate and active.size >= 0.1 * rate and pre_rms > 0 and active_rms > 0:
                row["active_to_pre_rms_db_proxy"] = 20 * math.log10(active_rms / pre_rms)
            else:
                flags.append("rms_ratio_proxy_unavailable_or_short_window")
            if active.size >= 0.1 * rate:
                windowed = (active - np.mean(active)) * np.hanning(active.size)
                spectrum = np.abs(np.fft.rfft(windowed)) ** 2
                frequencies = np.fft.rfftfreq(active.size, d=1.0 / rate)
                total = float(np.sum(spectrum))
                for name, low, high in BANDS:
                    fraction = float(np.sum(spectrum[(frequencies >= low) & (frequencies < high)]) / total) if total > 0 and low < rate / 2 else None
                    row["active_energy_fraction_" + name + "_hz"] = fraction
            else:
                flags.append("active_spectrum_insufficient_samples")
            if row["vibration_requested"] is not True:
                flags.append("sampled_window_is_passive_or_unknown_excitation")
    except Exception as error:
        flags.append("sampled_audio_error")
        row["sampled_audio_error"] = str(error)
        row.setdefault("alignment_status", "audio_read_error")
    try:
        raw = source.read("accelerometer.csv", SIGNAL_LIMIT)
        parsed = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        times, values = [], []
        for event in parsed:
            times.append(int(event["event_boottime_ns"]))
            values.append([float(event[key]) for key in ("x_m_s2", "y_m_s2", "z_m_s2")])
        if len(times) < 2:
            raise ValueError("Fewer than two accelerometer events")
        xyz = np.asarray(values, dtype=np.float64)
        if not np.isfinite(xyz).all():
            raise ValueError("Non-finite acceleration values")
        timestamps = np.asarray(times, dtype=np.int64)
        intervals = np.diff(timestamps)
        mean = np.mean(xyz, axis=0)
        std = np.std(xyz, axis=0)
        row["accel_samples_read"] = len(times)
        row["accel_nonpositive_intervals_read"] = int(np.count_nonzero(intervals <= 0))
        row["accel_observed_mean_hz_read"] = (len(times) - 1) * 1e9 / int(timestamps[-1] - timestamps[0]) if timestamps[-1] > timestamps[0] else None
        row["accel_interval_min_ms_read"] = float(np.min(intervals)) / 1e6
        row["accel_interval_max_ms_read"] = float(np.max(intervals)) / 1e6
        row["accel_interval_median_ms_read"] = float(np.median(intervals)) / 1e6
        if row["accel_nonpositive_intervals_read"]:
            flags.append("accelerometer_nonmonotonic_read")
        for index, axis in enumerate("xyz"):
            row["accel_mean_" + axis + "_m_s2"] = float(mean[index])
            row["accel_std_" + axis + "_m_s2"] = float(std[index])
            row["accel_min_" + axis + "_m_s2"] = float(np.min(xyz[:, index]))
            row["accel_max_" + axis + "_m_s2"] = float(np.max(xyz[:, index]))
        norm = float(np.linalg.norm(mean))
        row["accel_mean_vector_norm_m_s2"] = norm
        if not 7 <= norm <= 12 or float(np.linalg.norm(std)) > 4:
            pose = "unknown_dynamic_or_non_gravity"
        elif abs(float(mean[2])) / norm >= math.cos(math.radians(30)):
            pose = "face_up" if mean[2] > 0 else "face_down"
        else:
            pose = "tilted"
        row["accel_pose_candidate_inferred"] = pose
        row["accel_pose_is_inference"] = True
        declared = text(row.get("screen_orientation"))
        if pose in ("face_up", "face_down") and declared in ("face_up", "face_down") and pose != declared:
            flags.append("gravity_candidate_differs_from_declared_screen_orientation")
        count_metadata = integer(group(metadata, "accelerometer").get("event_count"))
        if count_metadata is not None and count_metadata != len(times):
            flags.append("accelerometer_metadata_event_count_mismatch")
    except Exception as error:
        flags.append("sampled_accelerometer_error")
        row["sampled_accelerometer_error"] = str(error)


def uniform_sample(items, maximum):
    ordered = sorted(items, key=lambda item: (item["row"]["sample_index"] if item["row"]["sample_index"] is not None else math.inf,
                                           text(item["row"].get("saved_at_utc")), item["row"]["audit_record_key"]))
    if len(ordered) <= maximum:
        return ordered
    positions = [index * (len(ordered) - 1) // (maximum - 1) for index in range(maximum)] if maximum > 1 else [len(ordered) // 2]
    return [ordered[index] for index in positions]


def counter_rows(rows, fields):
    counts = collections.Counter(tuple(text(row.get(key)) for key in fields) for row in rows)
    return [dict(zip(fields, key), count=count) for key, count in sorted(counts.items())]


def batch_time_gaps(rows):
    ordered = sorted(rows, key=lambda row: (row["sample_index"] if row["sample_index"] is not None else math.inf,
                                           row["record_id"]))
    parsed = []
    for row in ordered:
        try:
            instant = dt.datetime.fromisoformat(text(row.get("saved_at_utc")).replace("Z", "+00:00"))
            if instant.tzinfo is None:
                raise ValueError("Missing timezone")
            parsed.append(instant.timestamp())
        except (ValueError, OverflowError, OSError):
            parsed.append(None)
    intervals = [right - left for left, right in zip(parsed, parsed[1:]) if left is not None and right is not None]
    valid = [value for value in parsed if value is not None]
    return {"saved_time_valid_count": len(valid), "saved_time_missing_count": len(parsed) - len(valid),
            "saved_at_span_minutes": (max(valid) - min(valid)) / 60 if valid else None,
            "saved_at_max_adjacent_gap_s": max(intervals) if intervals else None,
            "saved_at_median_adjacent_gap_s": float(np.median(intervals)) if intervals else None,
            "saved_at_adjacent_gaps_over_30s": sum(value > 30 for value in intervals),
            "saved_at_nonpositive_adjacent_gaps": sum(value <= 0 for value in intervals)}


def build_batches(records, claims):
    grouped = collections.defaultdict(list)
    claim_map = collections.defaultdict(list)
    for claim in claims:
        batch_id = text(claim["metadata"].get("batch_id"))
        if batch_id:
            claim_map[batch_id].append(claim)
    for item in records:
        grouped[item["row"]["batch_key"]].append(item)
    batches = []
    for batch_key, items in sorted(grouped.items()):
        rows = [item["row"] for item in items]
        batch_id = rows[0]["batch_id"]
        targets = {integer(claim["metadata"].get("target_count")) for claim in claim_map[batch_id]}
        targets.update(integer(row.get("batch_target_count")) for row in rows)
        targets.discard(None)
        positive = [row["sample_index"] for row in rows if row["sample_index"] is not None and row["sample_index"] > 0]
        counts = collections.Counter(positive)
        target = next(iter(targets)) if len(targets) == 1 else None
        bound = target if target is not None and target >= 0 else max(positive, default=0)
        observed = set(positive)
        missing_count = max(0, bound - sum(1 for value in observed if 1 <= value <= bound))
        missing_examples = []
        if bound <= 1000000:
            for value in range(1, bound + 1):
                if value not in observed:
                    missing_examples.append(value)
                    if len(missing_examples) == 100:
                        break
        claimed_id_issues = []
        actual_ids = {row["record_id"] for row in rows}
        for claim in claim_map[batch_id]:
            ids = claim["metadata"].get("record_ids")
            if isinstance(ids, list):
                expected_ids = {text(value) for value in ids}
                if expected_ids != actual_ids:
                    claimed_id_issues.append({"source": claim["source"], "claimed_missing_locally": len(expected_ids - actual_ids),
                                              "local_not_in_claim": len(actual_ids - expected_ids)})
        result = {"batch_key": batch_key, "batch_id": batch_id, "unique_records": len(rows),
                  "complete_records": sum(row["status"] == "complete" for row in rows),
                  "test_records": sum(row["is_test"] is True for row in rows),
                  "basic_candidates": sum(row["basic_candidate"] for row in rows),
                  "target_counts_observed": sorted(targets), "target_count": target,
                  "target_conflict": len(targets) > 1, "sequence_bound_inferred_from_max": target is None,
                  "missing_or_invalid_sample_index": len(rows) - len(positive),
                  "duplicate_sample_indices": {str(key): value for key, value in sorted(counts.items()) if value > 1},
                  "missing_sequence_count": missing_count, "missing_sequence_first_100": missing_examples,
                  "out_of_range_sample_indices": sorted(value for value in observed if target is not None and value > target),
                  "record_id_claim_issues": claimed_id_issues,
                  "raw_archive_names": sorted({name for row in rows for name in row["raw_archive_names"]}),
                  "placement_group_ids": sorted({text(row["placement_group_id"]) for row in rows}),
                  "date_local_values": sorted({text(row.get("date_local")) for row in rows}),
                  "raw_label_groups": counter_rows(rows, RAW_LABELS[:10]),
                  "sampled_records": sum(row["sampled"] for row in rows)}
        result.update(batch_time_gaps(rows))
        for name, _ in PREFIXES:
            values = [row.get("prefix_" + name + "s_available") for row in rows if row["sampled"]]
            result["prefix_" + name + "s"] = {"available": sum(value is True for value in values),
                                                  "unavailable": sum(value is False for value in values),
                                                  "unknown": sum(value is None for value in values)}
        batches.append(result)
    return batches


def aggregate_numeric(rows, fields):
    result = {}
    for field in fields:
        values = [number(row.get(field)) for row in rows]
        values = [value for value in values if value is not None]
        result[field] = {"valid_count": len(values), "missing_count": len(rows) - len(values),
                         "min": min(values) if values else None, "median": float(np.median(values)) if values else None,
                         "max": max(values) if values else None}
    return result


def write_csv(path, rows):
    preferred = ["record_id", "batch_id", "batch_key", "sample_index", "surface_id", "surface_name",
                 "session_label", "placement", "orientation_degrees", "screen_orientation", "notes",
                 "placement_group_id", "date_local", "status", "is_test", "basic_candidate", "flags"]
    keys = set().union(*(row.keys() for row in rows)) if rows else set()
    fields = [key for key in preferred if key in keys] + sorted(keys - set(preferred))
    if not fields:
        fields = ["record_id"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def markdown_table(rows, fields, maximum=30):
    def cell(value):
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        return text(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    lines += ["| " + " | ".join(cell(row.get(field)) for field in fields) + " |" for row in rows[:maximum]]
    if len(rows) > maximum:
        lines.append(f"\n仅显示前 {maximum} 项；完整结果见 summary.json / CSV。")
    return "\n".join(lines)


def write_report(path, summary, environment):
    counts = summary["counts"]
    lines = ["# VibePlace 原始数据审计", "", f"运行主机：`{environment['hostname']}`；UTC：{environment['started_at_utc']}。",
             f"数据目录：`{environment['data_root']}`。脚本只读原始数据，ZIP 全程未解压。", "",
             f"发现 {counts['metadata_occurrences']} 个可读元数据条目，按 record_id 去重后 {counts['unique_records']} 条；"
             f"其中 complete 且非测试记录 {counts['complete_non_test_records']} 条，基础结构候选 {counts['basic_candidates']} 条。",
             f"发现 {counts['duplicate_record_ids']} 个重复 ID；审计异常事件 {counts['inventory_issues']} 项。"
             "基础结构候选仅表示最低结构检查结果，其他质量标记仍需逐项审查。", "", "## 表面、标签与来源", "",
             f"非测试完整记录的非空 surface_id 数：{counts['distinct_surface_ids']}。"
             "真实表面数量需结合本轮文件名、操作者记录与独立标签映射确认。",
             "文件名、session、placement、notes、screen_orientation 等原始标签均保留，文件名不会被自动替换为真实姿态。"
             "如果全部采集沿用同一默认表面标签，应使用经过用户确认的独立标签映射按 raw_archive_name 联接；metadata 的一个类别不能代表真实表面数量。", "",
             markdown_table(summary["archive_inventory"], ["raw_archive_name", "metadata_occurrences", "unique_record_ids", "surface_names", "batch_ids"]), "",
             "文件名中的表面、正反面与横竖方向保留为独立标签来源；旧批次的修正仅在来源指纹一致时复用。", "",
             markdown_table(summary["surface_pose_label_groups"], ["surface_id", "surface_name", "screen_orientation", "orientation_degrees", "placement", "count"]),
             "", "## 批次序号与日期", "",
             markdown_table(summary["batches"], ["batch_id", "unique_records", "target_count", "missing_or_invalid_sample_index",
                                                 "duplicate_sample_indices", "missing_sequence_count", "sampled_records"]), "",
             markdown_table(summary["batches"], ["batch_id", "saved_at_span_minutes", "saved_at_max_adjacent_gap_s", "saved_at_adjacent_gaps_over_30s"]),
             "相邻间隔按 sample_index 顺序计算；大间隔可提示暂停或中断，系统时间调整也会影响此指标。", "",
             markdown_table(summary["date_placement_groups"], ["date_local", "surface_id", "placement_group_id", "count"]),
             "", "## 抽样音频与加速度", "",
             f"按每批 sample_index / 时间 / ID 排序，确定性均匀抽取最多 {summary['sampling']['maximum_per_batch']} 条非测试完整记录；"
             f"实际抽样 {counts['sampled_records']} 条。每批少于上限时使用全部可用条目，详情见 summary.json。",
             "前缀从有效 excitation_request_frame_estimate 对齐；估计缺失时记为 unknown，未用文件开头或软件读取边界替代。"
             "该估计对应软件请求时刻，机械起振时间仍需信号复核。", "",
             markdown_table(summary["prefix_availability"], ["seconds", "available", "unavailable", "unknown", "sampled_total"]), "",
             markdown_table([dict(metric=key, **value) for key, value in summary["sampled_numeric"].items()], ["metric", "valid_count", "missing_count", "min", "median", "max"]), "",
             "active_to_pre_rms_db_proxy = 20 log10(active RMS / pre RMS)。它描述激励窗口与前滚的幅度比，"
             "包含背景和激励混合响应，不能直接解释为分离后的真实信噪比。分频能量使用去均值、Hann 窗的一段式频谱并归一化；超出 Nyquist 的频段为空值。", "",
             "加速度候选姿态由原始三轴均值推断：均值模长 7–12 m/s²、轴波动范数 ≤4 m/s²，"
             "且 |mean(z)| / ||mean|| ≥ cos(30°) 时，z 为正标 face_up 候选、为负标 face_down 候选；"
             "其余有效重力情况标 tilted，动态或重力证据不足标 unknown。此启发式仅供标签审查，"
             "无法从重力判断平面内水平/竖直方向，也不替换用户原始标签。", "",
             markdown_table(summary["sampled_pose_candidates"], ["surface_name", "raw_archive_name", "accel_pose_candidate_inferred", "count"]),
             "", "## 质量与完整性边界", "",
             markdown_table([{"flag": key, "records": value} for key, value in summary["flag_counts"].items()], ["flag", "records"], 60), "",
             "所有可读记录检查元数据与 WAV 头。ZIP 元数据读取验证 CRC；未抽样音频只检查 central directory 声明的 CRC、文件大小和 WAV 头，"
             "全载荷 CRC 验证限于抽样记录。展开音频用流式 CRC 参与去重比较。相同 CRC 只提供重复内容线索，不等同加密完整性证明。",
             "元数据 CRC 不同可能只是格式差异；另行报告规范化 JSON SHA-256 是否不同。重复的同 ID 元数据/音频冲突会保留来源并标记，"
             "选用副本的顺序固定，不会静默把冲突当作独立新样本。", "",
             "采样不足、缺文件、无法对齐、解析失败和未测量字段保留为空或明确标记，不能视为通过检查。"
             "完整异常列表与重复详情见 summary.json；全部逐条指标见 records.csv。", "",
             "## 后续数据划分约束", "",
             "同一 placement_group_id / 同一次接触批次，以及任一原始录音派生的所有 0.5/1/2/3 秒前缀，必须留在同一划分。"
             "按独立摆放、日期及研究任务所需的陌生表面隔离训练、验证和测试；禁止随机逐记录拆分同一静止批次。",
             "本次仅审计，没有训练模型、分配数据划分或验证识别准确率。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    global np
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output directory outside the original data tree")
    parser.add_argument("--samples-per-batch", type=int, default=20, choices=range(1, 21), metavar="1..20")
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Research audits must run on the authorized Linux research host; execution on this OS is disabled.")
    import numpy as numpy_module
    np = numpy_module
    root = args.data_root.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    if not root.is_dir():
        parser.error("--data-root must be a directory")
    if output == root or root in output.parents:
        parser.error("--output must be outside --data-root so original data remains read-only")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    environment = {"started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "hostname": socket.gethostname(),
                   "platform": platform.platform(), "uname": list(platform.uname()), "python": sys.version,
                   "python_executable": sys.executable, "numpy_version": np.__version__, "cpu_count": os.cpu_count(),
                   "data_root": str(root), "output": str(output), "command_arguments": vars(args).copy(),
                   "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "read_only_original_data": True, "samples_per_batch": args.samples_per_batch}
    environment["command_arguments"] = {key: str(value) if isinstance(value, Path) else value for key, value in environment["command_arguments"].items()}
    environment["installed_package_versions"] = {}
    for package in ("numpy", "pandas", "matplotlib", "torch", "tensorflow"):
        try:
            environment["installed_package_versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            environment["installed_package_versions"][package] = None
    write_json(output / "environment.json", environment)
    issues = []
    with contextlib.ExitStack() as stack:
        sources, claims, archives = discover(root, stack, issues)
        progress(f"Inspect {len(sources)} metadata occurrences; {len(archives)} ZIP containers")
        occurrences = []
        for index, source in enumerate(sources, 1):
            try:
                occurrences.append(inspect_source(source))
            except Exception as error:
                issues.append({"kind": "record_metadata_or_io_error", "source": source.location, "detail": str(error)})
            if index % 250 == 0 or index == len(sources):
                progress(f"Metadata/WAV headers {index}/{len(sources)}")
        records, duplicates = deduplicate(occurrences, issues)
        by_batch = collections.defaultdict(list)
        for item in records:
            if item["row"]["status"] == "complete" and item["row"]["is_test"] is False:
                by_batch[item["row"]["batch_key"]].append(item)
        sampling = {"maximum_per_batch": args.samples_per_batch, "selection": "uniform deterministic rank by sample_index, saved_at_utc, record_id",
                    "eligible": "canonical complete records explicitly is_test=false", "groups": []}
        for index, (key, candidates) in enumerate(sorted(by_batch.items()), 1):
            selected = uniform_sample(candidates, args.samples_per_batch)
            sampling["groups"].append({"batch_key": key, "eligible_records": len(candidates), "sampled_count": len(selected),
                                       "below_requested_sample_count": len(candidates) < args.samples_per_batch,
                                       "selected_record_ids": [item["row"]["record_id"] for item in selected]})
            progress(f"Signal sample batch {index}/{len(by_batch)}: {key}, {len(selected)} records")
            for item in selected:
                sample_signal(item)
        for item in records:
            item["row"]["flags"] = sorted(set(item["flags"]))
        rows = [item["row"] for item in records]
        batches = build_batches(records, claims)
        for archive in archives:
            found = [item["row"] for item in occurrences if str(item["source"].archive or "") == archive["path"]]
            archive["unique_record_ids"] = len({row["record_id"] for row in found if row["record_id"]})
            archive["surface_names"] = sorted({text(row["surface_name"]) for row in found})
            archive["batch_ids"] = sorted({row["batch_id"] for row in found})
            archive["raw_context_label_groups"] = counter_rows(found, ("surface_id", "surface_name", "session_label", "placement", "orientation_degrees", "screen_orientation", "notes"))
        research_rows = [row for row in rows if row["status"] == "complete" and row["is_test"] is False]
        sampled_rows = [row for row in rows if row["sampled"]]
        flags = collections.Counter(flag for row in rows for flag in row["flags"])
        numeric = ["pre_rms", "active_rms", "active_to_pre_rms_db_proxy", "accel_observed_mean_hz_read",
                   "accel_mean_x_m_s2", "accel_mean_y_m_s2", "accel_mean_z_m_s2"]
        numeric += ["active_energy_fraction_" + name + "_hz" for name, _, _ in BANDS]
        prefix_summary = []
        for name, seconds in PREFIXES:
            values = [row.get("prefix_" + name + "s_available") for row in sampled_rows]
            prefix_summary.append({"seconds": seconds, "sampled_total": len(values),
                                   "available": sum(value is True for value in values),
                                   "unavailable": sum(value is False for value in values),
                                   "unknown": sum(value is None for value in values)})
        summary = {"counts": {"metadata_sources_discovered": len(sources), "metadata_occurrences": len(occurrences),
                              "unique_records": len(rows), "complete_non_test_records": len(research_rows),
                              "basic_candidates": sum(row["basic_candidate"] for row in rows),
                              "duplicate_record_ids": len(duplicates), "extra_duplicate_occurrences": sum(len(value["sources"]) - 1 for value in duplicates),
                              "sampled_records": len(sampled_rows), "distinct_surface_ids": len({text(row["surface_id"]) for row in research_rows if row["surface_id"]}),
                              "inventory_issues": len(issues)},
                   "expected_surface_count": None, "archive_inventory": archives, "batches": batches,
                   "duplicates": duplicates, "inventory_issues": issues, "sampling": sampling,
                   "flag_counts": dict(sorted(flags.items(), key=lambda pair: (-pair[1], pair[0]))),
                   "surface_pose_label_groups": counter_rows(research_rows, ("surface_id", "surface_name", "screen_orientation", "orientation_degrees", "placement")),
                   "raw_context_label_groups": counter_rows(research_rows, ("surface_id", "surface_name", "session_label", "placement", "orientation_degrees", "screen_orientation", "notes")),
                   "date_placement_groups": counter_rows(research_rows, ("date_local", "surface_id", "placement_group_id")),
                   "sampled_pose_candidates": counter_rows(sampled_rows, ("surface_name", "raw_archive_name", "accel_pose_candidate_inferred")),
                   "prefix_availability": prefix_summary, "sampled_numeric": aggregate_numeric(sampled_rows, numeric),
                   "limits": ["No model training or random per-record split", "Audio CRCs for unsampled ZIPs come from central directory; payload not fully verified",
                              "Gravity pose is an inference and cannot identify in-plane rotation", "Request frame estimate is not measured physical vibration onset",
                              "RMS ratio is a signal-plus-background proxy, not isolated true SNR", "Quality flags are descriptive and are not automatic research exclusions"]}
        write_csv(output / "records.csv", rows)
        write_csv(output / "batches.csv", batches)
        write_json(output / "summary.json", summary)
        write_report(output / "audit_report.md", summary, environment)
    environment["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    environment["elapsed_wall_seconds"] = time.monotonic() - started
    write_json(output / "environment.json", environment)
    progress(f"Finished: {len(rows)} unique records; outputs in {output}")


if __name__ == "__main__":
    main()

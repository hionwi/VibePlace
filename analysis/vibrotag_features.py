#!/usr/bin/env python3
"""VibroTag-inspired signal morphology features, prepared on the Linux lab host.

This is an explicitly documented adaptation, not an exact paper reproduction.
No fitted transforms, labels, filenames, timestamps, or recording indexes enter
the numeric features. The existing feature cache supplies the already-audited
record universe and row order. All operations use only the requested prefix.

Example:
  python3 vibrotag_features.py --data-root /path/to/zips \
    --features /path/to/features-v1 --output /path/to/morphology-v1 --workers 8
"""

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import socket
import sys
import time
import wave
import zipfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

RATE = 44100
WINDOW = 4800
PHASE_BINS = 64
CYCLE_TARGET = 100
VERSION = "vibeplace-vibrotag-inspired-v1"


def atomic_json(path, content):
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(pending, path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rms_envelope(x, size=15):
    # Right-aligned moving RMS. A prefix never reads beyond its own last sample.
    energy = np.concatenate(([0.0], np.cumsum(x * x)))
    return np.sqrt(np.maximum((energy[size:] - energy[:-size]) / size, 0.0))


def lowpass_prefix(x):
    """Ideal DFT lowpass within the available prefix (non-streaming transform)."""
    spectrum = np.fft.rfft(x)
    spectrum[np.fft.rfftfreq(len(x), 1.0 / RATE) > 5500.0] = 0.0
    return np.fft.irfft(spectrum, n=len(x))


def cycle_shape(x):
    """Extract local cycles and phase-resample before robust aggregation.

    Peak prominence is a *local* approximation: height minus the larger of the
    minima within one estimated period on either side. This and phase-resampling
    are explicit implementation choices where the paper lacks full code.
    """
    parts = [x[start:start + WINDOW] for start in range(0, len(x) - WINDOW + 1, WINDOW)]
    # Same deterministic permutation for every recording; no record-specific seed.
    order = np.random.default_rng(731).permutation(len(parts))
    patterns, periods, frequencies, ranges = [], [], [], []
    selected = []
    for index in order:
        segment = parts[int(index)]
        lower, upper = float(segment.min()), float(segment.max())
        span = upper - lower
        if span < 1e-12:
            continue
        segment = (segment - lower) / span
        spectrum = np.abs(np.fft.rfft((segment - segment.mean()) * np.hanning(WINDOW))) ** 2
        frequency = np.fft.rfftfreq(WINDOW, 1 / RATE)
        valid = (frequency >= 30) & (frequency <= 1500)
        candidates = np.flatnonzero(valid)
        peak_hz = float(frequency[candidates[np.argmax(spectrum[valid])]])
        nominal_period = RATE / peak_hz
        distance = max(2, int(math.floor(RATE / (peak_hz + 6.5))))
        radius = max(3, int(math.ceil(nominal_period)))
        peak_indices = np.flatnonzero((segment[1:-1] > segment[:-2]) & (segment[1:-1] >= segment[2:])) + 1
        prominent = []
        for peak in peak_indices:
            left = segment[max(0, peak - radius):peak + 1].min()
            right = segment[peak:min(WINDOW, peak + radius + 1)].min()
            if segment[peak] - max(left, right) >= 0.65:
                prominent.append(int(peak))
        if not prominent:
            continue
        prominent = np.asarray(prominent, dtype=np.int64)
        strengths = segment[prominent]
        prominent = prominent[strengths >= 0.5 * np.median(strengths)]
        # Greedy strength ordering gives an unambiguous distance suppression rule.
        accepted = []
        for peak in prominent[np.argsort(-segment[prominent], kind="stable")]:
            if all(abs(int(peak) - other) >= distance for other in accepted):
                accepted.append(int(peak))
        accepted.sort()
        for first, last in zip(accepted[:-1], accepted[1:]):
            # Avoid treating several missing cycles as one waveform; fixed constants.
            period = last - first
            if not 0.65 * nominal_period <= period <= 1.6 * nominal_period:
                continue
            wave = segment[first:last + 1]
            patterns.append(np.interp(np.linspace(0, period, PHASE_BINS), np.arange(period + 1), wave))
            periods.append(period / RATE)
            frequencies.append(peak_hz)
            ranges.append(span)
            selected.append(int(index))
        if len(patterns) >= CYCLE_TARGET:
            break
    if not patterns:
        return np.zeros(2 * PHASE_BINS + 12, dtype=np.float32)
    # Keep an exact cap, so noisy examples cannot gain more samples than clean ones.
    patterns = np.asarray(patterns[:CYCLE_TARGET])
    periods = np.asarray(periods[:CYCLE_TARGET])
    features = np.concatenate((
        np.median(patterns, axis=0),
        np.quantile(patterns, 0.75, axis=0) - np.quantile(patterns, 0.25, axis=0),
        [min(len(patterns), CYCLE_TARGET) / CYCLE_TARGET,
         len(set(selected[:CYCLE_TARGET])) / max(len(parts), 1),
         float(periods.mean()), float(periods.std()),
         *np.quantile(periods, [0.10, 0.50, 0.90]),
         float(np.median(frequencies[:CYCLE_TARGET])),
         float(np.std(frequencies[:CYCLE_TARGET])),
         float(np.log10(np.median(ranges[:CYCLE_TARGET]) + 1e-12)),
         float(np.median(np.std(patterns, axis=0))),
         float(np.median(np.ptp(patterns, axis=1)))],
    ))
    return features.astype(np.float32)


def normalized_acf(x):
    # Shape over 0.5-40 milliseconds; unbiased lag denominator before R(0) scale.
    x = x - x.mean()
    nfft = 1 << (2 * len(x) - 1).bit_length()
    spectrum = np.fft.rfft(x, nfft)
    lags = np.unique(np.rint(np.geomspace(22, 1764, 96)).astype(np.int64))
    # Geometric rounding has repeated small lags; interpolation retains exactly96.
    raw = np.fft.irfft(spectrum * spectrum.conj(), nfft)[:1765]
    raw /= np.arange(len(x), len(x) - 1765, -1)
    raw /= max(float(raw[0]), 1e-18)
    return np.interp(np.geomspace(22, 1764, 96), lags, raw[lags]).astype(np.float32)


def spectral_features(x):
    # Robust *relative* spectrum and cepstrum. Fixed bands fit nothing to the data.
    nfft, hop = 4096, 2048
    frames = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop]
    power = np.abs(np.fft.rfft(frames * np.hanning(nfft), axis=1)) ** 2
    median_power = np.median(power, axis=0)
    frequency = np.fft.rfftfreq(nfft, 1 / RATE)
    edges = np.geomspace(20.0, 5500.0, 97)
    bands = np.asarray([median_power[(frequency >= low) & (frequency < high)].sum()
                        for low, high in zip(edges[:-1], edges[1:])])
    relative = np.log10(bands / max(float(bands.sum()), 1e-20) + 1e-10)
    # Real cepstrum of median log spectrum, interpolate fixed0.1-20ms quefrencies.
    cepstrum = np.fft.irfft(np.log(median_power + max(float(median_power.max()), 1e-20) * 1e-10), nfft)
    cep = np.interp(np.geomspace(4.41, 882, 96), np.arange(len(cepstrum)), cepstrum)
    cep /= max(float(np.linalg.norm(cep)), 1e-12)
    return relative.astype(np.float32), cep.astype(np.float32)


BLOCK_SIZES = {
    "cycle_diff_rms": 140,
    "cycle_rms_diff": 140,
    "acf_diff_rms": 96,
    "acf_rms_diff": 96,
    "relative_spectrum": 96,
    "cepstrum": 96,
    "level": 4,
}


def feature_vector(x):
    filtered = lowpass_prefix(x)
    diff_rms = np.diff(rms_envelope(filtered))
    rms_diff = rms_envelope(np.diff(filtered))
    relative, cep = spectral_features(filtered)
    levels = np.asarray([np.log10(np.sqrt(np.mean(x * x)) + 1e-12),
                         np.log10(np.sqrt(np.mean(filtered * filtered)) + 1e-12),
                         np.log10(np.sqrt(np.mean(diff_rms * diff_rms)) + 1e-12),
                         np.log10(np.sqrt(np.mean(rms_diff * rms_diff)) + 1e-12)], dtype=np.float32)
    blocks = [cycle_shape(diff_rms), cycle_shape(rms_diff),
              normalized_acf(diff_rms), normalized_acf(rms_diff), relative, cep, levels]
    result = np.concatenate(blocks)
    if result.shape != (sum(BLOCK_SIZES.values()),) or not np.isfinite(result).all():
        raise RuntimeError("Invalid morphology feature shape or value")
    return result


def process_batch(task):
    path, rows, durations = task
    result = []
    with zipfile.ZipFile(path) as archive:
        for record in rows:
            record_id = record["record_id"]
            metadata = json.loads(archive.read(record_id + "/metadata.json"))
            if metadata.get("record_id") != record_id:
                raise ValueError("Unexpected metadata identity")
            with wave.open(io.BytesIO(archive.read(record_id + "/audio.wav")), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                    raise ValueError("Unexpected audio format")
                samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
            start = math.ceil(metadata["timing"]["excitation_request_frame_estimate"])
            if start != record["quality"]["audio"]["audio_start_frame_ceil"]:
                raise ValueError("Audio alignment differs from audited cache")
            features = []
            for duration in durations:
                count = int(round(duration * RATE))
                prefix = samples[start:start + count]
                if len(prefix) != count:
                    raise ValueError("Insufficient available prefix")
                features.append(feature_vector(prefix))
            result.append((record["row_index"], np.stack(features)))
    return Path(path).name, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--durations", default="3.0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-per-batch", type=int, default=0,
                        help="Smoke-check only: emit a documented deterministic subset, 0=all")
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Run numerical research on the authorized Linux laboratory host")
    durations = [float(value) for value in args.durations.split(",")]
    if any(value not in (0.5, 1.0, 2.0, 3.0) for value in durations):
        parser.error("Allowed prefixes: 0.5,1,2,3 seconds")
    output = args.output.resolve()
    root = args.data_root.resolve(strict=True)
    if output == root or root in output.parents:
        parser.error("Output must be outside raw data tree")
    if output.exists() and any(output.iterdir()):
        parser.error("Output must be empty; raw and prior experimental artifacts are preserved")
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.features / "manifest.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Audited feature cache is incomplete")
    records = json.loads((args.features / "records.json").read_text())
    if args.limit_per_batch:
        selected = []
        for group in sorted(set(record["group"] for record in records)):
            members = [record for record in records if record["group"] == group]
            indices = np.linspace(0, len(members) - 1, min(args.limit_per_batch, len(members)), dtype=int)
            selected.extend(members[index] for index in indices)
        records = selected
    source_rows = [record["row_index"] for record in records]
    for index, record in enumerate(records):
        record["source_row_index"] = record["row_index"]
        record["row_index"] = index
    tasks = []
    hashes = {}
    for name in sorted(set(record["raw_archive_name"] for record in records)):
        paths = list(root.rglob(name))
        if len(paths) != 1:
            raise ValueError("Archive path ambiguous or missing: " + name)
        hashes[name] = digest(paths[0])
        if hashes[name] != manifest["sourcehashes"][name]:
            raise ValueError("Raw archive changed since audited cache: " + name)
        tasks.append((str(paths[0]), [record for record in records if record["raw_archive_name"] == name], durations))
    started = time.monotonic()
    matrix = np.empty((len(records), len(durations), sum(BLOCK_SIZES.values())), dtype=np.float32)
    seen = set()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_batch, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            name, rows = future.result()
            for row, feature in rows:
                if row in seen:
                    raise ValueError("Duplicate output row")
                matrix[row] = feature
                seen.add(row)
            print(f"Completed {name}: {len(rows)} rows, total={len(seen)}/{len(records)}, elapsed={time.monotonic()-started:.1f}s", flush=True)
    if len(seen) != len(records):
        raise ValueError("Incomplete feature rows")
    np.save(output / "morphology.npy", matrix, allow_pickle=False)
    np.save(output / "y.npy", np.asarray([r["class_index"] for r in records], dtype=np.int64), allow_pickle=False)
    np.save(output / "group.npy", np.asarray([r["group"] for r in records], dtype=np.int64), allow_pickle=False)
    np.save(output / "source_row.npy", np.asarray(source_rows, dtype=np.int64), allow_pickle=False)
    atomic_json(output / "records.json", records)
    blocks, offset = {}, 0
    for name, count in BLOCK_SIZES.items():
        blocks[name] = {"start": offset, "stop": offset + count}
        offset += count
    atomic_json(output / "manifest.json", {
        "status": "complete", "version": VERSION,
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hostname": socket.gethostname(), "python": sys.version, "numpy": np.__version__,
        "elapsed_wall_seconds": time.monotonic() - started,
        "shape": list(matrix.shape), "prefix_seconds": durations, "blocks": blocks,
        "source_feature_cache": str(args.features.resolve()), "sourcehashes": hashes,
        "source_manifest_sha256": digest(args.features / "manifest.json"),
        "script_sha256": digest(Path(__file__)), "classes": manifest["classes"],
        "batches": manifest["batches"], "subset_limit_per_batch": args.limit_per_batch,
        "normalization": "None fitted. Fit training-only normalization in classifier.",
        "reference": "https://arxiv.org/html/2007.03874v2",
        "adaptation": [
            "Both first-difference(RMS(audio)) and RMS(first-difference(audio)) are retained as separately named blocks because the paper describes both orders.",
            "5500Hz ideal DFT cutoff uses only available prefix, with circular edge effects; transform is rerun at each requested prefix.",
            "4800-sample disjoint windows in fixed permuted order; PSD peak search restricted to30-1500Hz.",
            "Local prominence approximation.65, minimum distance floor(44100/(peakHz+6.5)), minimum strength.5 of median peak height.",
            "Cycles restricted to.65-1.6 nominal periods and interpolated to64 phase points before median/IQR.",
            "At most100 cycles; undersupply becomes a numeric quality feature; no recording silently excluded.",
            "Additional normalized ACF, relative spectrum, cepstrum and level are our exploratory extensions.",
            "No end-to-end phone latency has been measured. Metadata and batch names never enter feature_vector.",
        ],
    })
    print(f"Complete {output}, shape={matrix.shape}", flush=True)


if __name__ == "__main__":
    main()

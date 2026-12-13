"""Recompute motion bands on the original two-second examples, checking the legacy features."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import probe_baselines as dsp


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def archive_bands(job):
    archive_path, expected_digest, rows = job
    if digest(archive_path) != expected_digest:
        raise ValueError(f"Source archive hash mismatch: {archive_path.name}")
    # Integrating 1 Hz intervals once lets us form 2 Hz and 5 Hz bands by addition.
    # The old and new boundaries coincide at integer Hz. Sum power before taking a log.
    dsp.ACCEL_EDGES = np.arange(101, dtype=np.float64)
    legacy_checks = []
    fine_bands = []
    coarse_bands = []
    diagnostics = []
    with ZipFile(archive_path) as archive:
        for row in rows:
            rid = row["parent_record_id"]
            onset = int(row["accelerometer_start_boottime_ns_inclusive"])
            if int(row["accelerometer_end_boottime_ns_exclusive"]) - onset != 2_000_000_000:
                raise ValueError(f"Invalid time interval {rid}")
            metadata = json.loads(archive.read(rid + "/metadata.json"))
            if metadata["timing"]["excitation_request_boottime_ns"] != onset:
                raise ValueError(f"Start time mismatch {rid}")
            t, xyz = dsp.read_accelerometer(archive, rid + "/accelerometer.csv", onset)
            features, info = dsp.accel_features(t, xyz, 2.0)
            if len(features) != 116:
                raise ValueError("Expected 16 motion summaries and 100 spectral buckets")
            power = np.maximum(10.0 ** features[16:] - dsp.EPS, 0.0)
            if not np.isfinite(power).all() or power.sum() <= 0:
                raise ValueError(f"Invalid spectrum {rid}")
            band2 = power.reshape(50, 2).sum(axis=1)
            band5 = power.reshape(20, 5).sum(axis=1)
            fine = np.log10(band2 + dsp.EPS)
            fine_bands.append(fine)
            coarse_bands.append(np.log10(band5 + dsp.EPS))
            legacy_checks.append(np.concatenate((features[:16], fine[:20])))
            diagnostics.append((power[:40].sum() / power.sum(), power[95:100].sum() / power.sum(),
                                float(np.argmax(power)), info["observed_hz"]))
    idx = np.array([int(r["row_index"]) for r in rows])
    return idx, *(np.asarray(v, np.float32) for v in (legacy_checks, fine_bands, coarse_bands)), np.asarray(diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cache, dest = args.baseline_cache, args.output
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / "motion-bands.npz"
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((cache / "manifest.json").read_text())
    if manifest["records"] != 27999 or manifest["interval_seconds"] != [0, 2] or manifest["features"] != 108:
        raise ValueError("Unexpected source cache")
    for name, checksum in manifest["sha256"].items():
        if digest(cache / name) != checksum:
            raise ValueError(f"Cached data mismatch {name}")
    original = np.load(cache / "tabular.npy", allow_pickle=False)
    groups, labels, poses = [np.load(cache / (k + ".npy"), allow_pickle=False) for k in ("groups", "y", "pose")]
    collect = defaultdict(list)
    with (cache / "records.csv").open(newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if (idx, groups[idx], labels[idx], poses[idx]) != tuple(int(row[k]) for k in ("row_index", "group", "class_index", "pose")):
                raise ValueError("CSV order differs from the archived labels")
            collect[row["raw_archive_name"]].append(row)
    if len(collect) != 28:
        raise ValueError("Expected 28 complete placement groups")
    jobs = [(args.archives / a, manifest["source_zip_sha256"][a], rows) for a, rows in collect.items()]
    fine = np.empty((len(original), 50), np.float32)
    coarse = np.empty((len(original), 20), np.float32)
    diagnostics = np.empty((len(original), 4))
    seen = np.zeros(len(original), dtype=bool)
    maximum_error = 0.0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(archive_bands, job) for job in jobs]
        for task in as_completed(tasks):
            idx, legacy, values2, values5, obs = task.result()
            err = float(np.max(np.abs(legacy - original[idx, 72:])))
            if err > 1e-5 or seen[idx].any():
                raise ValueError(f"Legacy feature or row mismatch (error={err})")
            maximum_error = max(maximum_error, err)
            fine[idx], coarse[idx], diagnostics[idx], seen[idx] = values2, values5, obs, True
            print(f"Checked {seen.sum()}/{len(seen)} records", flush=True)
    if not seen.all():
        raise ValueError("Incomplete manifest")
    tmp = output.with_name("motion-bands.writing.npz")
    np.savez(tmp, fine=fine, coarse=coarse, diagnostics=diagnostics)
    tmp.replace(output)
    info = {"records":len(original), "groups":len(collect), "classes":manifest["classes"],
            "baseline_manifest_sha256":digest(cache / "manifest.json"), "band_file_sha256":digest(output),
            "max_abs_legacy_motion_error":maximum_error, "min_raw_event_rate_hz":float(np.min(diagnostics[:, 3])),
            "median_low_40_power_fraction":float(np.median(diagnostics[:,0])),
            "median_95_100_power_fraction":float(np.median(diagnostics[:,1])),
            "records_with_peak_1hz_band_start_95_or_higher":int((diagnostics[:,2]>=95).sum()),
            "grid_hz":200,"other_features_reused":88,"equal_count_bins":20,"equal_resolution_bins":50}
    (dest / "features.json").write_text(json.dumps(info, indent=2)+"\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()


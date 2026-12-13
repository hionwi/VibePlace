"""Extract one continuous, request-aligned two-second example per accepted original recording."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import socket

import numpy as np
import prepare_transformer_first_1500ms as raw
import prepare_training_data as io


ROOT = Path(os.environ.get("VP_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
CACHE = ROOT / "data/vibeplace/transformer-first-2s-20261127"
RUN = ROOT / "results/vibeplace/20261127-transformer-first-2s-v1"
INDEX_FIELDS = ("row_index", "parent_record_id", "raw_archive_name", "sample_index", "surface", "class_index",
                "group", "pose", "audio_start_frame", "audio_end_frame_exclusive",
                "accelerometer_start_boottime_ns_inclusive", "accelerometer_end_boottime_ns_exclusive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "vibeplace-data")
    parser.add_argument("--parent", type=Path, default=ROOT / "data/vibeplace/transformer-20261007")
    parser.add_argument("--output", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Specify a new feature-cache directory")
    args.output.mkdir(parents=True, exist_ok=True)
    parent, records, groups = raw.load_parent_cache(args.parent.resolve(), args.data_root.resolve(), np, io)
    n = len(records)
    x = np.full((n, 108), np.nan, dtype=np.float32)
    rows = [None] * n
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(raw.batch_task, (str(args.data_root), b, groups[b["batch_index"]]), 2.0)
                for b in parent["batches"]]
        for future in as_completed(jobs):
            group, values, entries = future.result()
            for v, row in zip(values, entries, strict=True):
                i = row["row_index"]
                if (rows[i] is not None or row["group"] != group or records[i]["record_id"] != row["parent_record_id"]
                        or row["audio_end_frame_exclusive"] - row["audio_start_frame"] != 88200
                        or row["accelerometer_end_boottime_ns_exclusive"] - row["accelerometer_start_boottime_ns_inclusive"] != 2_000_000_000):
                    raise ValueError("Misaligned or duplicate two-second prefix")
                x[i] = v
                rows[i] = {field: row[field] for field in INDEX_FIELDS}
    if not np.isfinite(x).all() or any(row is None for row in rows):
        raise ValueError("Incomplete prefix features")
    arrays = {"tabular": x, **{key: np.asarray([r[field] for r in rows], dtype=np.int64)
                               for key, field in (("y", "class_index"), ("groups", "group"), ("pose", "pose"))}}
    for name, data in arrays.items():
        np.save(args.output / (name + ".npy"), data, allow_pickle=False)
    with (args.output / "records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    files = [name + ".npy" for name in arrays] + ["records.csv"]
    io.atomic_json(args.output / "manifest.json", {
        "status": "complete", "host": socket.gethostname(), "input_root": str(args.data_root),
        "interval_seconds": [0, 2], "samples": 88200, "sample_rate": 44100, "features": 108,
        "input_raw_records": parent["input_record_count"], "records": n, "groups": len(groups),
        "classes": parent["classes"], "pose_order": parent["pose_order"], "exclusions": parent["exclusions"],
        "source_zip_sha256": parent["sourcehashes"], "parent_records_sha256": parent["records_sha256"],
        "sha256": {k: io.sha256_file(args.output / k) for k in files}})
    print(f"Prepared {n} two-second records from {len(groups)} placements", flush=True)


if __name__ == "__main__":
    main()

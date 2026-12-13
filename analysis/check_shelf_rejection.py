"""Bound unfamiliar-surface acceptance using identical archived first-second match features.

The older cache uses floor(onset + 1 s) rather than ceil(onset) + 44100 for its
last audio frame. That leaves all full FFT frames and the motion data unchanged,
but can change envelope features. Do not present the legacy model logits as an
exact phone replay. Count only conclusions that hold for *every* possible logit.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import calibrate_surface_rejection as cal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tabular", type=Path)
    p.add_argument("--local", type=Path, help="Optional user-confirmed local signature lists, keyed by class ID")
    args = p.parse_args()
    archive = cal.ROOT / "artifacts/analysis-20260929/baseline/feature_cache.npz"
    bank = json.loads((cal.ASSETS / "surface_support_1s.json").read_text(encoding="utf-8"))
    z = np.load(archive, allow_pickle=False)
    i, = np.flatnonzero(z["durations_seconds"] == 1)
    raw = np.concatenate((z["audio"][:, i], z["accel"][:, i]), axis=1).astype(np.float32)
    ids = z["record_id"].tolist()
    unknown = z["labels"][z["y"]] == "shelf"
    with (cal.RUN / "record_index.csv").open(encoding="utf-8") as f:
        modern = {row["parent_record_id"]: int(row["row_index"]) for row in csv.DictReader(f) if row["segment_index"] == "0"}
    if any(ids[k] in modern for k in np.flatnonzero(unknown)):
        raise ValueError("Shelf recordings overlap with training")
    overlap = [k for k in np.flatnonzero(~unknown) if ids[k] in modern]
    if not overlap:
        raise ValueError("No overlapping known recordings to verify compatibility")
    new = np.load(args.tabular, mmap_mode="r")[[modern[ids[k]] for k in overlap]]
    discrepancy = float(np.max(np.abs(raw[overlap][:, cal.COLUMNS] - new[:, cal.COLUMNS])))
    if discrepancy > 1e-5:
        raise ValueError(f"Historical fingerprint incompatible: max difference {discrepancy}")
    x = cal.fingerprint(raw[unknown])
    base_dist = cal.distances(x, bank)
    possible = (base_dist <= bank["max_distance"]).any(axis=1)
    if args.local:
        local = json.loads(args.local.read_text(encoding="utf-8"))
        for c, name in enumerate(cal.LABELS):
            samples = np.asarray(local.get(name, []))
            if len(samples) < 2:
                continue
            delta = np.abs((x[:, None, :] - samples) / bank["scale"])
            d = (delta[:, :, :32].mean(axis=2) + delta[:, :, 32:].mean(axis=2)) / 2
            possible |= np.partition(d, 1, axis=1)[:, 1] <= bank["local_max_distance"][c]
    result = {"surface": "shelf", "recordings": len(x), "placement_groups": len(np.unique(z["batch_index"][unknown])),
              "fingerprint_compatibility_records": len(overlap), "max_abs_feature_difference": discrepancy,
              "guaranteed_rejections": int((~possible).sum()), "upper_bound_possible_accepts": int(possible.sum()),
              "scope": "Necessary absolute support test only. Relative margins and local ambiguity checks can reject additional records."}
    print(json.dumps(result))
    cal.write_json(cal.REPORT / ("shelf_with_local.json" if args.local else "shelf.json"), result)


if __name__ == "__main__":
    main()

"""Assemble a seven-surface, face-up dataset with lossless raw files and two-second features."""
import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np

import prepare_training_data as files
import probe_baselines as dsp


ROOT = Path(os.environ.get("VP_ROOT", Path(__file__).resolve().parents[1])).expanduser().resolve()
OLD = ROOT.parent / "vibeplace-data"
DATA = ROOT.parent / "vibeplace-data-face-up"
CACHE = ROOT / "data/vibeplace/transformer-first-2s-20261127"
PARENT = ROOT / "data/vibeplace/transformer-20261007/manifest.json"
GUIDED = ROOT / "data/vibeplace/guided-intake-20261127/guided.zip"
MEMBERS = ("metadata.json", "audio.wav", "accelerometer.csv")
CLASSES = ["bed", "clothes", "computerIron", "desk", "plasticChair", "sofa", "stone"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def copy_raw(source, destination, rid, prefix=""):
    for suffix in MEMBERS:
        member = rid + "/" + suffix
        destination.writestr(prefix + member, source.read(member))


def face(t, xyz):
    before = xyz[(t >= -0.22) & (t < -0.02)]
    during = xyz[(t >= 0) & (t < 2)]
    if len(before) < 12 or len(during) < 8:
        return "unconfirmed", None
    before = np.median(before, axis=0)
    during = during.mean(axis=0)
    gravity = np.stack([before, during])
    magnitude = np.linalg.norm(gravity, axis=1)
    if np.all((magnitude >= 7.5) & (magnitude <= 12)):
        ratio = gravity[:, 2] / magnitude
        if np.all(ratio >= 0.85):
            return "face_up", before[2]
        if np.all(ratio <= -0.85):
            return "face_down", before[2]
    return "unconfirmed", before[2]


def features(z, rid, meta, t, xyz):
    a, hz = dsp.read_audio(z, rid + "/audio.wav")
    info = meta["audio"]
    check(hz == 44100 and info["sample_rate_hz"] == hz and info["frames"] == len(a)
          and info["channels"] == 1, "Inconsistent WAV header: " + rid)
    start = math.ceil(meta["timing"]["excitation_request_frame_estimate"])
    if start < 0 or start + 88200 > len(a):
        raise dsp.Excluded("audio_prefix_coverage")
    motion, _ = dsp.accel_features(t, xyz, 2.)
    x = np.r_[dsp.audio_features(a[start:start + 88200], hz), motion].astype(np.float32)
    check(x.shape == (108,) and np.isfinite(x).all(), "Invalid features: " + rid)
    return x, start


def process_surface(task):
    surface, dest, batches, guided_ids, reference, known_bad, old_root, guided, cache = task
    reference_x = np.load(cache / "tabular.npy", mmap_mode="r", allow_pickle=False)
    legacy = [(old_root / b["raw_archive_name"], b) for b in batches]
    sources = legacy + ([(guided, None)] if guided_ids else [])
    rows, vectors, audit, excluded = [], [], [], []
    max_delta = 0.
    with tempfile.TemporaryDirectory() as scratch:
        local_raw = Path(scratch) / (surface + ".zip")
        local_qc = Path(scratch) / (surface + "-qc.zip")
        with zipfile.ZipFile(local_raw, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as out, \
             zipfile.ZipFile(local_qc, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as qc:
            for source, batch in sources:
                counts = Counter()
                blob = source.read_bytes()
                digest = hashlib.sha256(blob).hexdigest()
                if batch:
                    check(digest == batch["sha256"], "Changed original archive: " + str(source))
                with zipfile.ZipFile(io.BytesIO(blob)) as z:
                    names = z.namelist()
                    check(len(names) == len(set(names)), "Duplicate source member: " + str(source))
                    if batch:
                        header = dsp.member_json(z, "dataset_manifest.json")
                        ids = sorted(item["record_id"] for item in header["records"])
                        check(len(set(ids)) == len(ids) == header["record_count"]
                              and header["batch_id"] == batch["batch_id"], "Invalid legacy manifest")
                    else:
                        ids = sorted(guided_ids)
                    for rid in ids:
                        meta = dsp.member_json(z, rid + "/metadata.json")
                        ctx, timing = meta["context"], meta["timing"]
                        check(meta["record_id"] == rid and meta["status"] == "complete"
                              and ctx.get("is_test") is False, "Unconfirmed source record: " + rid)
                        group = ctx["placement_group_id"]
                        if batch:
                            check(group == batch["placement_group_id"] and ctx["batch_id"] == batch["batch_id"],
                                  "Legacy placement group mismatch: " + rid)
                        else:
                            check(ctx["surface_name"] == surface and ctx["screen_orientation"] == "face_up"
                                  and ctx["contact_side"] == "back" and ctx["independent_replacement"] is True
                                  and ctx["automatic_repetition"] is False and ctx["collection_mode"] == "guided_face_up_2s",
                                  "Unexpected guided protocol: " + rid)
                        onset = timing["excitation_request_boottime_ns"]
                        t, xyz = dsp.read_accelerometer(z, rid + "/accelerometer.csv", onset)
                        orientation, gravity_z = face(t, xyz)
                        counts[orientation] += 1
                        if batch and orientation != "unconfirmed":
                            check(orientation == batch["screen_face"], "Gravity and audited pose disagree: " + rid)
                        if orientation != "face_up":
                            if not batch or orientation == "unconfirmed":
                                excluded.append(dict(record_id=rid, surface=surface, source=source.name,
                                                     reason="gravity_" + orientation, archived_in_quarantine=False))
                            continue
                        vib, quality = meta["vibration"], meta["quality"]
                        check(vib["requested"] is True and vib["requested_duration_ms"] == (3000 if batch else 2000),
                              "Unexpected excitation: " + rid)
                        reason = None
                        if quality.get("read_stall_warning"):
                            reason = "audio_read_stall"
                        elif quality.get("capture_silencing_detected"):
                            reason = "capture_silenced"
                        else:
                            try:
                                v, start = features(z, rid, meta, t, xyz)
                            except dsp.Excluded as e:
                                reason = e.reason
                        if reason:
                            if batch:
                                check(known_bad.get(rid) == reason, "Unexpected legacy exclusion: " + rid)
                            excluded.append(dict(record_id=rid, surface=surface, source=source.name,
                                                 reason=reason, archived_in_quarantine=True))
                            copy_raw(z, qc, rid)
                            counts["quarantine"] += 1
                            continue
                        if batch:
                            row = reference[rid]
                            check(row["surface"] == surface and row["raw_archive_name"] == source.name
                                  and int(row["audio_start_frame"]) == start, "Incorrect reference identity: " + rid)
                            delta = float(np.abs(v - reference_x[int(row["row_index"])]).max())
                            check(delta <= 1e-5, "Recomputed features differ from old two-second extraction: " + rid)
                            max_delta = max(max_delta, delta)
                        copy_raw(z, out, rid)
                        counts["accepted"] += 1
                        vectors.append(v)
                        rows.append(dict(record_id=rid, surface=surface, placement_id=group,
                                         source="legacy" if batch else "guided", source_archive=source.name,
                                         batch_id=ctx.get("batch_id", ""), saved_at_utc=meta["saved_at_utc"],
                                         local_date=ctx.get("collection_local_date", ""), screen_face="face_up",
                                         contact_side="phone_back", orientation_provenance=batch["inplane_orientation"] if batch else "",
                                         gravity_z_before_m_s2=round(float(gravity_z), 5), requested_ms=vib["requested_duration_ms"],
                                         audio_start_frame=start, audio_end_frame_exclusive=start + 88200,
                                         excitation_boottime_ns=onset))
                    audit.append(dict(source=source.name, surface=surface, sha256=digest,
                                      examined=len(ids), **dict(counts)))
                del blob
        shutil.copyfile(local_raw, dest / "raw" / local_raw.name)
        if any(r["archived_in_quarantine"] for r in excluded):
            shutil.copyfile(local_qc, dest / "quarantine" / local_qc.name)
    print(f"{surface}: {len(rows)} records, {len(set(r['placement_id'] for r in rows))} placements", flush=True)
    return rows, np.stack(vectors), audit, excluded, max_delta


def assign_folds(rows):
    # Alternate which legacy orientation is held out across classes. Each fixed placement is indivisible.
    groups = {}
    for c, surface in enumerate(CLASSES):
        subset = [r for r in rows if r["surface"] == surface]
        old = sorted({(r["orientation_provenance"], r["placement_id"]) for r in subset if r["source"] == "legacy"})
        check(len(old) == 2 and {d for d, _ in old} == {"horizontal", "vertical"}, "Missing legacy placement")
        for i, (_, g) in enumerate(old):
            groups[g] = (c + i) % 2
        # Single collection day: keep adjacent new placements together in either early or late blocks.
        by_time = sorted((r["saved_at_utc"], r["placement_id"]) for r in subset if r["source"] == "guided")
        check(len({g for _, g in by_time}) == len(by_time), "Guided repeats require a grouped split")
        for i, (_, g) in enumerate(by_time):
            check(g not in groups, "Duplicate placement across sources")
            groups[g] = int(i >= (len(by_time) + 1) // 2)
    group_index = {g: i for i, g in enumerate(sorted(groups))}
    for i, row in enumerate(rows):
        row.update(row_index=i, class_index=CLASSES.index(row["surface"]), group_index=group_index[row["placement_id"]],
                   fold=groups[row["placement_id"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("output", DATA), ("old-root", OLD), ("cache", CACHE), ("parent", PARENT), ("guided", GUIDED)):
        parser.add_argument("--" + name, type=Path, default=default)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check(not args.output.exists(), "Dataset destination already exists")
    with tempfile.TemporaryDirectory(prefix="." + args.output.name + "-", dir=args.output.parent) as staging:
        build(args, Path(staging))


def build(args, temp):
    for sub in ("raw", "quarantine", "features"):
        (temp / sub).mkdir()
    parent = json.loads(args.parent.read_text())
    old = json.loads((args.cache / "manifest.json").read_text())
    check(old["classes"] == parent["classes"] == CLASSES and old["interval_seconds"] == [0, 2], "Unexpected schema")
    for file in ("tabular.npy", "records.csv"):
        check(files.sha256_file(args.cache / file) == old["sha256"][file], "Old cache mismatch: " + file)
    with (args.cache / "records.csv").open() as f:
        lookup = defaultdict(dict)
        for r in csv.DictReader(f):
            lookup[r["surface"]][r["parent_record_id"]] = r
    new_ids = defaultdict(list)
    with zipfile.ZipFile(args.guided) as z:
        for path in z.namelist():
            if path.endswith("/metadata.json"):
                m = dsp.member_json(z, path)
                check(m["surface_name"] in CLASSES, "Unknown guided surface: " + m["surface_name"])
                new_ids[m["surface_name"]].append(m["record_id"])
    check(bool(new_ids), "No guided recordings supplied")
    known_bad = {r["record_id"]: r["reason"] for r in old["exclusions"]}
    tasks = [(s, temp, [b for b in parent["batches"] if b["surface"] == s], new_ids[s], lookup[s], known_bad,
              args.old_root, args.guided, args.cache) for s in CLASSES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(process_surface, tasks))
    rows = [r for group, *_ in results for r in group]
    check(len({r["record_id"] for r in rows}) == len(rows), "Repeated recording identity")
    assign_folds(rows)
    x = np.concatenate([result[1] for result in results])
    np.save(temp / "features/tabular.npy", x, allow_pickle=False)
    csv_write(temp / "index.csv", rows)
    audit = [r for result in results for r in result[2]]
    exclusions = [r for result in results for r in result[3]]
    files.atomic_json(temp / "audit.json", {"archives": audit, "excluded": exclusions})
    artifacts = sorted(p for p in temp.rglob("*") if p.is_file())
    counts = {s: dict(Counter(r["source"] for r in rows if r["surface"] == s)) for s in CLASSES}
    manifest = {"version": 1, "classes": CLASSES, "labels": "surface only", "screen_face": "face_up",
                "contact": "phone_back", "audio_hz": 44100, "input_seconds": [0, 2], "features": 108,
                "feature_version": dsp.FEATURE_VERSION, "records": len(rows), "placements": len({r["placement_id"] for r in rows}),
                "counts": counts, "gravity_audit": "median pre-excitation [-.22,-.02) s and average during [0,2) s: both 7.5-12 m/s2, z/norm >= .85",
                "max_abs_legacy_feature_difference": max(result[4] for result in results),
                "original_directory": str(args.old_root), "guided_input_sha256": files.sha256_file(args.guided),
                "archived_members": list(MEMBERS), "raw_layout": "raw/<surface>.zip: <record_id>/<member>",
                "folds": "Two disjoint placement folds. Each surface contributes one legacy placement to each fold; guided placements form early and late chronological blocks per surface.",
                "sha256": {str(p.relative_to(temp)): files.sha256_file(p) for p in artifacts}}
    files.atomic_json(temp / "manifest.json", manifest)
    check(not args.output.exists(), "Destination appeared while building")
    temp.rename(args.output)
    print(f"Published {len(rows)} rows in {args.output}", flush=True)


if __name__ == "__main__":
    main()

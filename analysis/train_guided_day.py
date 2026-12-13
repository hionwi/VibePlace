"""Train a fresh 2-second surface model from formal independent placements on one local date."""
import argparse
import csv
import datetime as dt
import hashlib
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torch.nn.functional as F

import probe_baselines as dsp
import train_surface_transformer as base
from prepare_face_up_dataset import MEMBERS, check, copy_raw, csv_write, face, features
from surface_transformer import SurfaceTransformer, preset_config
from train_face_up_transformer import score
from train_surface_transformer_first_1500ms import fit_normalization
from verify_surface_2s import export_model


FOLDS, EPOCHS, BATCH_SIZE, SEED = 4, 32, 8, 20261127
RATE, WEIGHT_DECAY, SMOOTHING = 0.0007, 0.01, 0.05


def make_dataset(source, output, day):
    digest = base.digest(source)
    if output.exists():
        manifest = base.read_json(output / "manifest.json")
        check(manifest["source_sha256"] == digest and manifest["local_date"] == day, "Dataset already differs")
        for name, expected in manifest["sha256"].items():
            check(base.digest(output / name) == expected, "Damaged dataset file: " + name)
        return manifest
    rows, vectors, rejected = [], [], []
    with tempfile.TemporaryDirectory(prefix="." + output.name + "-", dir=output.parent) as tmp:
        stage = Path(tmp)
        with zipfile.ZipFile(source) as src, zipfile.ZipFile(stage / "recordings.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=2) as raw:
            names = src.namelist()
            check(len(names) == len(set(names)), "Duplicate archive member")
            for name in sorted(n for n in names if n.endswith("/metadata.json")):
                m = dsp.member_json(src, name)
                rid, ctx, timing = m["record_id"], m["context"], m["timing"]
                check(name == rid + "/metadata.json" and "/" not in rid, "Invalid record path")
                saved = dt.datetime.fromisoformat(m["saved_at_utc"].replace("Z", "+00:00"))
                local = saved.astimezone(ZoneInfo("America/New_York")).date().isoformat()
                if local != day or ctx.get("is_test") is not False or ctx.get("collection_mode") != "guided_face_up_2s":
                    rejected.append({"record_id": rid, "reason": "outside_date_or_collection_protocol"})
                    continue
                check(m["status"] == "complete" and ctx.get("collection_local_date") == local
                      and ctx["timezone_id"] == "America/New_York" and ctx["surface_kind"] == "registered"
                      and ctx.get("independent_replacement") is True and ctx.get("automatic_repetition") is False
                      and ctx.get("screen_orientation") == "face_up" and ctx.get("contact_side") == "back"
                      and m["vibration"]["requested"] is True and m["vibration"]["requested_duration_ms"] == 2000,
                      "Unexpected measurement conditions: " + rid)
                t, xyz = dsp.read_accelerometer(src, rid + "/accelerometer.csv", timing["excitation_request_boottime_ns"])
                orientation, gravity = face(t, xyz)
                q = m["quality"]
                if orientation != "face_up" or q.get("capture_silencing_detected") or q.get("read_stall_warning"):
                    rejected.append({"record_id": rid, "reason": "gravity_or_capture_quality"})
                    continue
                try:
                    vector, start = features(src, rid, m, t, xyz)
                except dsp.Excluded as error:
                    rejected.append({"record_id": rid, "reason": error.reason})
                    continue
                rows.append(dict(row_index=len(rows), record_id=rid, placement_id=ctx["placement_group_id"],
                                 surface=ctx["surface_name"], saved_at_utc=m["saved_at_utc"], local_date=local,
                                 audio_start_frame=start, audio_end_frame_exclusive=start + 88200,
                                 gravity_z_before_m_s2=round(float(gravity), 5),
                                 audio_sha256=hashlib.sha256(src.read(rid + "/audio.wav")).hexdigest()))
                vectors.append(vector)
                copy_raw(src, raw, rid)
        check(bool(rows), "No eligible recordings on this date")
        for key in ("record_id", "placement_id", "audio_sha256"):
            check(len({r[key] for r in rows}) == len(rows), "Repeated " + key + " in the daily dataset")
        classes = sorted({r["surface"] for r in rows})
        check(len(classes) >= 2, "Classification needs multiple surfaces")
        for c, label in enumerate(classes):
            subset = sorted((r for r in rows if r["surface"] == label), key=lambda r: r["saved_at_utc"])
            for rank, r in enumerate(subset):
                r.update(class_index=c, chrono_half=int(rank >= (len(subset) + 1) // 2),
                         fold=min(FOLDS - 1, rank * FOLDS // len(subset)))
        csv_write(stage / "index.csv", rows)
        np.save(stage / "features.npy", np.stack(vectors), allow_pickle=False)
        with zipfile.ZipFile(stage / "recordings.zip") as raw:
            check(raw.testzip() is None and set(raw.namelist()) == {r["record_id"] + "/" + m for r in rows for m in MEMBERS},
                  "Daily archive integrity check failed")
        manifest = {"local_date": day, "timezone": "America/New_York", "classes": classes,
                    "counts": dict(Counter(r["surface"] for r in rows)), "records": len(rows), "placements": len(rows),
                    "screen_face": "face_up", "contact_side": "phone_back", "interval_seconds": [0, 2],
                    "input_features": 108, "source_archive": str(source), "source_sha256": digest, "excluded": rejected,
                    "sha256": {f: base.digest(stage / f) for f in ("index.csv", "features.npy", "recordings.zip")}}
        base.write_json(stage / "manifest.json", manifest)
        stage.rename(output)
    return manifest


def fit(directory, data, rows, classes, train, test, device, signature, *, save_checkpoint=False):
    train_set = {rows[i]["placement_id"] for i in train}
    test_set = {rows[i]["placement_id"] for i in test}
    check(train_set.isdisjoint(test_set), "Placement leakage")
    directory.mkdir(exist_ok=True)
    if base.verify_marker(directory, "COMPLETED.json", signature):
        saved = base.read_json(directory / "fit.json")
        check(saved["train_placements"] == sorted(train_set) and saved["test_placements"] == sorted(test_set), "Split mismatch")
        return np.load(directory / "test_logits.npy", allow_pickle=False)
    base.seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    cfg = preset_config("ft64", num_classes=len(classes))
    net = SurfaceTransformer(cfg).to(device)
    norm = fit_normalization(data, train)
    x = torch.from_numpy(np.clip((data["tabular"] - norm["tabular_mean"]) / norm["tabular_std"], -8, 8)).to(device)
    y = torch.from_numpy(data["y"]).to(device)
    counts = np.bincount(data["y"][train], minlength=len(classes))
    check((counts > 0).all(), "Training split lacks a class")
    weights = torch.tensor(len(train) / (len(classes) * counts), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=WEIGHT_DECAY)
    losses = []
    net.train()
    for _ in range(EPOCHS):
        epoch_loss = 0.
        for batch in base.chunks(rng.permutation(train), BATCH_SIZE):
            ids = torch.as_tensor(batch, device=device)
            opt.zero_grad(set_to_none=True)
            loss = (F.cross_entropy(net(tabular=x[ids]), y[ids], reduction="none", label_smoothing=SMOOTHING)
                    * weights[y[ids]]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            epoch_loss += loss.item() * len(batch)
        losses.append(epoch_loss / len(train))
    net.eval()
    with torch.inference_mode():
        logits = (net(tabular=x[torch.as_tensor(test, device=device)]).cpu().numpy()
                  if len(test) else np.empty((0, len(classes)), np.float32))
    check(np.isfinite(logits).all(), "Nonfinite model output")
    saved_files = ["fit.json", "test_logits.npy"]
    if save_checkpoint or not len(test):
        base.save_torch(directory / "model.pt", {"model_config": cfg, "state_dict": net.state_dict(), "classes": classes,
                        "normalization": {k: torch.from_numpy(v) for k, v in norm.items()}, "seed": SEED, "epochs": EPOCHS,
                        "interval_seconds": [0, 2], "train_placements": sorted(train_set), "signature": signature})
        saved_files.append("model.pt")
    np.save(directory / "test_logits.npy", logits, allow_pickle=False)
    base.write_json(directory / "fit.json", {"train_placements": sorted(train_set), "test_placements": sorted(test_set),
                    "training_loss": losses, "seed": SEED, "epochs": EPOCHS, "initialization": "from scratch"})
    base.marker(directory, "COMPLETED.json", signature, saved_files)
    print(f"{directory.name}: {len(train)} training, {len(test)} held out", flush=True)
    return logits


def fit_fixed_holdout(run, data, rows, classes, device, signature, count):
    """Reserve the latest placements per surface before fitting the sole deployment model."""
    held = np.zeros(len(rows), dtype=bool)
    for label in classes:
        indices = sorted((i for i, r in enumerate(rows) if r["surface"] == label),
                         key=lambda i: rows[i]["saved_at_utc"])
        check(len(indices) > count, f"{label} needs more than {count} placements")
        check(rows[indices[-count - 1]]["saved_at_utc"] < rows[indices[-count]]["saved_at_utc"],
              "Ambiguous chronological split for " + label)
        held[indices[-count:]] = True
    train, test = np.flatnonzero(~held), np.flatnonzero(held)
    csv_write(run / "split.csv", [dict(record_id=r["record_id"], placement_id=r["placement_id"],
              surface=r["surface"], saved_at_utc=r["saved_at_utc"], split="test" if held[i] else "train")
              for i, r in enumerate(rows)])
    logits = fit(run / "deployment", data, rows, classes, train, test, device, signature, save_checkpoint=True)
    pred = logits.argmax(axis=1)
    stats = score(data["y"][test], pred, test, classes)
    stats["class_order"] = classes
    stats["train_per_surface"] = dict(Counter(rows[i]["surface"] for i in train))
    base.write_json(run / "metrics.json", stats)
    csv_write(run / "test_predictions.csv", [dict(record_id=rows[i]["record_id"], placement_id=rows[i]["placement_id"],
              surface=rows[i]["surface"], prediction=classes[p], correct=classes[p] == rows[i]["surface"])
              for i, p in zip(test, pred, strict=True)])
    return train


def fit_blocked_splits(run_dir, data, rows, classes, device, signature):
    y = data["y"]
    ids = np.arange(len(y))
    half, fold = (np.array([int(r[k]) for r in rows]) for k in ("chrono_half", "fold"))
    early, late = ids[half == 0], ids[half == 1]
    for c in range(len(classes)):
        check(np.count_nonzero(y == c) >= FOLDS, "Too few placements for blocked evaluation: " + classes[c])
        check(max(rows[i]["saved_at_utc"] for i in early if y[i] == c) < min(rows[i]["saved_at_utc"] for i in late if y[i] == c),
              "Chronological holdout overlaps")
    def run(name, training, testing):
        return fit(run_dir / name, data, rows, classes, training, testing, device, signature)
    later = run("later_half", early, late).argmax(1)
    oof = np.full(len(y), -1, dtype=int)
    for f in range(FOLDS):
        mask = fold == f
        oof[mask] = run(f"fold_{f}", ids[~mask], ids[mask]).argmax(1)
    check((oof >= 0).all(), "Missing held-out predictions")
    stats = {"later_half": score(y[late], later, late, classes), "blocked_oof": score(y, oof, ids, classes)}
    base.write_json(run_dir / "metrics.json", stats)
    field = {i: classes[p] for i, p in zip(late, later, strict=True)}
    csv_write(run_dir / "test_predictions.csv", [dict(record_id=r["record_id"], placement_id=r["placement_id"],
              surface=r["surface"], saved_at_utc=r["saved_at_utc"], fold=r["fold"], out_of_fold=classes[oof[i]],
              later_half=field.get(i, "")) for i, r in enumerate(rows)])
    run("deployment", ids, np.array([], dtype=int))
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--date", required=True, type=dt.date.fromisoformat)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--test-per-class", type=int, help="Reserve exactly this many latest placements per surface")
    args = parser.parse_args()
    if args.test_per_class is not None and args.test_per_class < 1:
        parser.error("--test-per-class must be positive")
    manifest = make_dataset(args.archive, args.dataset, args.date.isoformat())
    classes = manifest["classes"]
    with (args.dataset / "index.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    x = np.load(args.dataset / "features.npy", allow_pickle=False)
    y = np.array([int(r["class_index"]) for r in rows], dtype=np.int64)
    check(x.shape == (len(rows), 108) and [int(r["row_index"]) for r in rows] == list(range(len(rows)))
          and all(r["surface"] == classes[y[i]] and r["local_date"] == args.date.isoformat() for i,r in enumerate(rows)),
          "Feature/index mismatch")
    data = {"tabular": x, "y": y}
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.run.mkdir(parents=True, exist_ok=True)
    config = {"dataset": str(args.dataset), "dataset_sha256": base.digest(args.dataset / "manifest.json"),
              "local_date": manifest["local_date"], "classes": classes, "architecture": preset_config("ft64", num_classes=len(classes)),
              "learned_parameters": SurfaceTransformer(preset_config("ft64", num_classes=len(classes))).learned_parameter_count(),
              "source_sha256": base.digest(Path(__file__)), "seed": SEED, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
              "learning_rate": RATE, "weight_decay": WEIGHT_DECAY, "label_smoothing": SMOOTHING,
              "normalization": "Per-feature mean and std fitted only on training placements for each fit",
              "initialization": "Fresh random initialization for each fit; no external weights or learned preprocessing",
              "splits": "Train on first half per surface, test later half; separately four contiguous within-surface folds",
              "selection": "Fixed training schedule before tests, one use of each training recording per epoch",
              "device": str(device), "torch": str(torch.__version__)}
    if args.test_per_class is not None:
        config.update(test_per_class=args.test_per_class,
                      splits="Reserve the latest placements per surface for testing and train the deployed model on all earlier placements")
    if (args.run / "run.json").exists():
        check(base.read_json(args.run / "run.json") == config, "Run already exists with a different configuration")
    base.write_json(args.run / "run.json", config)
    signature = base.digest(args.run / "run.json")
    if args.test_per_class is None:
        training = fit_blocked_splits(args.run, data, rows, classes, device, signature)
    else:
        training = fit_fixed_holdout(args.run, data, rows, classes, device, signature, args.test_per_class)
    cp = torch.load(args.run / "deployment/model.pt", weights_only=True, map_location="cpu")
    check(set(cp["train_placements"]) == {rows[i]["placement_id"] for i in training}, "Incorrect deployment training set")
    package = export_model(args.run, data, cp, f"vibeplace_guided_{args.date:%Y%m%d}_2s_fp32.onnx")
    files = ["metrics.json", "test_predictions.csv", "deployment/model.pt", "mobile/model_package.json", "mobile/" + package["model"]]
    if args.test_per_class is not None:
        files.append("split.csv")
    base.marker(args.run, "COMPLETED.json", signature, files)
    print("Daily training and ONNX verification complete.", flush=True)


if __name__ == "__main__":
    main()

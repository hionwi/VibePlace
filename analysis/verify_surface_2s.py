"""Verify group separation, compare matched parent recordings and export the 2 s deployment model."""
import argparse
import csv
import math
from pathlib import Path
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

import probe_baselines as dsp
import train_surface_transformer as base
from export_surface_transformer_first_1500ms import NormalizedModel
from prepare_surface_2s import CACHE, RUN
from surface_transformer import SurfaceTransformer


def raw_checks(cache, data):
    with (cache / "records.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len({r["parent_record_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source measurement")
    manifest = base.read_json(cache / "manifest.json")
    tested, max_error = 0, 0.0
    for g in range(28):
        idx = np.flatnonzero(data["groups"] == g)
        with zipfile.ZipFile(Path(manifest["input_root"]) / rows[idx[0]]["raw_archive_name"]) as archive:
            for i in (idx[0], idx[len(idx)//2], idx[-1]):
                row = rows[i]
                record = row["parent_record_id"]
                meta = dsp.member_json(archive, record + "/metadata.json")
                timing = meta["timing"]
                onset = timing["excitation_request_boottime_ns"]
                start = math.ceil(timing["excitation_request_frame_estimate"])
                end = start + 88200
                if (int(row["audio_start_frame"]) != start or int(row["audio_end_frame_exclusive"]) != end
                        or int(row["accelerometer_start_boottime_ns_inclusive"]) != onset
                        or int(row["accelerometer_end_boottime_ns_exclusive"]) != onset + 2_000_000_000):
                    raise ValueError("Raw prefix boundary mismatch")
                audio, hz = dsp.read_audio(archive, record + "/audio.wav")
                t, xyz = dsp.read_accelerometer(archive, record + "/accelerometer.csv", onset)
                motion, _ = dsp.accel_features(t, xyz, 2.)
                vector = np.r_[dsp.audio_features(audio[start:end], hz), motion].astype(np.float32)
                max_error = max(max_error, float(np.abs(vector - data["tabular"][i]).max()))
                tested += 1
    if max_error > 1e-6:
        raise ValueError("Raw feature check failed")
    return rows, {"checks": tested, "max_abs_feature_error": max_error}


def comparable_predictions(path, data):
    with np.load(path / "oof_predictions.npz", allow_pickle=False) as z:
        select = z["segment_index"] == 0 if "segment_index" in z else np.ones(len(z["y"]), dtype=bool)
        idx = z["parent_index"] if "parent_index" in z else z["indices"]
        order = np.flatnonzero(select)[np.argsort(idx[select])]
        if not np.array_equal(idx[order], np.arange(len(data["y"]))):
            raise ValueError("Parent index mismatch in " + path.name)
        for k in ("y", "pose", "groups"):
            if not np.array_equal(z[k][order], data[k]):
                raise ValueError("Unmatched parent grouping: " + path.name)
        return z["logits"][order]


def verify_fit(run, data):
    epochs = []
    for hold in range(4):
        fold = run / f"outer_{hold}"
        inner_epochs = []
        for inner in (p for p in range(4) if p != hold):
            f = base.read_json(fold / f"inner_{inner}/fit.json")
            expected = set(np.flatnonzero(~np.isin(np.arange(28) % 4, [hold, inner])).tolist())
            if set(f["train_groups"]) != expected or set(f["validation_groups"]) != set(range(inner, 28, 4)):
                raise ValueError("Leaking inner group")
            inner_epochs.append(f["selected_epoch"])
        epochs += inner_epochs
        cp = torch.load(fold / "refit/model.pt", map_location="cpu", weights_only=True)
        ids = data["pose"] != hold
        if set(cp["train_groups"]) != set(data["groups"][ids].tolist()) or cp["epochs"] != math.ceil(np.median(inner_epochs)):
            raise ValueError("Leaking outer group or inconsistent refit")
        values = data["tabular"][ids].astype(np.float64)
        norm = cp["normalization"]
        np.testing.assert_allclose(norm["tabular_mean"].numpy(), values.mean(0), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(norm["tabular_std"].numpy(), np.maximum(values.std(0), 1e-6), atol=1e-6, rtol=1e-6)
    cp = torch.load(run / "deployment/model.pt", map_location="cpu", weights_only=True)
    if cp["epochs"] != math.ceil(np.median(epochs)) or set(cp["train_groups"]) != set(range(28)):
        raise ValueError("Invalid deployment selection")
    return cp


def export_model(run, data, cp, filename="vibeplace_transformer_first_2s_fp32.onnx"):
    directory = run / "mobile"
    directory.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    net = SurfaceTransformer(cp["model_config"])
    net.load_state_dict(cp["state_dict"])
    wrapped = NormalizedModel(net, {k: v.numpy() for k, v in cp["normalization"].items()}).eval()
    target = directory / filename
    x = data["tabular"]
    torch.onnx.export(wrapped, (torch.from_numpy(x[:1]),), str(target), input_names=["tabular"], output_names=["logits"],
                      dynamic_axes={"tabular": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False, external_data=False)
    onnx.checker.check_model(onnx.load(str(target)), full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    inference = ort.InferenceSession(str(target), options, providers=["CPUExecutionProvider"])
    agree, max_error = 0, 0.0
    with torch.inference_mode():
        for s in range(0, len(x), 128):
            batch = x[s:s+128]
            expected = wrapped(torch.from_numpy(batch)).numpy()
            actual, = inference.run(["logits"], {"tabular": batch})
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
            agree += int((actual.argmax(1) == expected.argmax(1)).sum())
            max_error = max(max_error, float(np.abs(actual - expected).max()))
    if agree != len(x):
        raise ValueError("A predicted class changed during export")
    package = {"model": target.name, "sha256": base.digest(target), "interval_seconds": [0, 2], "audio_samples": 88200,
               "input": "raw 108 float32 DSP features; normalization and clipping embedded", "classes": cp["classes"],
               "checkpoint_sha256": base.digest(run / "deployment/model.pt"),
               "parity_rows": len(x), "argmax_agreement": agree, "max_abs_logit_error": max_error}
    base.write_json(directory / "model_package.json", package)
    return package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    run, cache = args.run, args.cache
    result = base.read_json(run / "run.json")
    if not base.verify_marker(run, "COMPLETED.json", result["signature"]):
        raise ValueError("Training is incomplete")
    data = {k: np.load(cache / (k + ".npy"), allow_pickle=False) for k in ("tabular", "y", "groups", "pose")}
    rows, checks = raw_checks(cache, data)
    cp = verify_fit(run, data)
    mixed = run.parent / "20261007-transformer-1s-v1"
    priors = {"first_1s": run.parent / "20261007-transformer-first-second-v2",
              "phone_1s_first_window": mixed,
              "first_1.5s": run.parent / "20261007-transformer-first-1500ms-v1",
              "first_2s": run, "full_3s": mixed / "control_3s"}
    reference_ids = [r["parent_record_id"] for r in rows]
    for old in (priors["first_1s"], priors["first_1.5s"], mixed):
        with (old / "record_index.csv").open(encoding="utf-8") as stream:
            source_ids = [r["parent_record_id"] for r in csv.DictReader(stream) if r["segment_index"] == "0"]
        if source_ids != reference_ids:
            raise ValueError("Parent recording identities differ from " + old.name)
    if base.read_json(mixed / "control_3s/run.json")["cache_hashes"]["records.json"] != base.read_json(cache / "manifest.json")["parent_records_sha256"]:
        raise ValueError("Three-second control parent identity mismatch")
    comparisons = {}
    for label, path in priors.items():
        logits = comparable_predictions(path, data)
        stats = base.metrics(data["y"], logits, data["groups"])
        comparisons[label] = {"group_accuracy": stats["group_balanced_accuracy"], "macro_f1": stats["macro_f1"],
                              "desk_confusion": stats["confusion_matrix"][3], "records": len(logits)}
    archived = base.read_json(run / "metrics.json")
    if abs(comparisons["first_2s"]["group_accuracy"] - archived["group_balanced_accuracy"]) > 1e-12:
        raise ValueError("OOF metrics do not reproduce")
    package = export_model(run, data, cp)
    base.write_json(run / "verification.json", {"raw_prefix": checks, "cross_validation": "12 inner/4 outer splits checked",
                    "matched_parent_comparison": comparisons, "export": package})
    print({"comparisons": comparisons, "onnx": package}, flush=True)


if __name__ == "__main__":
    main()

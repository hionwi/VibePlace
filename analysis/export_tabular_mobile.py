#!/usr/bin/env python3
"""Export one completed 108-D legacy ReLU MLP refit to FP32/INT8 TFLite.

Runs only on laboratory Linux CPU. The model consumes standardized, clipped
features. External DSP/normalization contracts are copied into the package.
INT8 calibration uses only the selected fold's 12 refit-training groups.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(pending, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(value, message):
    if not value:
        raise ValueError(message)


def inspect_tensor(detail):
    quant = detail["quantization_parameters"]
    return {"name": detail["name"], "shape": detail["shape"].tolist(),
            "shape_signature": detail["shape_signature"].tolist(), "dtype": detail["dtype"].__name__,
            "scale": quant["scales"].tolist(), "zero_point": quant["zero_points"].tolist(),
            "quantized_dimension": int(quant["quantized_dimension"])}


def stratified_training_rows(np, rows, groups, count, seed):
    buckets = [rows[groups[rows] == group] for group in np.unique(groups[rows])]
    rng = np.random.default_rng(seed)
    for bucket in buckets:
        rng.shuffle(bucket)
    selected = []
    position = 0
    while len(selected) < count:
        progressed = False
        for bucket in buckets:
            if position < len(bucket):
                selected.append(int(bucket[position]))
                progressed = True
                if len(selected) == count:
                    break
        require(progressed, "Insufficient distinct training representatives")
        position += 1
    return np.asarray(selected, dtype=np.int64)


def compare(np, expected, actual, atol=3e-5, rtol=3e-5):
    error = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
    return {"allclose": bool(np.allclose(expected, actual, atol=atol, rtol=rtol)),
            "atol": atol, "rtol": rtol, "max_absolute_error": float(error.max()),
            "mean_absolute_error": float(error.mean()),
            "argmax_agreement": float(np.mean(expected.argmax(1) == actual.argmax(1)))}


def classification(np, labels, logits, groups, classes):
    prediction = logits.argmax(1)
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(matrix, (labels, prediction), 1)
    accuracy_by_group = {str(int(group)): float(np.mean(prediction[groups == group] == labels[groups == group]))
                         for group in np.unique(groups)}
    return {"records": len(labels), "accuracy": float(np.mean(prediction == labels)),
            "equal_batch_accuracy": float(np.mean(list(accuracy_by_group.values()))),
            "group_accuracy": accuracy_by_group,
            "per_class_recall": {label: float(matrix[index, index] / matrix[index].sum())
                                 for index, label in enumerate(classes)},
            "confusion_matrix": matrix.tolist()}


def lite_evaluate(tf, np, buffer, values, quantized):
    interpreter = tf.lite.Interpreter(model_content=buffer, num_threads=2,
                                     experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
    require(len(inputs) == len(outputs) == 1, "Expected one input and one output")
    input_detail, output_detail = inputs[0], outputs[0]
    expected_dtype = np.int8 if quantized else np.float32
    for detail, shape in ((input_detail, [1, 108]), (output_detail, [1, 4])):
        require(detail["shape"].tolist() == shape and detail["shape_signature"].tolist() == shape, "Unexpected Lite static shape")
        require(detail["dtype"] == expected_dtype, "Unexpected Lite precision")
        if quantized:
            quant = detail["quantization_parameters"]
            require(len(quant["scales"]) == len(quant["zero_points"]) == 1 and quant["scales"][0] > 0, "Invalid INT8 boundary quantization")
    operators = [operation["op_name"] for operation in interpreter._get_ops_details()]
    forbidden = {"VAR_HANDLE", "READ_VARIABLE", "ASSIGN_VARIABLE", "CUSTOM", "DELEGATE", "DEQUANTIZE"}
    require(not any(name in forbidden or name.startswith("Flex") for name in operators), "Unfrozen/custom/mixed-precision model")
    if quantized:
        require(not any(detail["dtype"] == np.float32 for detail in interpreter.get_tensor_details()), "INT8 model has float fallback tensors")
    result, saturation = [], 0
    for row in values:
        payload = row[None].astype(np.float32)
        if quantized:
            scale, zero = input_detail["quantization"]
            integers = np.rint(payload / scale) + zero
            saturation += int(np.sum((integers < -128) | (integers > 127)))
            payload = np.clip(integers, -128, 127).astype(np.int8)
        interpreter.set_tensor(input_detail["index"], payload)
        interpreter.invoke()
        value = interpreter.get_tensor(output_detail["index"])
        if quantized:
            scale, zero = output_detail["quantization"]
            value = (value.astype(np.float32) - zero) * scale
        require(np.isfinite(value).all(), "Nonfinite Lite output")
        result.append(value[0])
    contract = {"input": inspect_tensor(input_detail), "output": inspect_tensor(output_detail),
                "operators": dict(Counter(operators)), "input_saturation_count": saturation,
                "input_saturation_fraction": saturation / values.size,
                "runtime_scope": "Laboratory CPU parity check; no Android latency claim"}
    return np.asarray(result, dtype=np.float32), contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--extra-features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--representatives", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261001)
    args = parser.parse_args()
    require(platform.system() == "Linux", "Run model export and numerical checks on laboratory Linux")
    require(args.representatives == 256, "Use the frozen 256 representative calibration configuration")
    for key in ("checkpoint", "features", "extra_features", "output"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    require(not args.output.exists() or not any(args.output.iterdir()), "Output must be new/empty")
    require(args.output != args.features and args.features not in args.output.parents, "Keep outputs outside feature cache")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {"status": "running", "export_version": "vibeplace-tabular-mobile-v1", "hostname": socket.gethostname(),
              "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
              "script_sha256": sha256(Path(__file__)), "test_used_for_calibration_or_model_selection": False,
              "int8_drop_policy": "Flag >1 percentage-point decrease; never recalibrate/reselect from test outcomes",
              "scope": "Single predetermined fold0 refit model; its test accuracy is separate from fourfold OOF accuracy",
              "not_evaluated": ["Android DSP equivalence", "Android latency", "unseen surfaces", "adaptive stopping", "new collection generalization"]}
    write_json(args.output / "export_report.json", report)
    try:
        import numpy as np
        import torch
        import tensorflow as tf
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
        import probe_baselines as dsp
        torch.set_num_threads(2)
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        directory = args.checkpoint.parent
        completed = read_json(directory / "COMPLETED.json")
        for name, expected in completed["sha256"].items():
            require(sha256(directory / name) == expected, "Completed source artifact changed: " + name)
        require(completed["sha256"].get(args.checkpoint.name) == report["checkpoint_sha256"], "Checkpoint missing from completion marker")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        require(checkpoint.get("trained") and checkpoint.get("neural_trained"), "Need a trained neural model")
        require(checkpoint["family"] == "tabular_mlp" and checkpoint["view"] == "legacy_fusion", "Expected legacy-fusion ReLU MLP refit")
        require(checkpoint["feature_dimensions"] == 108 and checkpoint["refit_plan"]["fold_id"] == 0, "Export candidate is predetermined108D fold0")
        classes = checkpoint["class_order"]
        require(classes == ["bed", "desk", "shelf", "sofa"], "Unexpected class order")
        for name, expected in checkpoint["provenance"]["feature_hashes"].items():
            require(sha256(args.features / name) == expected, "Feature source changed: " + name)
        require(sha256(args.extra_features) == checkpoint["provenance"]["extra_features_sha256"], "Feature view differs from model training")
        feature_metadata = read_json(args.extra_features.with_suffix(".json"))
        require(feature_metadata == checkpoint["provenance"]["extra_metadata"], "Legacy DSP metadata differs from training provenance")
        require(feature_metadata["baseline_code_sha256"] == sha256(Path(dsp.__file__)), "Legacy DSP implementation changed")
        with np.load(args.extra_features, allow_pickle=False) as source:
            values = np.asarray(source["legacy_fusion"], dtype=np.float32)
        y = np.load(args.features / "y.npy", allow_pickle=False)
        groups = np.load(args.features / "group.npy", allow_pickle=False)
        records = read_json(args.features / "records.json")
        require(values.shape == (len(y), 108) and np.isfinite(values).all(), "Unexpected feature shape/content")
        plan = checkpoint["refit_plan"]
        train = np.asarray(plan["refit_train_indices"], dtype=np.int64)
        test = np.asarray(plan["test_indices"], dtype=np.int64)
        require(len(np.unique(groups[train])) == 12 and len(np.unique(groups[test])) == 4, "Expected12train/4test batches")
        require(not np.intersect1d(train, test).size and np.array_equal(np.sort(np.r_[train, test]), np.arange(len(y))), "Incomplete or overlapping refit/test split")
        normalization = checkpoint["normalization"]
        require(normalization["clip"] == [-8, 8], "Unexpected normalization clipping")
        require(set(normalization["training_groups"]) == set(groups[train].tolist()), "Normalization fitted to different groups")
        mean, std = np.asarray(normalization["mean"], np.float32), np.asarray(normalization["std"], np.float32)
        require(mean.shape == std.shape == (108,) and np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0), "Invalid normalization")
        normalized = np.clip((values - mean) / std, -8, 8).astype(np.float32)
        representatives = stratified_training_rows(np, train, groups, args.representatives, args.seed)
        require(set(representatives.tolist()).issubset(set(train.tolist())) and not np.intersect1d(representatives, test).size, "Calibration/test overlap")
        state = checkpoint["state_dict"]
        h = int(checkpoint["config"]["hidden"])
        require(set(state) == {"network.0.weight", "network.0.bias", "network.3.weight", "network.3.bias"}, "Unexpected model state")
        model = torch.nn.Sequential(torch.nn.Linear(108, h), torch.nn.ReLU(), torch.nn.Dropout(checkpoint["config"]["dropout"]), torch.nn.Linear(h, 4))
        model.load_state_dict({key.removeprefix("network."): value for key, value in state.items()}, strict=True)
        model.eval()
        with torch.inference_mode():
            torch_logits = model(torch.from_numpy(normalized[test])).numpy()
        with np.load(directory / "test_outputs.npz", allow_pickle=False) as prior:
            require(np.array_equal(prior["indices"], test) and np.array_equal(prior["y"], y[test]), "Stored test identity differs")
            replay_probabilities = torch.from_numpy(torch_logits).softmax(1).numpy()
            source_replay = compare(np, prior["probabilities"], replay_probabilities)
            require(source_replay["allclose"] and source_replay["argmax_agreement"] == 1.0, "Source-model inference replay failed")
        feature_input = tf.keras.Input(shape=(108,), name="normalized_features")
        hidden_layer = tf.keras.layers.Dense(h, activation="relu", name="hidden")
        output_layer = tf.keras.layers.Dense(4, name="surface_logits")
        keras_model = tf.keras.Model(feature_input, output_layer(hidden_layer(feature_input)))
        hidden_layer.set_weights([state["network.0.weight"].numpy().T, state["network.0.bias"].numpy()])
        output_layer.set_weights([state["network.3.weight"].numpy().T, state["network.3.bias"].numpy()])
        # Keras forward may evaluate larger batches; Lite serving signature stays1x108.
        tf_logits = np.concatenate([keras_model(normalized[test[start:start + 256]], training=False).numpy()
                                    for start in range(0, len(test), 256)])
        torch_tf = compare(np, torch_logits, tf_logits)
        require(torch_tf["allclose"] and torch_tf["argmax_agreement"] == 1.0, "PyTorch/Keras mapping failed")
        @tf.function(input_signature=[tf.TensorSpec([1, 108], tf.float32, name="normalized_features")])
        def serve(features):
            return tf.identity(keras_model(features, training=False), name="surface_logits")
        frozen = convert_variables_to_constants_v2(serve.get_concrete_function())
        forbidden_graph = {"VarHandleOp", "ReadVariableOp", "AssignVariableOp"}
        graph_nodes = frozen.graph.as_graph_def().node
        require(not any(node.op in forbidden_graph for node in graph_nodes), "Freezing left resource variables")
        results, outputs = {}, {}
        for quantized in (False, True):
            kind = "int8" if quantized else "fp32"
            converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
            if quantized:
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
                def representative_dataset():
                    for index in representatives:
                        yield [normalized[index:index + 1]]
                converter.representative_dataset = representative_dataset
            else:
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
            buffer = converter.convert()
            path = args.output / f"vibeplace_legacy_mlp_3s_{kind}.tflite"
            path.write_bytes(buffer)
            actual, contract = lite_evaluate(tf, np, buffer, normalized[test], quantized)
            numerical = compare(np, torch_logits, actual)
            if not quantized:
                require(numerical["allclose"] and numerical["argmax_agreement"] == 1.0, "FP32 Lite numerical parity failed")
            outputs[kind] = actual
            results[kind] = {"filename": path.name, "sha256": sha256(path), "bytes": len(buffer),
                             "contract": contract, "comparison_to_pytorch": numerical,
                             "test": classification(np, y[test], actual, groups[test], classes)}
            print(kind, "bytes", len(buffer), "test accuracy", results[kind]["test"]["accuracy"], flush=True)
        drop = results["fp32"]["test"]["accuracy"] - results["int8"]["test"]["accuracy"]
        results["int8"]["accuracy_drop_percentage_points"] = 100 * drop
        results["int8"]["drop_exceeds_1_percentage_point"] = bool(drop > .01)
        ordered_features = dsp.audio_feature_names() + dsp.accel_feature_names()
        require(len(ordered_features) == 108, "Unexpected DSP names")
        input_contract = {
            "version": "vibeplace-legacy-fusion-3s-108-v1", "prefix_seconds": 3.0,
            "class_order": classes, "features_in_order": ordered_features,
            "model_input": "float32 normalized_features[1,108], z=clip((raw_feature-mean)/std,-8,8)",
            "normalization": normalization,
            "audio": {"sample_rate_hz": 44100, "channels": 1, "encoding": "PCM16 /32768",
                      "alignment": "ceil(excitation_request_frame_estimate); next132300frames",
                      "window": "symmetric numpy.hanning(2048)", "nfft": 2048, "hop": 1024,
                      "center": False, "padding": False, "bands_hz": dsp.AUDIO_EDGES.tolist(),
                      "band_rule": "fractional frequency-bin overlap, probe_baselines.band_weights",
                      "power": "one-sided squared RFFT/(2048*sum(window^2)); double interior bins",
                      "band_statistics": "mean and population std of log10(band_energy+1e-12)",
                      "envelope": "150 consecutive882sample nonoverlapping RMS blocks (20ms)",
                      "quantiles": "numpy linear interpolation", "global_statistics": "see ordered names and bundled DSP source"},
            "accelerometer": {"visible_events": "0<=event_boottime_ns-excitation_request_boottime_ns<3e9",
                              "preprocessing": "subtract prefix xyz mean, interpolate independently at200Hz fromceil(first_t*200)/200 throughfloor(last_t*200)/200; subtract grid mean",
                              "interpolation": "linear between observed prefix events; uses no events beyond3s",
                              "statistics": "log RMS, log absolute peak, upper triangular population covariance, log magnitude mean/std/p50/p90",
                              "spectrum": "symmetric Hann(grid length), nfft=max(512,nextpower2(grid length)), one-sided FFTpower summed xyz",
                              "bands_hz": dsp.ACCEL_EDGES.tolist(), "band_rule": "same fractional frequency-bin overlap",
                              "difference_from_CNN": "No v1 causal FIR; raw prefix events are required; 108Dfeatures cannot be recovered from v1CNN tensors exactly"},
            "int8": "After float32 normalization/clipping, q=clip(round_to_nearest_even(z/input_scale)+input_zero_point,-128,127); logits=(qout-output_zero_point)*output_scale",
            "selection": "argmax of logits; softmax optional and uncalibrated; no rejection threshold supplied",
            "parity_boundary": "Verification begins at108Draw features; Android audio/accelerometer DSP has not yet been verified",
            "source_hashes": {"probe_baselines.py": sha256(Path(dsp.__file__)), "feature_npz": sha256(args.extra_features)},
            "models": {kind: result["contract"] for kind, result in results.items()},
        }
        write_json(args.output / "preprocessing.json", input_contract)
        write_json(args.output / "normalization.json", normalization)
        write_json(args.output / "calibration.json", {"training_indices": representatives.tolist(), "seed": args.seed,
            "groups": dict(Counter(str(int(groups[index])) for index in representatives)),
            "record_ids": [records[index]["record_id"] for index in representatives], "outer_test_overlap": 0})
        # Source reference and golden vectors make the phone implementation reviewable.
        (args.output / "probe_baselines.py").write_bytes(Path(dsp.__file__).read_bytes())
        golden = representatives[:16]
        with torch.inference_mode():
            golden_logits = model(torch.from_numpy(normalized[golden])).numpy()
        write_json(args.output / "golden_vectors.json", {"source": "training-only representatives", "indices": golden.tolist(),
            "raw_features": values[golden].tolist(), "normalized_features": normalized[golden].tolist(), "logits": golden_logits.tolist()})
        np.savez_compressed(args.output / "test_parity.npz", indices=test, y=y[test], groups=groups[test],
                            pytorch_logits=torch_logits, tensorflow_logits=tf_logits, **{kind + "_logits": value for kind, value in outputs.items()})
        np.savez(args.output / "parameters.npz", **{name: value.numpy() for name, value in state.items()}, mean=mean, std=std)
        report.update({"status": "complete", "trained": True, "family": checkpoint["family"], "fold": 0,
            "fixed_training_epochs": checkpoint["fixed_epochs"], "hidden_units": h,
            "trainable_parameters": sum(value.numel() for value in state.values()),
            "dense_multiply_accumulates": 108 * h + h * 4,
            "normalization_parameters": 216, "normalization_embedded_in_tflite": False,
            "source_inference_replay": source_replay, "pytorch_tensorflow": torch_tf,
            "pytorch_test": classification(np, y[test], torch_logits, groups[test], classes), "models": results,
            "test_records": len(test), "representative_records": len(representatives),
            "refit_train_groups": sorted(set(groups[train].tolist())), "outer_test_groups": sorted(set(groups[test].tolist())),
            "versions": {"python": sys.version, "numpy": np.__version__, "torch": str(torch.__version__), "tensorflow": tf.__version__},
            "elapsed_laboratory_seconds": time.monotonic() - started,
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        write_json(args.output / "export_report.json", report)
        paths = sorted(path for path in args.output.iterdir() if path.is_file())
        write_json(args.output / "COMPLETED.json", {"status": "complete", "sha256": {path.name: sha256(path) for path in paths}})
        print("Completed trained tabular mobile export", args.output, flush=True)
    except Exception as error:
        report.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        write_json(args.output / "export_report.json", report)
        raise


if __name__ == "__main__":
    main()

"""Export the prespecified trained fusion/fold-0 model on laboratory Linux.

Real validation records check PyTorch -> TensorFlow weight mapping. INT8
representatives come only from training placement groups. Every held-out test
record evaluates each prefix and both precision formats, without selecting or
retuning models using those results. No rejection threshold is fitted here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import traceback

PREFIXES = ((0.5, 48, 100), (1.0, 98, 200), (2.0, 198, 400), (3.0, 298, 600))
INPUTS = ("audio_log_bands", "accel_dynamic", "audio_log_rms")
OUTPUT_WIDTHS = {"surface_logits": 4, "fusion_embedding": 64}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def stratified_indices(np, available, labels, groups, count, seed):
    """Round-robin class/placement strata; randomness never depends on model scores."""
    rng = np.random.default_rng(seed)
    strata = {}
    for index in available:
        key = (int(labels[index]), str(groups[index]))
        strata.setdefault(key, []).append(int(index))
    keys = sorted(strata)
    for values in strata.values():
        rng.shuffle(values)
    selected = []
    while len(selected) < min(count, len(available)):
        advanced = False
        for key in keys:
            if strata[key]:
                selected.append(strata[key].pop())
                advanced = True
                if len(selected) >= min(count, len(available)):
                    break
        if not advanced:
            break
    return np.asarray(selected, dtype=np.int64)


class Features:
    def __init__(self, np, directory, norm):
        self.np = np
        self.directory = directory
        self.audio = np.load(directory / "audio.npy", mmap_mode="r", allow_pickle=False)
        self.accel = np.load(directory / "accel.npy", mmap_mode="r", allow_pickle=False)
        self.level = np.load(directory / "level.npy", mmap_mode="r", allow_pickle=False)
        self.y = np.load(directory / "y.npy", allow_pickle=False)
        self.group = np.load(directory / "group.npy", allow_pickle=False)
        n = len(self.y)
        if (self.audio.shape != (n, 64, 298) or self.accel.shape != (n, 600, 4)
                or self.level.shape != (n, 4) or self.group.shape != (n,)):
            raise ValueError("Feature cache does not match audio[N,64,298], accel[N,600,4], level[N,4], group[N]")
        if self.y.shape != (n,) or not np.issubdtype(self.y.dtype, np.integer) or not np.isin(self.y, range(4)).all():
            raise ValueError("Expected one integer class index in [0,3] per cached record")
        expected = {"audio_mean": (64,), "audio_std": (64,), "accel_mean": (4,),
                    "accel_std": (4,), "level_mean": (1,), "level_std": (1,)}
        self.norm = {}
        for key, shape in expected.items():
            values = np.asarray(norm[key], dtype=np.float32).reshape(shape)
            if not np.isfinite(values).all() or (key.endswith("std") and (values <= 0).any()):
                raise ValueError("Invalid training normalization: " + key)
            self.norm[key] = values

    def payload(self, indices, prefix_index):
        np, norm = self.np, self.norm
        _, audio_frames, accel_samples = PREFIXES[prefix_index]
        audio = np.asarray(self.audio[indices, :, :audio_frames], dtype=np.float32)
        accel = np.asarray(self.accel[indices, :accel_samples, :], dtype=np.float32)
        level = np.asarray(self.level[indices, prefix_index:prefix_index + 1], dtype=np.float32)
        audio = (audio - norm["audio_mean"][None, :, None]) / norm["audio_std"][None, :, None]
        accel = (accel - norm["accel_mean"][None, None, :]) / norm["accel_std"][None, None, :]
        level = (level - norm["level_mean"]) / norm["level_std"]
        if not all(np.isfinite(x).all() for x in (audio, accel, level)):
            raise ValueError("Nonfinite real feature or normalized input")
        return {"audio_log_bands": np.ascontiguousarray(audio[..., None]),
                "accel_dynamic": np.ascontiguousarray(accel[:, None, :, :]),
                "audio_log_rms": np.ascontiguousarray(level)}


def check_splits(np, checkpoint, features):
    splits = {}
    group_sets = {}
    for name in ("train", "val", "test"):
        raw = np.asarray(checkpoint[name + "_indices"])
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("Split indices must be one-dimensional integers: " + name)
        indices = raw.astype(np.int64)
        if not len(indices) or len(np.unique(indices)) != len(indices) or (indices < 0).any() or (indices >= len(features.y)).any():
            raise ValueError("Invalid, empty or duplicated split indices: " + name)
        if set(features.y[indices].tolist()) != set(range(4)):
            raise ValueError("Every split must cover all four surface classes: " + name)
        splits[name] = indices
        group_sets[name] = set(str(value) for value in features.group[indices])
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if np.intersect1d(splits[left], splits[right]).size or group_sets[left] & group_sets[right]:
            raise ValueError("Record or placement-group leakage across " + left + " and " + right)
    return splits, {name: sorted(values) for name, values in group_sets.items()}


def freeze_model(tf, keras_model, shapes):
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    @tf.function(input_signature=[{name: tf.TensorSpec(shapes[name], tf.float32, name=name)
                                   for name in INPUTS}], autograph=False)
    def serving(inputs):
        logits, embedding = keras_model([inputs[name] for name in INPUTS], training=False)
        return (tf.identity(logits, name="surface_logits"),
                tf.identity(embedding, name="fusion_embedding"))

    frozen = convert_variables_to_constants_v2(serving.get_concrete_function())
    graph = frozen.graph.as_graph_def()
    nodes = list(graph.node)
    for function in graph.library.function:
        nodes.extend(function.node_def)
    forbidden = {"VarHandleOp", "ReadVariableOp", "AssignVariableOp", "AssignAddVariableOp",
                 "AssignSubVariableOp", "Variable", "VariableV2"}
    if any(node.op in forbidden or any(attr.type == tf.resource.as_datatype_enum
                                      or tf.resource.as_datatype_enum in attr.list.type
                                      for attr in node.attr.values()) for node in nodes):
        raise RuntimeError("Frozen TensorFlow graph contains variables/resources")
    if any(t.dtype == tf.resource for operation in frozen.graph.get_operations() for t in operation.outputs):
        raise RuntimeError("Frozen TensorFlow graph contains resource tensors")
    names = [tensor.name.split(":")[0].rsplit("/", 1)[-1] for tensor in frozen.inputs]
    if len(names) != len(INPUTS) or set(names) != set(INPUTS):
        raise RuntimeError("Unexpected frozen inputs/captures: " + str(names))
    return frozen, names, {"const_nodes": sum(node.op == "Const" for node in nodes),
                           "variable_resource_free": True,
                           "frozen_input_names": names,
                           "frozen_output_names": [tensor.name for tensor in frozen.outputs]}


def convert_model(tf, np, frozen, names, features, prefix_index, calibration_indices, quantized):
    converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    converter.allow_custom_ops = False
    if quantized:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

        def representatives():
            for index in calibration_indices:
                payload = features.payload(np.asarray([index]), prefix_index)
                yield [payload[name] for name in names]

        converter.representative_dataset = representatives
    else:
        converter.optimizations = []
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        converter.target_spec.supported_types = [tf.float32]
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32
    flatbuffer = converter.convert()
    from tensorflow.lite.python import schema_py_generated as schema
    serialized = schema.Model.GetRootAsModel(flatbuffer, 0)
    constants, float_tensors = set(), 0
    for graph_index in range(serialized.SubgraphsLength()):
        graph = serialized.Subgraphs(graph_index)
        for tensor_index in range(graph.TensorsLength()):
            tensor = graph.Tensors(tensor_index)
            if tensor.IsVariable() or tensor.Type() == schema.TensorType.RESOURCE:
                raise RuntimeError("Converted model contains variable/resource tensors")
            if tensor.Type() == schema.TensorType.FLOAT32:
                float_tensors += 1
            if serialized.Buffers(tensor.Buffer()).DataLength() > 0:
                constants.add(tensor.Buffer())
    if not constants or (quantized and float_tensors):
        raise RuntimeError("Expected constant weights and no float fallback in fully INT8 model")
    return flatbuffer, {"subgraph_count": serialized.SubgraphsLength(), "constant_buffer_count": len(constants),
                        "float32_tensor_count": float_tensors, "variable_resource_free": True}


class LiteModel:
    def __init__(self, tf, np, flatbuffer, *, quantized, threads, shapes):
        self.np, self.quantized = np, quantized
        self.interpreter = tf.lite.Interpreter(
            model_content=flatbuffer, num_threads=threads,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.interpreter.allocate_tensors()
        self.inputs, self.outputs = {}, {}
        for detail in self.interpreter.get_input_details():
            short = detail["name"].split(":")[0].rsplit("/", 1)[-1]
            matches = [name for name in INPUTS if short in (name, "serving_default_" + name)]
            if len(matches) != 1 or matches[0] in self.inputs:
                raise RuntimeError("Cannot map TFLite input name uniquely: " + detail["name"])
            name = matches[0]
            if tuple(int(x) for x in detail["shape"]) != shapes[name]:
                raise RuntimeError("TFLite input shape mismatch: " + name)
            self.inputs[name] = detail
        for detail in self.interpreter.get_output_details():
            shape = tuple(int(x) for x in detail["shape"])
            matches = [name for name, width in OUTPUT_WIDTHS.items() if shape == (1, width)]
            if len(matches) != 1 or matches[0] in self.outputs:
                raise RuntimeError("Cannot identify distinct 4-logit/64-embedding outputs")
            self.outputs[matches[0]] = detail
        if set(self.inputs) != set(INPUTS) or set(self.outputs) != set(OUTPUT_WIDTHS):
            raise RuntimeError("Converted tensor contract is incomplete")
        self.input_clips = {name: [0, 0] for name in INPUTS}
        for detail in list(self.inputs.values()) + list(self.outputs.values()):
            if -1 in detail["shape_signature"]:
                raise RuntimeError("Expected static batch-one tensor shapes")
            expected = np.int8 if quantized else np.float32
            if detail["dtype"] != expected:
                raise RuntimeError("Unexpected precision on model input/output")
            parameters = detail["quantization_parameters"]
            if quantized:
                if len(parameters["scales"]) != 1 or float(parameters["scales"][0]) <= 0:
                    raise RuntimeError("Expected positive per-tensor INT8 I/O scale")
            elif len(parameters["scales"]):
                raise RuntimeError("FP32 I/O unexpectedly has quantization parameters")
        if not hasattr(self.interpreter, "_get_ops_details"):
            raise RuntimeError("Operator inspection API unavailable")
        self.ops = [detail["op_name"] for detail in self.interpreter._get_ops_details()]
        forbidden = {"CUSTOM", "DELEGATE", "VAR_HANDLE", "READ_VARIABLE", "ASSIGN_VARIABLE", "DEQUANTIZE"}
        if not quantized:
            forbidden.add("QUANTIZE")
        if any(name in forbidden or name.startswith("Flex") for name in self.ops):
            raise RuntimeError("Unsupported, unfrozen or mixed-precision operator")

    def contract(self):
        def describe(detail):
            q = detail["quantization_parameters"]
            return {"name": detail["name"], "index": int(detail["index"]),
                    "shape": [int(x) for x in detail["shape"]], "dtype": detail["dtype"].__name__,
                    "scales": q["scales"].tolist(), "zero_points": q["zero_points"].tolist(),
                    "quantized_dimension": int(q["quantized_dimension"])}
        return {"inputs": {name: describe(detail) for name, detail in self.inputs.items()},
                "outputs": {name: describe(detail) for name, detail in self.outputs.items()},
                "output_mapping": "Unique fixed shapes: surface_logits=[1,4], fusion_embedding=[1,64]; verified numerically against named TF outputs",
                "op_list": sorted(set(self.ops)), "op_counts": dict(sorted(Counter(self.ops).items()))}

    def run(self, payload):
        np = self.np
        for name, detail in self.inputs.items():
            value = payload[name]
            if self.quantized:
                q = detail["quantization_parameters"]
                scale, zero = float(q["scales"][0]), int(q["zero_points"][0])
                rounded = np.rint(value / scale) + zero
                self.input_clips[name][0] += int(((rounded < -128) | (rounded > 127)).sum())
                self.input_clips[name][1] += int(rounded.size)
                value = np.clip(rounded, -128, 127).astype(np.int8)
            self.interpreter.set_tensor(int(detail["index"]), value)
        self.interpreter.invoke()
        result = {}
        for name, detail in self.outputs.items():
            value = self.interpreter.get_tensor(int(detail["index"]))
            if self.quantized:
                q = detail["quantization_parameters"]
                value = (value.astype(np.float32) - int(q["zero_points"][0])) * float(q["scales"][0])
            if not np.isfinite(value).all():
                raise RuntimeError("Nonfinite TFLite output")
            result[name] = value
        return result


def metrics(np, labels, logits, classes):
    predicted = logits.argmax(axis=1)
    confusion = np.zeros((4, 4), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    per_class = {}
    for index, name in enumerate(classes):
        count = int(confusion[index].sum())
        per_class[name] = {"count": count, "correct": int(confusion[index, index]),
                           "accuracy": float(confusion[index, index] / count) if count else None}
    return {"records": len(labels), "accuracy": float((predicted == labels).mean()),
            "per_class": per_class, "confusion_matrix_true_rows_predicted_columns": confusion.tolist()}


def compare(np, expected, actual, *, atol, rtol):
    delta = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
    return {"max_abs_error": float(delta.max()), "mean_abs_error": float(delta.mean()),
            "allclose": bool(np.allclose(expected, actual, atol=atol, rtol=rtol))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--representatives", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--atol", type=float, default=3e-4)
    parser.add_argument("--rtol", type=float, default=3e-4)
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Run model conversion and numerical verification on laboratory Linux only")
    if not 128 <= args.representatives <= 256 or args.threads < 1 or args.batch_size < 1:
        parser.error("Use 128–256 train-only representatives and positive threads/batch-size")
    if not all(0 <= value < float("inf") for value in (args.atol, args.rtol)):
        parser.error("Tolerances must be finite and nonnegative")
    for name in ("checkpoint", "features", "output"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "export_report.json"
    report = {"status": "running", "trained": False, "selection_rule": "fusion branch, fold 0 fixed before export/test evaluation",
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "host": platform.node(),
              "platform": platform.platform(), "python": platform.python_version(),
              "checkpoint": str(args.checkpoint), "checkpoint_sha256": digest(args.checkpoint),
              "script_sha256": digest(__file__), "prefixes": [],
              "scope": "Trained weight mapping, frozen FP32/full-INT8 export and complete held-out test evaluation",
              "not_evaluated": ["unknown-surface rejection", "early-exit thresholds", "phone runtime/latency", "independent replacement generalization"],
              "test_used_for_calibration_or_selection": False,
              "int8_drop_policy": "Flag accuracy decrease greater than 1 percentage point; never tune/reselect using test results"}
    write_json(report_path, report)
    try:
        completion_path = args.checkpoint.parent / "COMPLETED.json"
        if not completion_path.is_file():
            raise ValueError("Wait for the training fold's atomic COMPLETED.json before exporting")
        report["training_completion_marker"] = json.loads(completion_path.read_text(encoding="utf-8"))
        feature_manifest_path = args.features / "manifest.json"
        feature_manifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
        if feature_manifest.get("status") != "complete":
            raise ValueError("Feature cache is not marked complete")
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import numpy as np
        import torch
        import tensorflow as tf
        import mobile_model
        import torch_mobile_model
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(args.threads)
        tf.keras.mixed_precision.set_global_policy("float32")
        torch.set_num_threads(args.threads)
        torch_model, checkpoint = torch_mobile_model.load_checkpoint_model(args.checkpoint, device="cpu")
        if (checkpoint.get("trained") is not True or checkpoint.get("branch") != "fusion"
                or int(checkpoint.get("fold_id", -1)) != 0 or not checkpoint.get("fusion")
                or int(checkpoint.get("epochs_completed", 0)) < 1):
            raise ValueError("Export requires a genuinely trained fusion/fold-0 checkpoint with epochs_completed > 0")
        torch_model.eval()
        classes = list(checkpoint["class_order"])
        if len(classes) != 4 or len(set(classes)) != 4:
            raise ValueError("Checkpoint must define four unique ordered class names")
        if feature_manifest.get("classes") != classes:
            raise ValueError("Feature cache class order differs from trained checkpoint")
        if feature_manifest.get("prefix_frames") != [row[1] for row in PREFIXES]:
            raise ValueError("Feature cache prefix dimensions differ from export contract")
        features = Features(np, args.features, checkpoint["norm"])
        splits, group_sets = check_splits(np, checkpoint, features)
        representatives = stratified_indices(np, splits["train"], features.y, features.group, args.representatives, args.seed)
        validation = stratified_indices(np, splits["val"], features.y, features.group, 16, args.seed + 1)
        if len(representatives) < 128 or len(validation) != 16:
            raise ValueError("Need at least 128 training and 16 validation records")
        source_hashes = {name: digest(args.features / name) for name in (
            "audio.npy", "accel.npy", "level.npy", "y.npy", "group.npy", "records.json", "manifest.json")}
        recorded_hashes = checkpoint.get("feature_hashes", {})
        verified_hashes = {}
        for name, actual in source_hashes.items():
            expected = recorded_hashes.get(name, recorded_hashes.get(name.removesuffix(".npy")))
            if isinstance(expected, dict):
                expected = expected.get("sha256")
            if expected is None:
                raise ValueError("Checkpoint lacks feature SHA256 provenance for " + name)
            if expected != actual:
                raise ValueError("Checkpoint was trained with different features: " + name)
            verified_hashes[name] = actual
        cache_metadata = {key: feature_manifest[key] for key in (
            "cache_version", "status", "classes", "record_count", "prefix_seconds", "prefix_frames",
            "prefix_accel_samples", "preprocessing_code_sha256", "label_mapping_sha256") if key in feature_manifest}
        cache_metadata["manifest_sha256"] = verified_hashes["manifest.json"]
        report.update({"trained": True, "tensorflow": tf.__version__, "keras": str(getattr(tf.keras, "__version__", "unknown")),
                       "torch": torch.__version__, "numpy": np.__version__, "cpu_threads": args.threads,
                       "class_order": classes, "fold_id": 0, "branch": "fusion",
                       "selected_epoch": int(checkpoint["selected_epoch"]),
                       "epochs_completed": int(checkpoint["epochs_completed"]),
                       "feature_hashes_verified": verified_hashes,
                       "split_counts": {name: len(indices) for name, indices in splits.items()},
                       "split_groups": group_sets, "split_indices_disjoint": True,
                       "placement_groups_disjoint": True,
                       "mapping_validation_indices": validation.tolist(),
                       "representative_training_indices": representatives.tolist(),
                       "representative_strata": dict(Counter(f"{classes[int(features.y[i])]}|{features.group[i]}" for i in representatives)),
                       "representative_seed": args.seed,
                       "representative_selection": "Round-robin class/placement groups sampled only from train_indices; same records for all prefixes",
                       "source_hashes": {"mobile_model.py": digest(Path(mobile_model.__file__)),
                                         "torch_mobile_model.py": digest(Path(torch_mobile_model.__file__))}})
        preprocessing = {"trained": True, "checkpoint_sha256": report["checkpoint_sha256"],
                         "class_order": classes, "normalization": jsonable(features.norm),
                         "normalization_provenance": "Loaded unchanged from checkpoint; training fold fitted only",
                         "audio_log_base": 10, "audio_log_rms_base": 10,
                         "prefixes": [{"seconds": seconds, "audio_frames": frames, "accel_samples": samples,
                                       "level_cache_column": i} for i, (seconds, frames, samples) in enumerate(PREFIXES)],
                         "cache_input_shapes": {"audio": [64, 298], "accel": [600, 4], "level": [4]},
                         "network_layout": {"audio_log_bands": "NHWC [1,64,prefix_frames,1]",
                                            "accel_dynamic": "NHWC [1,1,prefix_samples,4]",
                                            "audio_log_rms": "[1,1], prefix-specific"},
                         "normalization_equations": {"audio": "(audio - audio_mean[band]) / audio_std[band]",
                                                     "accel": "(accel - accel_mean[channel]) / accel_std[channel]",
                                                     "level": "(prefix_level - level_mean) / level_std"},
                         "accelerometer_note": "Cache already removes pre-excitation gravity and applies its causal low-pass; do not remove gravity twice",
                         "cache_metadata": cache_metadata, "dsp": feature_manifest["preprocessing"], "feature_hashes": verified_hashes,
                         "input_contract_note": "Models accept preprocessed normalized features, not raw waveform/accelerometer events. Implement the saved cache DSP specification exactly.",
                         "quantization_equation": "q=clip(round_to_nearest_ties_to_even(real/scale)+zero_point,-128,127); real=(q-zero_point)*scale",
                         "rejection_calibrated": False, "early_exit_calibrated": False, "tensor_contracts": {}}
        write_json(args.output / "preprocessing.json", preprocessing)
        write_json(report_path, report)

        for prefix_index, (seconds, frames, samples) in enumerate(PREFIXES):
            tag = f"{round(seconds * 1000)}ms"
            item = {"prefix_seconds": seconds, "status": "running", "models": {}}
            report["prefixes"].append(item)
            tf.keras.backend.clear_session()
            base = mobile_model.build_model(frames, samples, fusion=True)
            item["weight_mapping"] = jsonable(torch_mobile_model.export_keras_weights(torch_model, base))
            keras_model = tf.keras.Model(base.inputs, [base.output, base.get_layer("fusion_embedding").output])
            payload = features.payload(validation, prefix_index)
            with torch.inference_mode():
                torch_outputs = torch_model(torch.from_numpy(payload["audio_log_bands"][..., 0]),
                                            torch.from_numpy(payload["accel_dynamic"][:, 0]),
                                            torch.from_numpy(payload["audio_log_rms"]), return_embedding=True)
            tf_outputs = [value.numpy() for value in keras_model([payload[name] for name in INPUTS], training=False)]
            item["torch_vs_tf_validation"] = {}
            for name, expected, actual in zip(OUTPUT_WIDTHS, torch_outputs, tf_outputs):
                expected = expected.detach().cpu().numpy()
                if not np.isfinite(expected).all() or not np.isfinite(actual).all():
                    raise RuntimeError("Nonfinite trained Torch/TF validation output")
                item["torch_vs_tf_validation"][name] = compare(np, expected, actual, atol=args.atol, rtol=args.rtol)
                if not item["torch_vs_tf_validation"][name]["allclose"]:
                    raise RuntimeError("Torch -> TF weight mapping differs for " + tag + " / " + name)
            shapes = {"audio_log_bands": (1, 64, frames, 1), "accel_dynamic": (1, 1, samples, 4), "audio_log_rms": (1, 1)}
            frozen, frozen_names, frozen_audit = freeze_model(tf, keras_model, shapes)
            item["frozen_graph"] = frozen_audit
            first_payload = {name: value[:1] for name, value in payload.items()}
            frozen_values = tf.nest.flatten(frozen(*[tf.convert_to_tensor(first_payload[name]) for name in frozen_names]))
            if len(frozen_values) != 2:
                raise RuntimeError("Expected two frozen outputs")
            item["tf_vs_frozen_validation"] = {}
            for name, expected, actual in zip(OUTPUT_WIDTHS, tf_outputs, frozen_values):
                item["tf_vs_frozen_validation"][name] = compare(np, expected[:1], actual.numpy(), atol=args.atol, rtol=args.rtol)
                if not item["tf_vs_frozen_validation"][name]["allclose"]:
                    raise RuntimeError("Explicit freezing changed trained model output")
            runtimes = {}
            for precision, quantized in (("fp32", False), ("int8", True)):
                buffer, audit = convert_model(tf, np, frozen, frozen_names, features, prefix_index, representatives, quantized)
                filename = f"vibeplace_trained_fusion_fold0_{tag}_{precision}.tflite"
                path = args.output / filename
                pending = path.with_suffix(".tflite.pending")
                pending.write_bytes(buffer)
                pending.replace(path)
                runtime = LiteModel(tf, np, buffer, quantized=quantized, threads=args.threads, shapes=shapes)
                runtimes[precision] = runtime
                contract = runtime.contract()
                preprocessing["tensor_contracts"][filename] = contract
                item["models"][precision] = {"file": filename, "trained": True, "file_size_bytes": len(buffer),
                                             "sha256": hashlib.sha256(buffer).hexdigest(),
                                             "graph_audit": audit, "tensor_contract": contract}
            write_json(args.output / "preprocessing.json", preprocessing)
            write_json(report_path, report)
            test = splits["test"]
            predicted = {mode: {name: np.empty((len(test), width), np.float32) for name, width in OUTPUT_WIDTHS.items()}
                         for mode in ("tf", "fp32", "int8")}
            for offset in range(0, len(test), args.batch_size):
                batch_indices = test[offset:offset + args.batch_size]
                payload = features.payload(batch_indices, prefix_index)
                values = keras_model([payload[name] for name in INPUTS], training=False)
                for name, value in zip(OUTPUT_WIDTHS, values):
                    array = value.numpy()
                    if not np.isfinite(array).all():
                        raise RuntimeError("Nonfinite TF held-out test output")
                    predicted["tf"][name][offset:offset + len(batch_indices)] = array
                for within in range(len(batch_indices)):
                    one = {name: array[within:within + 1] for name, array in payload.items()}
                    for mode, runtime in runtimes.items():
                        result = runtime.run(one)
                        for name in OUTPUT_WIDTHS:
                            predicted[mode][name][offset + within] = result[name][0]
                if offset % (args.batch_size * 8) == 0:
                    print(f"{tag}: held-out test {min(offset + len(batch_indices), len(test))}/{len(test)}", flush=True)
            item["test_metrics"] = {mode: metrics(np, features.y[test], values["surface_logits"], classes)
                                    for mode, values in predicted.items()}
            for mode in ("fp32", "int8"):
                item["models"][mode]["vs_tf"] = {
                    name: compare(np, predicted["tf"][name], predicted[mode][name], atol=args.atol, rtol=args.rtol)
                    for name in OUTPUT_WIDTHS}
                item["models"][mode]["argmax_agreement_with_tf"] = float((
                    predicted["tf"]["surface_logits"].argmax(1) == predicted[mode]["surface_logits"].argmax(1)).mean())
            item["models"]["int8"]["input_saturation_on_test"] = {
                name: {"clipped_values": counts[0], "total_values": counts[1], "fraction": counts[0] / counts[1]}
                for name, counts in runtimes["int8"].input_clips.items()}
            accuracy_drop = 100 * (item["test_metrics"]["fp32"]["accuracy"] - item["test_metrics"]["int8"]["accuracy"])
            item["int8_accuracy_drop_percentage_points_vs_fp32"] = accuracy_drop
            item["int8_accuracy_drop_exceeds_one_percentage_point"] = bool(accuracy_drop > 1.0 + 1e-9)
            item["quantization_policy"] = "Report only; calibration and model remain fixed regardless of test accuracy"
            output_values = {"test_indices": test, "y": features.y[test]}
            for mode, values in predicted.items():
                for name, array in values.items():
                    output_values[f"{mode}_{name}"] = array
            predictions_file = args.output / f"heldout_test_export_outputs_{tag}.npz"
            np.savez_compressed(predictions_file, **output_values)
            item["verification_outputs"] = predictions_file.name
            if not all(values["allclose"] for values in item["models"]["fp32"]["vs_tf"].values()):
                raise RuntimeError("FP32 TFLite output differs from TF on the complete held-out test set")
            item["status"] = "passed_with_int8_accuracy_warning" if item["int8_accuracy_drop_exceeds_one_percentage_point"] else "passed"
            write_json(report_path, report)
            print(f"{tag}: fp32={item['test_metrics']['fp32']['accuracy']:.4f}, int8={item['test_metrics']['int8']['accuracy']:.4f}", flush=True)
        report["status"] = "passed_with_int8_accuracy_warning" if any(
            item["int8_accuracy_drop_exceeds_one_percentage_point"] for item in report["prefixes"]) else "passed"
    except Exception as error:
        report.update({"status": "failed", "error_type": type(error).__name__, "error": str(error),
                       "traceback": traceback.format_exc()})
        if report["prefixes"] and report["prefixes"][-1]["status"] == "running":
            report["prefixes"][-1]["status"] = "failed"
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(report_path, report)
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())

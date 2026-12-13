"""Linux-only float32 TFLite export smoke test of UNTRAINED architectures.

Exports the 3 s audio and fusion candidates in mobile_model.py. Randomly
initialized weights and synthetic random inputs verify conversion and numerical
agreement only. Artifacts are not trained classifiers and provide no evidence
of recognition accuracy, calibration, unknown rejection, or phone latency.
No dataset, checkpoint, representative dataset, or INT8 calibration is used.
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


MARKER = "untrained_architecture_smoke"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
                       + "\n", encoding="utf-8")
    pending.replace(path)


def tensor_description(detail: dict) -> dict:
    return {"name": detail["name"], "index": int(detail["index"]),
            "shape": [int(x) for x in detail["shape"]],
            "shape_signature": [int(x) for x in detail["shape_signature"]],
            "dtype": str(detail["dtype"].__name__),
            "quantization_scales": detail["quantization_parameters"]["scales"].tolist()}


def verify_candidate(tf, np, model_module, args, *, fusion: bool, seed: int) -> dict:
    kind = "fusion" if fusion else "audio"
    output_path = args.output_dir / f"vibeplace_{kind}_3s_{MARKER}_float32.tflite"
    result = {"candidate": kind, "prefix_seconds": 3.0, "trained": False,
              "artifact_role": MARKER, "precision": "float32", "seed": seed,
              "artifact_path": str(output_path), "status": "running"}
    try:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        # Fixed batch 1, 298 audio frames and 600 acceleration samples at 3 s.
        audio_frames = (round(44100 * 3.0) - 1024) // 441 + 1
        model = model_module.build_model(audio_frames, 600, fusion=fusion)
        names = [tensor.name.split(":")[0] for tensor in model.inputs]
        shapes = {name: (1, *(int(x) for x in tensor.shape[1:]))
                  for name, tensor in zip(names, model.inputs)}
        if len(set(names)) != len(names):
            raise RuntimeError("Model input names are not unique")
        result["model_spec"] = model_module.model_spec(model)
        result["fixed_input_shapes"] = {key: list(value) for key, value in shapes.items()}
        result["weight_initialization"] = "Keras random initialization; no training or checkpoint loading"

        class ServingModule(tf.Module):
            def __init__(self):
                super().__init__()
                self.network = model

            @tf.function(input_signature=[{
                name: tf.TensorSpec(shapes[name], tf.float32, name=name) for name in names
            }], autograph=False)
            def serve(self, inputs):
                # Explicit inference mode folds BN using its untrained moving state.
                return {"surface_logits": self.network(
                    [inputs[name] for name in names], training=False)}

        serving = ServingModule()
        # Keras 3 / TF 2.21 can retain resource variables when converting the
        # tracked SavedModel directly. Freeze the inference ConcreteFunction first,
        # then pass only that frozen function (no variable-owning trackable object).
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
        frozen = convert_variables_to_constants_v2(serving.serve.get_concrete_function())
        result["freezing_api"] = "tensorflow.python.framework.convert_to_constants.convert_variables_to_constants_v2"
        graph_def = frozen.graph.as_graph_def()
        graph_nodes = list(graph_def.node)
        for function in graph_def.library.function:
            graph_nodes.extend(function.node_def)
        variable_ops = {"VarHandleOp", "ReadVariableOp", "AssignVariableOp", "AssignAddVariableOp",
                        "AssignSubVariableOp", "Variable", "VariableV2"}
        residual_variables = [{"name": node.name, "op": node.op} for node in graph_nodes
                              if node.op in variable_ops]
        resource_nodes = [node.name for node in graph_nodes if any(
            attr.type == tf.resource.as_datatype_enum
            or tf.resource.as_datatype_enum in attr.list.type
            for attr in node.attr.values())]
        resource_tensors = [tensor.name for operation in frozen.graph.get_operations()
                            for tensor in operation.outputs if tensor.dtype == tf.resource]
        result["frozen_graph"] = {"node_count": len(graph_nodes),
                                  "const_node_count": sum(node.op == "Const" for node in graph_nodes),
                                  "residual_variable_ops": residual_variables,
                                  "resource_nodes": resource_nodes, "resource_tensors": resource_tensors,
                                  "inputs": [{"name": t.name, "shape": t.shape.as_list(), "dtype": t.dtype.name}
                                             for t in frozen.inputs]}
        if residual_variables or resource_nodes or resource_tensors:
            raise RuntimeError("Explicitly frozen TensorFlow graph still contains variables or resource tensors")
        if not result["frozen_graph"]["const_node_count"]:
            raise RuntimeError("Frozen graph has no constant nodes")
        frozen_input_names = [tensor.name.split(":")[0].rsplit("/", 1)[-1] for tensor in frozen.inputs]
        if len(frozen_input_names) != len(names) or set(frozen_input_names) != set(names):
            raise RuntimeError("Frozen graph inputs include unexpected captures or renamed model inputs")
        for tensor, name in zip(frozen.inputs, frozen_input_names):
            if tensor.dtype != tf.float32 or tuple(tensor.shape.as_list()) != shapes[name]:
                raise RuntimeError("Frozen graph input shape/dtype differs from the source model")

        converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
        converter.optimizations = []
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        converter.target_spec.supported_types = [tf.float32]
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32
        converter.allow_custom_ops = False
        flatbuffer = converter.convert()

        # Publish only a complete FlatBuffer; its filename always labels untrained status.
        pending = output_path.with_suffix(output_path.suffix + ".pending")
        pending.write_bytes(flatbuffer)
        pending.replace(output_path)
        result.update({"conversion_succeeded": True, "file_size_bytes": len(flatbuffer),
                       "artifact_sha256": hashlib.sha256(flatbuffer).hexdigest()})

        # Check every serialized subgraph, not only interpreter-visible operators.
        from tensorflow.lite.python import schema_py_generated as schema
        serialized = schema.Model.GetRootAsModel(flatbuffer, 0)
        constant_float_buffers = set()
        variable_tensors = []
        for graph_index in range(serialized.SubgraphsLength()):
            graph = serialized.Subgraphs(graph_index)
            for tensor_index in range(graph.TensorsLength()):
                tensor = graph.Tensors(tensor_index)
                if tensor.IsVariable() or tensor.Type() == schema.TensorType.RESOURCE:
                    variable_tensors.append({"subgraph": graph_index, "tensor": tensor_index})
                buffer_index = tensor.Buffer()
                if (tensor.Type() == schema.TensorType.FLOAT32
                        and serialized.Buffers(buffer_index).DataLength() > 0):
                    constant_float_buffers.add(buffer_index)
        result["flatbuffer_constants"] = {
            "subgraphs": serialized.SubgraphsLength(), "variable_or_resource_tensors": variable_tensors,
            "float32_constant_buffer_count": len(constant_float_buffers),
            "float32_constant_buffer_bytes": sum(serialized.Buffers(i).DataLength() for i in constant_float_buffers),
            "inspection_api": "tensorflow.lite.python.schema_py_generated"}
        if variable_tensors or not constant_float_buffers:
            raise RuntimeError("TFLite weights must be stored in constant buffers with no variable/resource tensors")

        # Use builtin CPU kernels without delegate rewrites, so the reported operator
        # sequence describes the actual converted graph, rather than delegate nodes.
        interpreter = tf.lite.Interpreter(
            model_content=flatbuffer, num_threads=args.threads,
            experimental_op_resolver_type=
                tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        interpreter.allocate_tensors()
        result["interpreter"] = "tf.lite.Interpreter builtin CPU kernels; default delegates disabled"
        result["inputs"] = [tensor_description(x) for x in interpreter.get_input_details()]
        result["outputs"] = [tensor_description(x) for x in interpreter.get_output_details()]
        for description in result["inputs"] + result["outputs"]:
            if description["dtype"] != "float32" or description["quantization_scales"]:
                raise RuntimeError("Expected unquantized float32 model I/O")
            if -1 in description["shape_signature"] or description["shape"][0] != 1:
                raise RuntimeError("Exported I/O must have fixed shapes with batch 1")

        # TensorFlow exposes operator inspection through this private diagnostic API.
        # Fail explicitly if it changes rather than omitting the requested graph audit.
        if not hasattr(interpreter, "_get_ops_details"):
            raise RuntimeError("This TensorFlow runtime lacks operator inspection (_get_ops_details)")
        operators = [{"index": int(item["index"]), "op_name": item["op_name"],
                      "inputs": [int(x) for x in item["inputs"]],
                      "outputs": [int(x) for x in item["outputs"]]}
                     for item in interpreter._get_ops_details()]
        result["operators"] = operators
        result["op_counts"] = dict(sorted(Counter(x["op_name"] for x in operators).items()))
        result["op_list"] = sorted(result["op_counts"])
        result["op_inspection_api"] = "tf.lite.Interpreter._get_ops_details (private diagnostic API)"
        forbidden = {"CUSTOM", "DELEGATE", "VAR_HANDLE", "READ_VARIABLE", "ASSIGN_VARIABLE",
                     "QUANTIZE", "DEQUANTIZE"}
        if any(name in forbidden or name.startswith("Flex") for name in result["op_list"]):
            raise RuntimeError("Expected a frozen, unquantized builtin-only inference graph")

        signatures = interpreter.get_signature_list()
        result["signatures"] = signatures
        signature = signatures.get("serving_default")
        if signature:
            if set(signature["inputs"]) != set(names) or signature["outputs"] != ["surface_logits"]:
                raise RuntimeError("Converted named signature does not match the source model")
            runner = interpreter.get_signature_runner("serving_default")
            result["invocation_method"] = "serving_default named signature"

            def run_lite(payload):
                return runner(**payload)["surface_logits"]
        else:
            # Frozen ConcreteFunction conversion may omit SavedModel signatures.
            # Match tensor names explicitly; never rely on list order or shape alone.
            mapped_inputs = {}
            for detail in interpreter.get_input_details():
                short_name = detail["name"].split(":")[0].rsplit("/", 1)[-1]
                matches = [name for name in names
                           if short_name in (name, "serving_default_" + name)]
                if len(matches) != 1 or matches[0] in mapped_inputs:
                    raise RuntimeError("Cannot uniquely map TFLite input tensor name to source input: " + detail["name"])
                name = matches[0]
                if tuple(int(x) for x in detail["shape"]) != shapes[name]:
                    raise RuntimeError("Named TFLite input has an unexpected shape: " + name)
                mapped_inputs[name] = int(detail["index"])
            outputs = interpreter.get_output_details()
            if set(mapped_inputs) != set(names) or len(outputs) != 1:
                raise RuntimeError("Frozen TFLite graph input/output count mismatch")
            output_index = int(outputs[0]["index"])
            result["invocation_method"] = "explicit frozen input tensor-name mapping"
            result["input_tensor_indices"] = mapped_inputs
            result["output_tensor_index"] = output_index

            def run_lite(payload):
                for name, tensor_index in mapped_inputs.items():
                    interpreter.set_tensor(tensor_index, payload[name])
                interpreter.invoke()
                return interpreter.get_tensor(output_index)
        rng = np.random.default_rng(seed)
        checks = []
        for trial in range(args.trials):
            scale = (0.1, 1.0, 3.0)[trial % 3]
            payload = {name: rng.normal(0.0, scale, size=shape).astype(np.float32)
                       for name, shape in shapes.items()}
            reference = model([payload[name] for name in names], training=False).numpy()
            frozen_output = tf.nest.flatten(frozen(*[
                tf.convert_to_tensor(payload[name]) for name in frozen_input_names]))
            if len(frozen_output) != 1:
                raise RuntimeError("Frozen TensorFlow function must return one logits tensor")
            frozen_value = frozen_output[0].numpy()
            actual = run_lite(payload)
            if reference.shape != (1, 4) or actual.shape != (1, 4) or frozen_value.shape != (1, 4):
                raise RuntimeError("Expected four-class logits with shape (1, 4)")
            if not all(np.isfinite(value).all() for value in (reference, frozen_value, actual)):
                raise RuntimeError("Nonfinite logits in conversion smoke test")
            error = np.abs(reference.astype(np.float64) - actual.astype(np.float64))
            freezing_error = np.abs(reference.astype(np.float64) - frozen_value.astype(np.float64))
            checks.append({"trial": trial, "input_distribution": "synthetic independent Gaussian",
                           "input_stddev": scale, "max_abs_error": float(error.max()),
                           "mean_abs_error": float(error.mean()),
                           "tf_vs_frozen_max_abs_error": float(freezing_error.max()),
                           "freezing_allclose": bool(np.allclose(reference, frozen_value, atol=args.atol, rtol=args.rtol)),
                           "tf_logits": reference.tolist(), "tflite_logits": actual.tolist(),
                           "allclose": bool(np.allclose(reference, actual, atol=args.atol, rtol=args.rtol))})
        result["random_input_checks"] = checks
        result["max_abs_error"] = max(item["max_abs_error"] for item in checks)
        result["tf_vs_frozen_max_abs_error"] = max(item["tf_vs_frozen_max_abs_error"] for item in checks)
        result["numerical_agreement"] = all(item["allclose"] and item["freezing_allclose"] for item in checks)
        result["tolerances"] = {"atol": args.atol, "rtol": args.rtol}
        if not result["numerical_agreement"]:
            raise RuntimeError("TF vs TFLite logits exceeded the configured numerical tolerance")
        result["status"] = "passed"
    except Exception as error:
        result.update({"status": "failed", "error_type": type(error).__name__,
                       "error": str(error), "traceback": traceback.format_exc()})
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("Run this numerical verification only on the laboratory Linux host.")
    if args.trials < 1 or args.threads < 1 or not (0 <= args.atol < float("inf")) or not (0 <= args.rtol < float("inf")):
        parser.error("trials/threads must be positive and tolerances finite and nonnegative")
    args.output_dir = args.output_dir.expanduser().resolve()
    args.report = args.report.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "report_kind": MARKER, "trained": False, "status": "running",
        "warning": "UNTRAINED ARCHITECTURE SMOKE TEST ONLY. These .tflite files contain random weights, not trained inference weights.",
        "scope": "Builtin float32 operator conversion and synthetic-input TF/TFLite numerical agreement only",
        "not_evaluated": ["classification accuracy", "unknown rejection", "early stopping reliability",
                          "INT8 accuracy", "phone compatibility", "phone latency", "energy use"],
        "int8_calibration_performed": False, "real_recordings_used": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
        "script_sha256": sha256_file(Path(__file__)),
        "model_source_sha256": sha256_file(Path(__file__).with_name("mobile_model.py")),
        "models": [],
    }
    write_report(args.report, report)
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import numpy as np
        import tensorflow as tf
        import mobile_model
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(args.threads)
        tf.keras.mixed_precision.set_global_policy("float32")
        report.update({"tensorflow": tf.__version__, "keras": str(getattr(tf.keras, "__version__", "unknown")),
                       "numpy": np.__version__, "cpu_threads": args.threads})
        print(report["warning"], flush=True)
        for index, fusion in enumerate((False, True)):
            result = verify_candidate(tf, np, mobile_model, args, fusion=fusion, seed=args.seed + index)
            report["models"].append(result)
            write_report(args.report, report)
            print(f"{result['candidate']}: {result['status']}; bytes={result.get('file_size_bytes')}; "
                  f"max_abs_error={result.get('max_abs_error')}", flush=True)
        report["status"] = "passed" if all(x["status"] == "passed" for x in report["models"]) else "failed"
    except Exception as error:
        report.update({"status": "failed", "error_type": type(error).__name__,
                       "error": str(error), "traceback": traceback.format_exc()})
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_report(args.report, report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

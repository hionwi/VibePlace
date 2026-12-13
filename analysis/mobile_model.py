"""Candidate VibePlace architecture; run/build on the laboratory Linux host.

No trained weights are supplied. Inputs are prefix-only, training-normalized
log band power and timestamp-aligned, gravity-removed acceleration.
The same learned weights can be copied to four fixed-prefix deployment graphs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path


def build_model(audio_frames: int, accel_samples: int, *, fusion: bool = True):
    import tensorflow as tf
    k = tf.keras

    def conv(x, channels, kernel, stride, name):
        x = k.layers.Conv2D(channels, kernel, strides=stride, padding="same",
                            use_bias=False, name=name + "_conv")(x)
        x = k.layers.BatchNormalization(name=name + "_bn")(x)
        return k.layers.ReLU(max_value=6, name=name + "_relu")(x)

    def separable(x, channels, kernel, stride, name):
        x = k.layers.DepthwiseConv2D(kernel, strides=stride, padding="same",
                                     use_bias=False, name=name + "_dw")(x)
        x = k.layers.BatchNormalization(name=name + "_dw_bn")(x)
        x = k.layers.ReLU(max_value=6, name=name + "_dw_relu")(x)
        return conv(x, channels, (1, 1), (1, 1), name + "_pw")

    audio = k.Input((64, audio_frames, 1), name="audio_log_bands")
    a = conv(audio, 16, (3, 3), (2, 2), "audio_stem")
    a = separable(a, 24, (3, 3), (2, 2), "audio_ds1")
    a = separable(a, 32, (3, 3), (2, 1), "audio_ds2")
    a = separable(a, 48, (3, 3), (2, 1), "audio_ds3")
    # Pool time only: retaining coarse frequency location preserves resonances.
    a = k.layers.AveragePooling2D((1, int(a.shape[2])), name="audio_time_pool")(a)
    a = k.layers.Flatten(name="audio_frequency_flatten")(a)
    a = k.layers.Dense(64, activation="relu", name="audio_embedding")(a)
    inputs = [audio]
    features = [a]
    if fusion:
        accel = k.Input((1, accel_samples, 4), name="accel_dynamic")
        v = conv(accel, 16, (1, 5), (1, 2), "accel_stem")
        v = separable(v, 24, (1, 5), (1, 2), "accel_ds1")
        v = separable(v, 32, (1, 5), (1, 2), "accel_ds2")
        v = k.layers.AveragePooling2D((1, int(v.shape[2])), name="accel_time_pool")(v)
        v = k.layers.Flatten(name="accel_flatten")(v)
        v = k.layers.Dense(32, activation="relu", name="accel_embedding")(v)
        inputs.append(accel)
        features.append(v)
    # Measured prefix log RMS preserves level when spectral shape is normalized.
    level = k.Input((1,), name="audio_log_rms")
    inputs.append(level)
    features.append(level)
    x = k.layers.Concatenate(name="feature_fusion")(features)
    x = k.layers.Dense(64, activation="relu", name="fusion_embedding")(x)
    logits = k.layers.Dense(4, name="surface_logits")(x)
    return k.Model(inputs, logits, name="vibeplace_tiny_fusion" if fusion else "vibeplace_tiny_audio")


def model_spec(model):
    import tensorflow as tf
    macs = 0
    layers = []
    for layer in model.layers:
        count = 0
        out = layer.output.shape
        if isinstance(layer, tf.keras.layers.Conv2D):
            count = int(out[1]) * int(out[2]) * int(out[3]) * int(layer.input.shape[-1])
            count *= layer.kernel_size[0] * layer.kernel_size[1]
        elif isinstance(layer, tf.keras.layers.DepthwiseConv2D):
            count = int(out[1]) * int(out[2]) * int(out[3])
            count *= layer.kernel_size[0] * layer.kernel_size[1]
        elif isinstance(layer, tf.keras.layers.Dense):
            count = int(layer.input.shape[-1]) * layer.units
        macs += count
        layers.append({"name": layer.name, "output_shape": list(out),
                       "parameters": layer.count_params(), "conv_dense_macs": count})
    return {"name": model.name, "parameters_including_bn_state": model.count_params(),
            "conv_dense_macs": macs, "layers": layers,
            "note": "Analytical network MAC count only; excludes DSP, BN, activation, pooling and runtime overhead. Untrained architecture, not an accuracy or latency measurement."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise SystemExit("Run model validation on the laboratory Linux host.")
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    results = []
    reference_weights = {}
    for fusion in (False, True):
        for seconds in (0.5, 1.0, 2.0, 3.0):
            frames = (round(44100 * seconds) - 1024) // 441 + 1
            model = build_model(frames, round(200 * seconds), fusion=fusion)
            if fusion in reference_weights:
                model.set_weights(reference_weights[fusion])
            else:
                reference_weights[fusion] = model.get_weights()
            dummy = [tf.zeros((1, *inp.shape[1:]), dtype=tf.float32) for inp in model.inputs]
            output = model(dummy, training=False)
            if output.shape != (1, 4) or not bool(tf.reduce_all(tf.math.is_finite(output))):
                raise RuntimeError("Invalid forward output")
            spec = model_spec(model)
            spec.update({"prefix_seconds": seconds, "input_shapes": [list(t.shape) for t in model.inputs],
                         "forward_shape_verified": list(output.shape), "trained": False})
            results.append(spec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"host": platform.node(), "tensorflow": tf.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "models": results}, indent=2), encoding="utf-8")
    for item in results:
        print(item["name"], item["prefix_seconds"], item["parameters_including_bn_state"], item["conv_dense_macs"], flush=True)


if __name__ == "__main__":
    main()

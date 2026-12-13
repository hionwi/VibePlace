"""Check the two runtime implementations on the Linux research host."""
import argparse
import json
import os
import platform
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise SystemExit("Run on the laboratory Linux host.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import numpy as np
    import torch
    import tensorflow as tf
    from torch_mobile_model import TinyVibePlace, export_keras_weights
    from mobile_model import build_model
    torch.set_num_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    results = []
    for fusion in (False, True):
        model = TinyVibePlace(fusion=fusion).eval()
        # Non-default BN states check that export copies all inference state.
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.running_mean.uniform_(-0.2, 0.2)
                    module.running_var.uniform_(0.7, 1.3)
        for seconds, frames, samples in zip((.5, 1, 2, 3), (48, 98, 198, 298), (100, 200, 400, 600)):
            a = rng.normal(size=(3, 64, frames)).astype("float32")
            v = rng.normal(size=(3, samples, 4)).astype("float32")
            level = rng.normal(size=(3, 1)).astype("float32")
            keras = build_model(frames, samples, fusion=fusion)
            export_keras_weights(model, keras)
            keras = tf.keras.Model(keras.inputs, [keras.output, keras.get_layer("fusion_embedding").output])
            with torch.inference_mode():
                expected = model(torch.from_numpy(a), torch.from_numpy(v), torch.from_numpy(level), return_embedding=True)
            inputs = [a[..., None], v[:, None, :, :], level] if fusion else [a[..., None], level]
            actual = keras(inputs, training=False)
            errors = [float(np.max(np.abs(x.numpy()-y.numpy()))) for x, y in zip(expected, actual)]
            assert max(errors) < 1e-5, (fusion, seconds, errors)
            results.append(dict(fusion=fusion, seconds=seconds, max_abs_errors=errors))
            print(results[-1], flush=True)
    args.output.write_text(json.dumps(dict(host=platform.node(), torch=torch.__version__, tensorflow=tf.__version__, checks=results, passed=True), indent=2))


if __name__ == "__main__":
    main()

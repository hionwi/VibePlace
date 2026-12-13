"""Export the first-1.5-second-only FT64 checkpoint with its exact normalization.

Run on laboratory Linux. Full-cache parity checks conversion, not generalization.
The ONNX inputs are fixed DSP features; raw-signal DSP remains outside the graph.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

import surface_transformer
from surface_transformer import SurfaceTransformer


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


class NormalizedModel(nn.Module):
    def __init__(self, model, normalization):
        super().__init__()
        self.model = model
        self.names = (['audio', 'accel'] if model.uses_signals else [])
        if model.uses_tabular:
            self.names.append('tabular')
        for name in self.names:
            shape = {'audio': (1, 64, 1), 'accel': (1, 1, 4), 'tabular': (1, 108)}[name]
            self.register_buffer(name + '_mean', torch.tensor(normalization[name + '_mean'], dtype=torch.float32).reshape(shape))
            self.register_buffer(name + '_std', torch.tensor(normalization[name + '_std'], dtype=torch.float32).reshape(shape))

    def forward(self, *inputs):
        normalized = {name: torch.clamp((value - getattr(self, name + '_mean')) /
                                       getattr(self, name + '_std'), -8.0, 8.0)
                      for name, value in zip(self.names, inputs)}
        return self.model(normalized.get('audio'), normalized.get('accel'), normalized.get('tabular'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if platform.system() != 'Linux':
        raise RuntimeError('Run numerical export checks on laboratory Linux')
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError('Export directory must be new or empty')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.enabled = False
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if (checkpoint.get('required_duration_seconds') != 1.5 or
            checkpoint['architecture']['required_duration_seconds'] != 1.5 or
            checkpoint.get('input_interval_seconds') != [0, 1.5]):
        raise RuntimeError('Checkpoint does not declare the first-1.5-second [0,1.5] feature contract')
    if sha256(surface_transformer.__file__) != checkpoint['source_hashes']['surface_transformer.py']:
        raise RuntimeError('Active architecture differs from trained source')
    if sha256(args.cache / 'manifest.json') != checkpoint['cache_manifest_sha256']:
        raise RuntimeError('Export cache differs from trained source')
    # Normalization and model weights come only from the specified new checkpoint.
    if checkpoint['normalization_clip'] != 8.0:
        raise RuntimeError('Unexpected normalization clipping contract')
    model = SurfaceTransformer(checkpoint['model_config'])
    if model.config != surface_transformer.preset_config('ft64'):
        raise RuntimeError('Expected the frozen FT64 architecture')
    model.load_state_dict(checkpoint['state_dict'])
    wrapped = NormalizedModel(model, checkpoint['normalization']).eval()
    manifest = json.loads((args.cache / 'manifest.json').read_text())
    if (manifest.get('status') != 'complete' or manifest.get('duration_seconds') != 1.5 or
            manifest.get('record_count') != 27999 or manifest.get('input_interval_seconds') != [0, 1.5] or
            manifest.get('segment_offsets_seconds') != [0]):
        raise RuntimeError('Expected the complete 27,999-record first-1.5-second-only cache')
    if manifest['classes'] != checkpoint['class_order']:
        raise RuntimeError('Export class order differs from checkpoint')
    for name in wrapped.names:
        if sha256(args.cache / (name + '.npy')) != manifest['arrays'][name]['sha256']:
            raise RuntimeError('Export array hash mismatch: ' + name)
    arrays = {name: np.load(args.cache / (name + '.npy'), mmap_mode='r') for name in wrapped.names}
    if wrapped.names != ['tabular'] or arrays['tabular'].shape != (27999, 108) or arrays['tabular'].dtype != np.float32:
        raise RuntimeError('Expected exactly 27,999 float32 vectors of 108 first-1.5-second features')
    example = tuple(torch.from_numpy(np.array(arrays[name][:1])) for name in wrapped.names)
    exported = args.output / 'vibeplace_transformer_first_1500ms_fp32.onnx'
    torch.onnx.export(wrapped, example, str(exported), input_names=wrapped.names,
                      output_names=['logits'], opset_version=17, dynamo=False,
                      external_data=False,
                      dynamic_axes={name: {0: 'batch'} for name in [*wrapped.names, 'logits']})
    graph = onnx.load(str(exported))
    onnx.checker.check_model(graph, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(exported), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    names = [entry.name for entry in session.get_inputs()]
    if names != wrapped.names:
        raise RuntimeError('Exported input contract mismatch')
    max_error, absolute_error, elements, agreements, count = 0.0, 0.0, 0, 0, 0
    allclose = True
    predictions = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, manifest['record_count'], 128):
            values = {name: np.array(arrays[name][start:start + 128]) for name in names}
            source = wrapped(*(torch.from_numpy(values[name]) for name in names)).numpy()
            actual = session.run(['logits'], values)[0]
            if source.shape != actual.shape or not np.isfinite(source).all() or not np.isfinite(actual).all():
                raise RuntimeError('Invalid exported logits')
            error = np.abs(source.astype(np.float64) - actual.astype(np.float64))
            max_error = max(max_error, float(error.max()))
            absolute_error += float(error.sum())
            elements += error.size
            agreements += int(np.sum(source.argmax(1) == actual.argmax(1)))
            count += len(source)
            allclose = allclose and bool(np.allclose(source, actual, rtol=1e-4, atol=1e-4))
            predictions.append(actual.argmax(1))
    parity = {'records': count, 'argmax_agreement_count': agreements,
              'argmax_agreement': agreements / count, 'allclose': allclose,
              'absolute_tolerance': 1e-4, 'relative_tolerance': 1e-4,
              'max_absolute_logit_error': max_error,
              'mean_absolute_logit_error': absolute_error / elements,
              'seconds': time.perf_counter() - started,
              'scope': 'Numerical conversion parity on all cached rows; no independent test claim'}
    write_json(args.output / 'parity.json', parity)
    if count != 27999 or not allclose or agreements != count:
        raise RuntimeError('FP32 export parity did not meet predeclared exact-class agreement')
    payload = {name: np.array(arrays[name][:1]) for name in names}
    for _ in range(30):
        session.run(['logits'], payload)
    durations = []
    for _ in range(200):
        start = time.perf_counter_ns()
        session.run(['logits'], payload)
        durations.append((time.perf_counter_ns() - start) / 1e6)
    cpu_model = next((line.split(':', 1)[1].strip() for line in
                      Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')), '')
    model_configuration = dict(checkpoint['architecture'])
    model_configuration['required_duration_seconds'] = 1.5
    model_configuration['input_interval_seconds'] = [0, 1.5]
    model_configuration['mobile_status'] = ('FP32 ONNX graph and full-cache numerical parity verified on laboratory CPU; '
                                            'Android raw-signal DSP parity and actual-phone inference remain unverified')
    package = {'status': 'complete', 'model': exported.name, 'sha256': sha256(exported),
               'file_bytes': exported.stat().st_size, 'precision': 'float32',
               'checkpoint_sha256': sha256(args.checkpoint),
               'cache_manifest_sha256': sha256(args.cache / 'manifest.json'),
               'classes': manifest['classes'], 'model_configuration': model_configuration,
               'duration_seconds': 1.5, 'input_interval_seconds': [0, 1.5],
               'segment_offsets_seconds': [0], 'export_parity_record_count': 27999,
               'inputs': [{'name': item.name, 'shape': item.shape, 'dtype': item.type}
                          for item in session.get_inputs()],
               'output': {'name': 'logits', 'shape': ['batch', 7],
                          'decision': 'Argmax; this classifier has no calibrated unknown rejection'},
               'normalization': 'Training-fitted mean/std and clipping embedded inside the ONNX graph',
               'input_signal_processing': manifest['preprocessing'],
               'required_inputs': 'Unstandardized DSP features in manifest order; never normalize twice',
               'operator_types': sorted(set(node.op_type for node in graph.graph.node)),
               'parity': parity,
               'environment': {'hostname': socket.gethostname(), 'platform': platform.platform(),
                               'cpu_model': cpu_model, 'torch': torch.__version__,
                               'onnx': onnx.__version__, 'onnxruntime': ort.__version__},
               'lab_cpu_latency': {'threads': 2, 'warmups': 30, 'runs': 200, 'batch': 1,
                                   'mean_ms': float(np.mean(durations)),
                                   'median_ms': float(np.median(durations)),
                                   'p95_ms': float(np.percentile(durations, 95)),
                                   'scope': 'Model only; excludes raw DSP and 1.5-second measurement; not measured on a phone'},
               'android_status': 'ONNX prototype verified on laboratory CPU; Android DSP parity and actual-device inference pending',
               'mobile_status': model_configuration['mobile_status'],
               'accuracy_scope': ('All-data deployment checkpoint has no independent test accuracy; grouped out-of-fold '
                                  'predictions evaluate the training procedure on the previously inspected dataset'),
               'capture_scope': ('Features use only the request-aligned first 1.5 seconds of planned three-second recordings; '
                                 'actual stop-at-1.5-second capture and end-to-end phone latency remain unmeasured'),
               'exporter_sha256': sha256(__file__)}
    write_json(args.output / 'model_package.json', package)
    write_json(args.output / 'normalization.json', checkpoint['normalization'])
    print(json.dumps({'status': 'complete', 'bytes': exported.stat().st_size,
                      'parity': parity, 'lab_cpu_latency': package['lab_cpu_latency']}), flush=True)


if __name__ == '__main__':
    main()

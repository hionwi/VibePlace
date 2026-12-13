"""Matched FT64/3s control for the segment experiment; no prior weights reused."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil

import numpy as np
import torch

import surface_transformer
import train_surface_transformer as base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-cache', required=True, type=Path)
    parser.add_argument('--prior-run', required=True, type=Path)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if platform.system() != 'Linux':
        raise RuntimeError('Run experiments on the laboratory Linux host')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    prior = base.read_json(args.prior_run / 'run.json')
    old_protocol = args.prior_run / 'sources' / 'transformer_protocol_20261007.json'
    if base.digest(old_protocol) != prior['protocol_sha256']:
        raise RuntimeError('Prior protocol hash mismatch')
    for module in (base, surface_transformer):
        if base.digest(module.__file__) != prior['source_hashes'][Path(module.__file__).name]:
            raise RuntimeError('Changed prior training implementation')
    arrays, records, manifest, cache_hashes = base.load_cache(args.parent_cache, base.read_json(old_protocol))
    if cache_hashes != prior['cache_hashes']:
        raise RuntimeError('Parent cache differs from prior frozen experiment')
    source_hashes = {Path(path).name: base.digest(path) for path in
                     (Path(__file__), Path(base.__file__), Path(surface_transformer.__file__), args.protocol)}
    payload = {'version': 'vibeplace-fixed-ft64-3s-control-v1', 'source_hashes': source_hashes,
               'cache_hashes': cache_hashes, 'prior_run_signature': prior['run_signature'],
               'settings': base.SETTINGS, 'candidate': 'ft64'}
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    provenance = {'run_signature': signature, 'source_hashes': source_hashes, 'cache_hashes': cache_hashes,
                  'protocol_sha256': base.digest(args.protocol), 'cache_manifest_sha256': cache_hashes['manifest.json']}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'run.json').exists():
        if base.read_json(args.output / 'run.json')['run_signature'] != signature:
            raise RuntimeError('Refusing to overwrite different control run')
    else:
        base.write_json(args.output / 'run.json', {**payload, **provenance, 'created_at_utc': base.now(),
                                                  'historical_test_exposure': True,
                                                  'description': 'Fixed prior-deployment FT64; reuse only prior inner epoch evidence, fresh outer models'})
    sources = args.output / 'sources'
    sources.mkdir(exist_ok=True)
    for path in (Path(__file__), Path(base.__file__), Path(surface_transformer.__file__), args.protocol):
        destination = sources / path.name
        if destination.exists() and base.digest(destination) != base.digest(path):
            raise RuntimeError('Frozen control source changed')
        if not destination.exists():
            shutil.copyfile(path, destination)
    bank = base.FeatureBank(arrays, torch.device('cuda'))
    y, groups, pose = (np.asarray(arrays[name]) for name in ('y', 'groups', 'pose'))
    for outer in range(4):
        evidence = []
        for inner in range(4):
            if inner == outer:
                continue
            directory = args.prior_run / f'outer_{outer}' / f'inner_{inner}' / 'ft64'
            if not base.verify_marker(directory, 'COMPLETED.json', prior['run_signature']):
                raise RuntimeError('Missing frozen inner evidence')
            result = base.read_json(directory / 'result.json')
            evidence.append({'outer_pose': outer, 'inner_pose': inner, 'best_epoch': result['best_epoch'],
                             'validation_metrics': result['validation_metrics'],
                             'result_path': str(directory / 'result.json'),
                             'result_sha256': base.digest(directory / 'result.json')})
        selection = {'outer_pose': outer, 'selected_candidate': 'ft64',
                     'refit_epochs': int(math.ceil(float(np.median([r['best_epoch'] for r in evidence])))),
                     'final_seed': 20261007 + outer * 100 + 99,
                     'inner_epoch_evidence': evidence, 'outer_test_evaluated': False,
                     'architecture_selection': 'Fixed before this duration comparison; prior deployed architecture', **provenance}
        directory = args.output / f'outer_{outer}'
        directory.mkdir(exist_ok=True)
        path = directory / 'selection.json'
        if path.exists() and base.read_json(path) != selection:
            raise RuntimeError('Control selection changed')
        base.write_json(path, selection)
        norm = base.fit_normalization(arrays, np.flatnonzero(pose != outer))
        base.refit_outer(args, outer, selection, arrays, bank, norm, provenance)
    artifacts = {}
    for outer in range(4):
        directory = args.output / f'outer_{outer}'
        if not base.verify_marker(directory, 'REFIT_COMPLETED.json', signature):
            raise RuntimeError('Missing fresh outer refit')
        artifacts[str(outer)] = {name: base.digest(directory / name) for name in ['final.pt', 'selection.json']}
    seal = args.output / 'FINAL_MODELS_SEALED.json'
    if not seal.exists():
        base.write_json(seal, {'sealed_at_utc': base.now(), 'outer_test_evaluated': False,
                              'artifacts': artifacts, **provenance})
    if base.verify_marker(args.output, 'COMPLETED.json', signature):
        print('CONTROL_ALREADY_COMPLETE', flush=True)
        return
    logits = np.zeros((len(y), 7), dtype=np.float32)
    coverage = np.zeros(len(y), dtype=np.int64)
    folds = []
    for outer in range(4):
        directory = args.output / f'outer_{outer}'
        checkpoint = torch.load(directory / 'final.pt', map_location='cpu', weights_only=True)
        model = surface_transformer.SurfaceTransformer(checkpoint['model_config']).cuda()
        model.load_state_dict(checkpoint['state_dict'])
        bank.set_normalization({k: np.asarray(v, np.float32) for k, v in checkpoint['normalization'].items()})
        test = np.flatnonzero(pose == outer)
        score, values = base.evaluate(model, bank, test, y, groups)
        logits[test] = values
        coverage[test] += 1
        np.savez_compressed(directory / 'test_outputs.npz', indices=test, y=y[test], groups=groups[test],
                            pose=pose[test], logits=values, prediction=values.argmax(1))
        folds.append({'outer_pose': outer, 'candidate': 'ft64', 'epochs': checkpoint['epochs'], 'metrics': score})
        print('CONTROL_OUTER', outer, score['group_balanced_accuracy'], flush=True)
        del model
    if not np.all(coverage == 1):
        raise RuntimeError('Control OOF coverage failure')
    np.savez_compressed(args.output / 'oof_predictions.npz', indices=np.arange(len(y)), y=y, groups=groups,
                        pose=pose, logits=logits, prediction=logits.argmax(1))
    report = {'status': 'complete', 'duration_seconds': 3.0, 'candidate': 'ft64', 'class_order': manifest['classes'],
              'primary': base.metrics(y, logits, groups), 'folds': folds, **provenance,
              'comparison_scope': 'Matched architecture and pose folds; previously evaluated dataset reused for follow-up experiment'}
    base.write_json(args.output / 'metrics.json', report)
    base.marker(args.output, 'COMPLETED.json', signature,
                ['metrics.json', 'oof_predictions.npz', 'FINAL_MODELS_SEALED.json', 'run.json'] +
                [f'outer_{o}/test_outputs.npz' for o in range(4)])
    print('CONTROL_COMPLETE', report['primary']['group_balanced_accuracy'], flush=True)


if __name__ == '__main__':
    main()

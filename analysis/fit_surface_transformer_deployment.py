"""Fresh all-group deployment refit, selected entirely from saved inner scores."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

import train_surface_transformer as training
import surface_transformer
from surface_transformer import SurfaceTransformer, preset_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if platform.system() != 'Linux':
        raise RuntimeError('Run training on laboratory Linux')
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError('Deployment directory must be new or empty')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    protocol = training.read_json(args.protocol)
    training.validate_protocol(protocol)
    run = training.read_json(args.run / 'run.json')
    signature = run['run_signature']
    # Require completed, immutable outer models; do not read outer test scores.
    training.seal_final_models(argparse.Namespace(output=args.run), signature)
    if run['protocol_sha256'] != training.digest(args.protocol):
        raise RuntimeError('Protocol changed after nested training')
    for filename, digest in run['source_hashes'].items():
        path = args.run / 'sources' / filename
        if training.digest(path) != digest:
            raise RuntimeError('Frozen training source changed: ' + filename)
    if training.digest(Path(training.__file__)) != run['source_hashes']['train_surface_transformer.py']:
        raise RuntimeError('Active trainer differs from immutable nested experiment')
    if training.digest(Path(surface_transformer.__file__)) != run['source_hashes']['surface_transformer.py']:
        raise RuntimeError('Active architecture differs from immutable nested experiment')
    candidates = []
    for candidate in training.CANDIDATES:
        jobs = []
        for outer in range(4):
            for inner in range(4):
                if inner == outer:
                    continue
                directory = args.run / f'outer_{outer}' / f'inner_{inner}' / candidate
                if not training.verify_marker(directory, 'COMPLETED.json', signature):
                    raise RuntimeError('Incomplete inner selection evidence')
                jobs.append(training.read_json(directory / 'result.json'))
        candidates.append({'candidate': candidate,
                           'mean_group_accuracy': float(np.mean([r['validation_metrics']['group_balanced_accuracy'] for r in jobs])),
                           'mean_group_cross_entropy': float(np.mean([r['validation_metrics']['group_balanced_cross_entropy'] for r in jobs])),
                           'parameter_count': jobs[0]['parameter_count'],
                           'best_inner_epochs': [r['best_epoch'] for r in jobs]})
    winner = min(candidates, key=lambda r: (-r['mean_group_accuracy'], r['mean_group_cross_entropy'],
                                          r['parameter_count'], r['candidate']))
    epochs = int(math.ceil(float(np.median(winner['best_inner_epochs']))))
    seed = protocol['deployment']['seed']
    if seed != 20261407:
        raise RuntimeError('Unexpected deployment seed')
    arrays, records, manifest, hashes = training.load_cache(args.cache, protocol)
    if hashes != run['cache_hashes']:
        raise RuntimeError('Deployment cache differs from nested experiment')
    args.output.mkdir(parents=True, exist_ok=True)
    selection = {'candidates': candidates, 'selected_candidate': winner['candidate'],
                 'refit_epochs': epochs, 'seed': seed, 'selection_inputs': '48 saved inner results only',
                 'outer_test_scores_used': False, 'source_run_signature': signature,
                 'protocol_sha256': training.digest(args.protocol),
                 'deployment_script_sha256': training.digest(__file__)}
    training.write_json(args.output / 'selection.json', selection)
    train = np.arange(len(records))
    groups = np.asarray(arrays['groups'])
    norm = training.fit_normalization(arrays, train)
    np.savez(args.output / 'normalization.npz', **norm)
    bank = training.FeatureBank(arrays, torch.device('cuda'))
    bank.set_normalization(norm)
    training.seed_everything(seed)
    model = SurfaceTransformer(preset_config(winner['candidate'])).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=training.SETTINGS['learning_rate'],
                                  weight_decay=training.SETTINGS['weight_decay'])
    rng = np.random.default_rng(seed)
    weights = training.group_weights(groups)
    history = []
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        loss = training.train_epoch(model, optimizer, bank, train, weights, rng)
        row = {'epoch': epoch, 'training_loss': loss, 'seconds': time.monotonic() - start}
        history.append(row)
        training.write_json(args.output / 'history.json', history)
        print('DEPLOYMENT', winner['candidate'], row, flush=True)
    provenance = {key: run[key] for key in ('run_signature', 'source_hashes', 'cache_hashes',
                                            'protocol_sha256', 'cache_manifest_sha256')}
    split = {'train_indices': train.tolist(), 'train_groups': np.unique(groups).tolist(),
             'test_indices': [], 'test_groups': []}
    checkpoint = training.make_checkpoint(model, norm, split, provenance, seed, epochs,
                                          candidate=winner['candidate'], role='all_data_deployment',
                                          independent_test_accuracy=None,
                                          deployment_selection_sha256=training.digest(args.output / 'selection.json'))
    training.save_torch(args.output / 'model.pt', checkpoint)
    training.marker(args.output, 'COMPLETED.json', signature,
                    ['model.pt', 'selection.json', 'history.json', 'normalization.npz'],
                    independent_test_claim=False)
    print('DEPLOYMENT_COMPLETE', winner['candidate'], epochs, model.learned_parameter_count(), flush=True)


if __name__ == '__main__':
    main()

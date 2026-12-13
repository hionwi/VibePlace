"""Independent checks of grouped one-second FT64 outputs; run on lab Linux."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import platform
import zipfile

import numpy as np
import torch


CLASSES = ['bed', 'clothes', 'computerIron', 'desk', 'plasticChair', 'sofa', 'stone']


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def marker(directory, filename, signature):
    value = read(directory / filename)
    require(value['status'] == 'complete' and value['run_signature'] == signature,
            'Incomplete or different-run marker: ' + str(directory / filename))
    for name, digest in value['files'].items():
        require(sha(directory / name) == digest, 'Artifact hash mismatch: ' + str(directory / name))
    return value


def cache(directory):
    manifest = read(directory / 'manifest.json')
    require(manifest['status'] == 'complete', 'Cache is incomplete')
    for filename, key in [('records.json', 'records_sha256'), ('exclusions.json', 'exclusions_sha256')]:
        require(sha(directory / filename) == manifest[key], 'Cache metadata hash mismatch: ' + filename)
    arrays = {}
    for name, info in manifest['arrays'].items():
        path = directory / info['file']
        require(path.resolve().parent == directory.resolve(), 'Array path outside cache')
        require(sha(path) == info['sha256'], 'Cache hash mismatch: ' + name)
        value = np.load(path, mmap_mode='r', allow_pickle=False)
        require(list(value.shape) == info['shape'] and str(value.dtype) == info['dtype'],
                'Cache shape/dtype mismatch: ' + name)
        arrays[name] = value
    return manifest, arrays


def raw_dsp_check(args, manifest, arrays):
    """Sample alignment independently; reuse only the pre-existing fixed DSP."""
    import probe_baselines as dsp
    require(sha(dsp.__file__) == manifest['source_code_sha256']['probe_baselines.py'], 'Fixed DSP source changed')
    parent_dir = args.parent_cache or Path(manifest['parent_cache'])
    require(sha(parent_dir / 'manifest.json') == manifest['parent_cache_manifest_sha256'], 'Raw-check parent manifest mismatch')
    require(sha(parent_dir / 'records.json') == manifest['parent_cache_records_sha256'], 'Raw-check parent records mismatch')
    parents = read(parent_dir / 'records.json')
    records = read(args.cache / 'records.json')
    raw_root = args.data_root or Path(manifest['data_root'])
    require(manifest['preprocessing']['tabular']['columns'] == dsp.audio_feature_names() + dsp.accel_feature_names(),
            'Fixed 72 audio + 36 acceleration feature order mismatch')
    checked, max_error = [], 0.0
    for group in range(28):
        indices = [i for i, row in enumerate(parents) if row['group'] == group]
        chosen = [indices[0], indices[len(indices) // 2], indices[-1]]
        archive_name = parents[chosen[0]]['raw_archive_name']
        archive_path = raw_root / archive_name
        require(sha(archive_path) == manifest['sourcehashes'][archive_name], 'Raw source archive hash mismatch')
        with zipfile.ZipFile(archive_path) as archive:
            for p in chosen:
                row = parents[p]
                record_id = row['record_id']
                metadata = json.loads(dsp.member_bytes(archive, record_id + '/metadata.json').decode('utf-8-sig'))
                signal, rate = dsp.read_audio(archive, record_id + '/audio.wav')
                require(rate == 44100, 'Raw-check sample rate mismatch')
                anchor = math.ceil(metadata['timing']['excitation_request_frame_estimate'])
                onset = metadata['timing']['excitation_request_boottime_ns']
                times, xyz = dsp.read_accelerometer(archive, record_id + '/accelerometer.csv', onset)
                for segment in range(3):
                    index = 3 * p + segment
                    start, end = anchor + 44100 * segment, anchor + 44100 * (segment + 1)
                    require(len(signal[start:end]) == 44100, 'Raw audio segment coverage mismatch')
                    visible = (times >= segment) & (times < segment + 1)
                    # Filter before calling the old prefix DSP, independently of
                    # the cache builder's shift-then-filter route.
                    acceleration, _ = dsp.accel_features(times[visible] - segment, xyz[visible], 1.0)
                    expected = np.concatenate((dsp.audio_features(signal[start:end], rate), acceleration)).astype(np.float32)
                    actual = np.asarray(arrays['tabular'][index])
                    require(np.allclose(actual, expected, rtol=1e-6, atol=1e-6), 'Raw segmentation/DSP mismatch: ' + str(index))
                    max_error = max(max_error, float(np.abs(actual - expected).max()))
                    child = records[index]
                    require(child['parent_index'] == p and child['parent_record_id'] == record_id and child['segment_index'] == segment,
                            'Raw-check child/parent identity mismatch')
                    require(child['audio_start_frame'] == start and child['audio_end_frame_exclusive'] == end,
                            'Audio boundary metadata mismatch')
                    require(child['accelerometer_start_boottime_ns_inclusive'] == onset + segment * 1000000000 and
                            child['accelerometer_end_boottime_ns_exclusive'] == onset + (segment + 1) * 1000000000,
                            'Acceleration boundary metadata mismatch')
                checked.append({'group': group, 'parent_index': p, 'parent_record_id': record_id})
    require(len(checked) == 84, 'Unexpected raw-check parent coverage')
    return {'parents': 84, 'segments': 252, 'selection': 'First, middle and last retained parent in each physical group',
            'max_feature_absolute_error': max_error, 'checked_parents': checked,
            'scope': 'Independent segment bounds and parent alignment; unchanged acoustic and xyz-acceleration feature functions reused'}


def scores(labels, logits, groups):
    labels, groups, logits = np.asarray(labels), np.asarray(groups), np.asarray(logits, np.float64)
    require(logits.shape == (len(labels), 7) and np.isfinite(logits).all(), 'Invalid prediction logits')
    pred = logits.argmax(1)
    correct = pred == labels
    matrix = np.zeros((7, 7), dtype=np.int64)
    np.add.at(matrix, (labels, pred), 1)
    support = matrix.sum(1)
    shifted = logits - logits.max(1, keepdims=True)
    losses = np.log(np.exp(shifted).sum(1)) - shifted[np.arange(len(labels)), labels]
    group_ids = np.unique(groups)
    group_accuracy = [float(correct[groups == group].mean()) for group in group_ids]
    return {
        'records': len(labels), 'groups': len(group_ids),
        'accuracy': float(correct.mean()), 'micro_accuracy': float(correct.mean()),
        'group_balanced_accuracy': float(np.mean(group_accuracy)),
        'group_balanced_cross_entropy': float(np.mean([losses[groups == group].mean() for group in group_ids])),
        'macro_class_recall': float(np.mean(matrix.diagonal()[support > 0] / support[support > 0])),
        'confusion_matrix': matrix.tolist(),
        'per_group_accuracy': {str(int(group)): accuracy for group, accuracy in zip(group_ids, group_accuracy)},
    }


def compare_scores(actual, expected, label):
    for name in ('accuracy', 'micro_accuracy', 'group_balanced_accuracy',
                 'group_balanced_cross_entropy', 'macro_class_recall'):
        if name in expected:
            require(math.isclose(actual[name], expected[name], abs_tol=2e-7, rel_tol=2e-6),
                    f'{label}: {name} mismatch {actual[name]} / {expected[name]}')
    if 'confusion_matrix' in expected:
        require(actual['confusion_matrix'] == expected['confusion_matrix'], label + ': confusion mismatch')
    if 'records' in expected:
        require(actual['records'] == expected['records'], label + ': record-count mismatch')


def norm_check(features, indices, saved, label):
    """Independent, centered two-pass population moments on declared train rows."""
    total = np.zeros(108, np.float64)
    for start in range(0, len(indices), 1024):
        value = np.asarray(features[indices[start:start + 1024]], np.float64)
        require(np.isfinite(value).all(), 'Nonfinite training features')
        total += value.sum(0)
    mean = total / len(indices)
    deviation = np.zeros(108, np.float64)
    for start in range(0, len(indices), 1024):
        value = np.asarray(features[indices[start:start + 1024]], np.float64)
        deviation += ((value - mean) ** 2).sum(0)
    std = np.maximum(np.sqrt(deviation / len(indices)), 1e-6)
    differences = {}
    for key, value in [('tabular_mean', mean), ('tabular_std', std)]:
        actual = np.asarray(saved[key], np.float64)
        require(actual.shape == (108,), label + ': norm shape mismatch')
        require(np.allclose(actual, value, rtol=2e-5, atol=2e-6), label + ': train-only ' + key + ' mismatch')
        differences[key] = float(np.max(np.abs(actual - value)))
    require(set(saved) == {'tabular_mean', 'tabular_std'}, label + ': normalization includes unexpected inputs')
    return differences


def check_checkpoint(path, signature, train, validation, test, groups, config, duration=1.0):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    require(ck['run_signature'] == signature, 'Checkpoint run signature mismatch')
    require(ck['model_config'] == config, 'Checkpoint differs from fixed FT64 config')
    require(ck['class_order'] == CLASSES, 'Checkpoint class order mismatch')
    split = ck['split']
    require(split['train_indices'] == train.tolist(), 'Checkpoint train split mismatch')
    require(split['train_groups'] == np.unique(groups[train]).tolist(), 'Checkpoint train groups mismatch')
    if validation is not None:
        require(split['validation_indices'] == validation.tolist(), 'Checkpoint validation split mismatch')
        require(split['excluded_outer_indices'] == test.tolist(), 'Checkpoint excluded test rows mismatch')
    else:
        require(split['test_indices'] == test.tolist(), 'Checkpoint test split mismatch')
    require(ck.get('required_duration_seconds', ck.get('architecture', {}).get('required_duration_seconds')) == duration,
            'Checkpoint duration is incorrect')
    require(ck['optimizer_steps'] == ck['epochs'] * math.ceil(len(train) / 128), 'Optimizer-step accounting mismatch')
    return ck


def prediction_file(path, expected_indices, labels, groups, parent, segment):
    with np.load(path, allow_pickle=False) as payload:
        require(np.array_equal(payload['indices'], expected_indices), 'Prediction row order/coverage mismatch')
        require(np.array_equal(payload['y'], labels[expected_indices]), 'Saved labels differ from immutable cache')
        require(np.array_equal(payload['groups'], groups[expected_indices]), 'Saved group IDs differ from cache')
        for name, expected in [('parent_index', parent), ('segment_index', segment)]:
            require(name in payload and np.array_equal(payload[name], expected[expected_indices]),
                    'Prediction provenance mismatch: ' + name)
        logits = payload['logits'].copy()
        if 'prediction' in payload:
            require(np.array_equal(payload['prediction'], logits.argmax(1)), 'Saved prediction is not argmax(logits)')
    return logits


def verify(args):
    protocol, run = read(args.protocol), read(args.run / 'run.json')
    signature = run['run_signature']
    require(run['protocol_sha256'] == sha(args.protocol), 'Protocol hash differs from training')
    for name, digest in run['source_hashes'].items():
        require(sha(args.run / 'sources' / name) == digest, 'Frozen source mismatch: ' + name)
    marker(args.run, 'COMPLETED.json', signature)
    seal = read(args.run / 'FINAL_MODELS_SEALED.json')
    require(seal['run_signature'] == signature and seal['inner_jobs_complete'] == 12 and seal['outer_refits_complete'] == 4
            and seal['outer_tests_evaluated_at_sealing'] is False, 'Incomplete outer-test seal')
    for outer, artifacts in seal['outer_artifacts'].items():
        for name, digest in artifacts.items():
            require(sha(args.run / ('outer_' + outer) / name) == digest, 'Sealed outer artifact changed')
    manifest, arrays = cache(args.cache)
    for filename, digest in run['cache_hashes'].items():
        require(sha(args.cache / filename) == digest, 'Run/cache mismatch: ' + filename)
    x = arrays['tabular']
    y, groups, pose, parent, segment = [np.asarray(arrays[k]) for k in
                                      ('y', 'groups', 'pose', 'parent_index', 'segment_index')]
    n = len(y)
    require(x.shape == (83997, 108) and n == 83997, 'Expected 83997 one-second feature rows')
    require(np.array_equal(groups, 4 * y + pose) and set(np.unique(groups)) == set(range(28)), 'Group mapping mismatch')
    require(manifest['classes'] == CLASSES and manifest['duration_seconds'] == 1.0, 'Cache class/duration mismatch')
    require(manifest['parent_exclusion_counts'] == {'audio_read_stall': 1} and not manifest['exclusions'], 'Exclusions changed')
    require(manifest['parent_exclusions'][0]['record_id'] == '20260926T212624035Z_c32dfaf3-fbe2-4f25-8249-71749839a0bf',
            'Excluded parent differs from protocol')
    for group in range(28):
        require(int(np.sum(groups == group)) == (2997 if group == 0 else 3000), 'Unexpected physical group size')
    require(np.array_equal(np.unique(parent), np.arange(27999)), 'Parent IDs are incomplete')
    require(set(np.unique(segment)) == {0, 1, 2}, 'Unexpected segment IDs')
    order = np.lexsort((segment, parent))
    require(np.array_equal(parent[order], np.repeat(np.arange(27999), 3)), 'Every parent must have three segments')
    require(np.array_equal(segment[order], np.tile(np.arange(3), 27999)), 'Duplicate or missing parent segment')
    for name, value in [('class', y), ('group', groups), ('pose', pose)]:
        rows = value[order].reshape(27999, 3)
        require(np.all(rows == rows[:, :1]), 'A parent crosses ' + name + ' assignments')
    expected_config = {**protocol['frozen_search_space']['common'], **protocol['frozen_search_space']['presets']['ft64']}
    require(expected_config['variant'] == 'ft' and expected_config['tabular_features'] == 108, 'Unexpected model inputs')
    audit_jobs, fold_logits = [], []
    coverage = np.zeros(n, np.int32)
    combined = np.empty((n, 7), np.float32)
    for outer in range(4):
        root = args.run / f'outer_{outer}'
        test = np.flatnonzero(pose == outer)
        best_epochs = []
        for inner in range(4):
            if inner == outer:
                continue
            directory = root / f'inner_{inner}' / 'ft64'
            completion = marker(directory, 'COMPLETED.json', signature)
            require(completion['completed_at_utc'] <= seal['sealed_at_utc'], 'Inner job completed after test seal')
            result, history = read(directory / 'result.json'), read(directory / 'history.json')
            train, validation = np.flatnonzero((pose != outer) & (pose != inner)), np.flatnonzero(pose == inner)
            require(len(np.unique(groups[train])) == 14, 'Inner training group count mismatch')
            require(not (set(parent[train]) & set(parent[validation]) or set(parent[train]) & set(parent[test])
                         or set(parent[validation]) & set(parent[test])), 'Parent train/validation/test leakage')
            best = min(history, key=lambda row: (-row['validation_metrics']['group_balanced_accuracy'],
                                                row['validation_metrics']['group_balanced_cross_entropy'], row['epoch']))
            require(result['best_epoch'] == best['epoch'], 'Inner epoch selection mismatch')
            ck = check_checkpoint(directory / 'best.pt', signature, train, validation, test, groups, expected_config)
            require(ck['epochs'] == best['epoch'], 'Saved checkpoint epoch differs from chosen epoch')
            require(ck['seed'] == 20261007 + outer * 100 + inner * 10, 'Inner seed mismatch')
            differences = norm_check(x, train, ck['normalization'], f'outer{outer}/inner{inner}')
            logits = prediction_file(directory / 'validation_outputs.npz', validation, y, groups, parent, segment)
            recomputed = scores(y[validation], logits, groups[validation])
            compare_scores(recomputed, result['validation_metrics'], 'Inner result')
            compare_scores(recomputed, best['validation_metrics'], 'Best history entry')
            best_epochs.append(result['best_epoch'])
            audit_jobs.append({'outer': outer, 'inner': inner, 'best_epoch': best['epoch'], 'normalization_max_error': differences})
        completion = marker(root, 'REFIT_COMPLETED.json', signature)
        require(completion['completed_at_utc'] <= seal['sealed_at_utc'], 'Refit completed after test seal')
        selection = read(root / 'selection.json')
        epochs = math.ceil(float(np.median(best_epochs)))
        require(selection['selected_candidate'] == 'ft64' and selection['refit_epochs'] == epochs, 'Outer refit selection mismatch')
        train = np.flatnonzero(pose != outer)
        require(len(np.unique(groups[train])) == 21 and not set(parent[train]) & set(parent[test]), 'Refit parent/group split mismatch')
        ck = check_checkpoint(root / 'final.pt', signature, train, None, test, groups, expected_config)
        require(ck['epochs'] == epochs and ck['seed'] == 20261007 + outer * 100 + 99, 'Outer epoch/seed mismatch')
        differences = norm_check(x, train, ck['normalization'], f'outer{outer}/refit')
        logits = prediction_file(root / 'test_outputs.npz', test, y, groups, parent, segment)
        combined[test], coverage[test] = logits, coverage[test] + 1
        fold_logits.append({'outer': outer, 'epochs': epochs, 'metrics': scores(y[test], logits, groups[test]),
                            'normalization_max_error': differences})
    require(np.all(coverage == 1), 'OOF coverage is not exactly once')
    saved_oof = prediction_file(args.run / 'oof_predictions.npz', np.arange(n), y, groups, parent, segment)
    require(np.array_equal(combined, saved_oof), 'Combined OOF differs from fold outputs')
    report = read(args.run / 'metrics.json')
    primary = scores(y, combined, groups)
    compare_scores(primary, report['primary'], 'Primary OOF')
    segments = {str(s): scores(y[segment == s], combined[segment == s], groups[segment == s]) for s in range(3)}
    require({row['segment_index'] for row in report['per_segment']} == {0, 1, 2}, 'Per-segment report is incomplete')
    for row in report['per_segment']:
        compare_scores(segments[str(row['segment_index'])], row['metrics'], 'Per-segment result')
    require(report['first_second']['segment_index'] == 0, 'First-second report uses the wrong position')
    compare_scores(segments['0'], report['first_second']['metrics'], 'First-second result')
    for fold in report['folds']:
        compare_scores(fold_logits[fold['outer_pose']]['metrics'], fold['metrics'], 'Outer-fold report')
    for name, subset in report['subsets'].items():
        selected = np.isin(y, [CLASSES.index(value) for value in subset['classes']])
        require(subset['original_seven_class_predictions'] is True, 'Subset prediction space changed')
        compare_scores(scores(y[selected], combined[selected], groups[selected]), subset['metrics'], 'Subset ' + name)
    parent_logits = combined[order].reshape(27999, 3, 7).mean(1)
    parent_y, parent_groups = y[order][::3], groups[order][::3]
    aggregation = scores(parent_y, parent_logits, parent_groups)
    if args.parent_cache:
        _, parents = cache(args.parent_cache)
        require(np.array_equal(parent_y, parents['y']) and np.array_equal(parent_groups, parents['groups']), 'Parent cache alignment mismatch')
    control = None
    if args.control:
        control_run = read(args.control / 'run.json')
        marker(args.control, 'COMPLETED.json', control_run['run_signature'])
        with np.load(args.control / 'oof_predictions.npz', allow_pickle=False) as value:
            require(np.array_equal(value['indices'], np.arange(27999)), 'Control parent index mismatch')
            require(np.array_equal(value['y'], parent_y) and np.array_equal(value['groups'], parent_groups), 'Control labels/groups mismatch')
            control = scores(parent_y, value['logits'], parent_groups)
        compare_scores(control, read(args.control / 'metrics.json')['primary'], 'Matched 3s control')
    deployment = args.run / 'deployment'
    deploy_marker = marker(deployment, 'COMPLETED.json', signature)
    require(deploy_marker['independent_test_claim'] is False, 'All-data model claims independent testing')
    deploy_selection = read(deployment / 'selection.json')
    all_epochs = [job['best_epoch'] for job in audit_jobs]
    expected_epochs = math.ceil(float(np.median(all_epochs)))
    require(deploy_selection['best_inner_epochs'] == all_epochs and deploy_selection['refit_epochs'] == expected_epochs,
            'Deployment epochs are not the median of the 12 inner epochs')
    require(deploy_selection['outer_test_scores_used'] is False and deploy_selection['selected_candidate'] == 'ft64',
            'Deployment selection differs from protocol')
    deploy_ck = check_checkpoint(deployment / 'model.pt', signature, np.arange(n), None,
                                 np.asarray([], np.int64), groups, expected_config)
    require(deploy_ck['seed'] == 20261407 and deploy_ck['epochs'] == expected_epochs and
            deploy_ck['role'] == 'all_data_deployment' and deploy_ck['independent_test_accuracy'] is None,
            'Deployment checkpoint seed/epoch/role mismatch')
    deployment_audit = {'epochs': expected_epochs, 'seed': 20261407,
                        'normalization_max_error': norm_check(x, np.arange(n), deploy_ck['normalization'], 'Deployment'),
                        'independent_test_claim': False}
    raw_check = raw_dsp_check(args, manifest, arrays) if args.raw_dsp_check else {'status': 'not_requested'}
    return {'status': 'verified', 'run_signature': signature, 'source_protocol_sha256': sha(args.protocol),
            'rows': n, 'parents': 27999, 'physical_groups': 28, 'inner_jobs': audit_jobs, 'outer_folds': fold_logits,
            'primary': primary, 'per_segment': segments, 'three_second_mean_logit_aggregation': aggregation,
            'matched_three_second_control': control,
            'deployment': deployment_audit,
            'raw_dsp_check': raw_check,
            'input_contract_checked': 'Fixed FT64 with 108 tabular features; parent/segment metadata reserved for grouping and evaluation. Trainer input path separately reviewed statically.',
            'validation_scope': 'Independent NumPy metrics and centered two-pass train-only normalization; static source review complements numerical checks'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'run', 'protocol', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--parent-cache', type=Path)
    parser.add_argument('--control', type=Path)
    parser.add_argument('--raw-dsp-check', action='store_true')
    parser.add_argument('--data-root', type=Path)
    args = parser.parse_args()
    if platform.system() != 'Linux':
        raise RuntimeError('Run numerical verification on the laboratory Linux host')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = verify(args)
    except Exception as error:
        args.output.write_text(json.dumps({'status': 'failed', 'error': repr(error)}, indent=2) + '\n', encoding='utf-8')
        raise
    result['verified_at_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    result['verifier_sha256'] = sha(__file__)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'verified', 'rows': result['rows'], 'parents': result['parents'],
                      'group_accuracy': result['primary']['group_balanced_accuracy']}), flush=True)


if __name__ == '__main__':
    main()

"""Independent audit of first-1.5-second FT64 training; lab Linux only.

Reuse numerical audit helpers from the previous independent verifier, never
training metrics or fitted preprocessing. Parent identities and labels must
match the original three-second cache. Optional raw checks recompute the first
1.5-second features independently for three retained parents in every group.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import platform
import zipfile

import numpy as np
import torch
import verify_transformer_1s as audit


N = 27999
DURATION = 1.5
INTERVAL = [0, 1.5]
SAMPLES = 66150
KEYS = ('tabular', 'y', 'groups', 'pose', 'parent_index', 'segment_index')


def parent_correspondence(args):
    source, original = audit.cache(args.parent_cache)
    manifest, arrays = audit.cache(args.cache)
    audit.require(source['record_count'] == N and source['duration_seconds'] == 3.0,
                  'Parent cache must be the original three-second cache')
    audit.require(manifest['record_count'] == N and manifest['parent_record_count'] == N and manifest['group_count'] == 28,
                  'First-1500ms cache row/parent/group count differs')
    audit.require(manifest['duration_seconds'] == DURATION and manifest['segment_offsets_seconds'] == [0]
                  and manifest['input_interval_seconds'] == INTERVAL, 'Cache interval differs')
    audit.require(manifest['classes'] == source['classes'] == audit.CLASSES, 'Class order changed')
    audit.require(manifest['parent_cache_manifest_sha256'] == audit.sha(args.parent_cache / 'manifest.json'),
                  'Parent manifest hash differs')
    audit.require(manifest['parent_cache_records_sha256'] == audit.sha(args.parent_cache / 'records.json'),
                  'Parent records hash differs')
    audit.require(manifest['parent_cache_arrays'] == {key: source['arrays'][key] for key in ('y', 'groups', 'pose')},
                  'Parent identity array provenance differs')
    for key in ('sourcehashes', 'pose_order', 'label_mapping', 'label_mapping_sha256'):
        audit.require(manifest[key] == source[key], 'Parent/source provenance changed: ' + key)
    audit.require(manifest['parent_exclusions'] == source['exclusions'] and
                  manifest['parent_exclusion_counts'] == source['exclusion_counts'] == {'audio_read_stall': 1} and
                  source['exclusions'][0]['record_id'] == '20260926T212624035Z_c32dfaf3-fbe2-4f25-8249-71749839a0bf'
                  and not manifest['exclusions'], 'Unexpected exclusions')
    audit.require(set(arrays) == set(KEYS), 'Unexpected feature or metadata array')
    for key in ('y', 'groups', 'pose'):
        audit.require(arrays[key].dtype == original[key].dtype and
                      np.array_equal(arrays[key], original[key]), 'Identity array differs from original parents: ' + key)
    audit.require(arrays['tabular'].shape == (N, 108) and np.isfinite(arrays['tabular']).all(), 'Invalid feature matrix')
    audit.require(np.array_equal(arrays['parent_index'], np.arange(N)) and np.all(arrays['segment_index'] == 0),
                  'Prefix parents are missing or duplicated')
    audit.require(np.array_equal(arrays['groups'], 4 * arrays['y'] + arrays['pose']), 'Class/group/pose mismatch')
    audit.require(set(np.unique(arrays['pose'])) == set(range(4)), 'Incomplete pose coverage')
    for group in range(28):
        audit.require(int(np.sum(arrays['groups'] == group)) == (999 if group == 0 else 1000), 'Group size changed')
    records = audit.read(args.cache / 'records.json')
    previous = audit.read(args.parent_cache / 'records.json')
    audit.require(len(records) == len(previous) == N, 'Record metadata count differs')
    retained = ('sample_index', 'batch_id', 'placement_group_id', 'batch_index', 'group', 'class_index', 'label',
                'surface', 'pose', 'screen_face', 'contact_side', 'inplane_orientation', 'raw_archive_name', 'canonical_archive_name')
    for i, row in enumerate(records):
        parent = previous[i]
        audit.require(parent['row_index'] == row['row_index'] == row['parent_index'] == row['source_parent_row_index'] == i and
                      row['parent_record_id'] == row['parent_id'] == parent['record_id'], 'Parent record identity differs')
        audit.require(row['record_id'] == row['segment_id'] == parent['record_id'] + '__first1500ms', 'Prefix ID differs')
        for key in retained:
            audit.require(row[key] == parent[key], 'Parent metadata changed: ' + str(i) + '/' + key)
        audit.require(row['parent_quality'] == parent['quality'] and
                      row['quality_flags_retained_from_parent'] == parent['quality']['audio'].get('flags', []), 'Parent quality flags changed')
        audit.require(row['segment_index'] == 0 and row['offset_seconds'] == 0 and row['duration_seconds'] == DURATION and
                      row['input_interval_seconds'] == INTERVAL, 'Incorrect record interval: ' + str(i))
        for field, key in [('class_index', 'y'), ('group', 'groups'), ('pose', 'pose')]:
            audit.require(row[field] == arrays[key][i], 'Record/array mismatch: ' + field)
        audit.require(row['audio_sample_count'] == SAMPLES and row['audio_end_frame_exclusive'] - row['audio_start_frame'] == SAMPLES and
                      row['audio_start_frame'] == parent['quality']['audio']['audio_start_frame_ceil'], 'Incorrect audio interval bounds')
        audit.require(row['accelerometer_end_boottime_ns_exclusive'] - row['accelerometer_start_boottime_ns_inclusive'] == 1500000000,
                      'Incorrect acceleration interval bounds')
    audit.require(len({row['parent_record_id'] for row in records}) == N, 'Repeated parent record identities')
    batches = manifest['batches']
    audit.require(len(batches) == 28 and {row['batch_index'] for row in batches} == set(range(28)),
                  'Prefix batch table is incomplete or duplicated')
    batch_discrepancies = []
    for batch in batches:
        group = batch['batch_index']
        positions = np.flatnonzero(arrays['groups'] == group)
        actual = {'included_count': len(positions), 'cache_start_index': int(positions[0]),
                  'cache_end_index_exclusive': int(positions[-1]) + 1}
        differences = {key: {'manifest': batch.get(key), 'actual': value}
                       for key, value in actual.items() if batch.get(key) != value}
        if differences:
            batch_discrepancies.append({'group': group, 'differences': differences})
    audit.require(not batch_discrepancies, 'Prefix batch counts/ranges differ from arrays: ' + str(batch_discrepancies))
    return manifest, arrays, {
        'rows_checked': N, 'exact_parent_identity_and_labels': True,
        'parent_manifest_sha256': audit.sha(args.parent_cache / 'manifest.json'),
        'parent_records_sha256': audit.sha(args.parent_cache / 'records.json'),
        'record_metadata_checked': 'Every identity, class/pose/group and retained quality field matches its parent; all audio anchors and both interval lengths checked. Raw acceleration request anchors are checked in optional sampled raw verification.',
        'batch_table_discrepancies': batch_discrepancies,
        'batch_table_scope': 'All 28 batch counts and ranges match the checked arrays and original parent universe',
    }


def raw_dsp_check(args, manifest, arrays):
    """Recompute first/middle/last prefix in every group from original signals."""
    import probe_baselines as dsp
    audit.require(audit.sha(dsp.__file__) == manifest['source_code_sha256']['probe_baselines.py'], 'Fixed DSP source hash differs')
    audit.require(manifest['preprocessing']['tabular']['columns'] == dsp.audio_feature_names() + dsp.accel_feature_names(),
                  'Acoustic and xyz-acceleration feature column order differs')
    parents = audit.read(args.parent_cache / 'records.json')
    rows = audit.read(args.cache / 'records.json')
    raw_root = args.data_root or Path(manifest['data_root'])
    checked, maximum_error = [], 0.0
    for group in range(28):
        group_rows = np.flatnonzero(arrays['groups'] == group)
        selected = [int(group_rows[0]), int(group_rows[len(group_rows) // 2]), int(group_rows[-1])]
        filename = parents[selected[0]]['raw_archive_name']
        path = raw_root / filename
        audit.require(audit.sha(path) == manifest['sourcehashes'][filename], 'Raw archive hash mismatch: ' + filename)
        with zipfile.ZipFile(path) as archive:
            for i in selected:
                parent, row = parents[i], rows[i]
                record_id = parent['record_id']
                metadata = json.loads(dsp.member_bytes(archive, record_id + '/metadata.json').decode('utf-8-sig'))
                signal, rate = dsp.read_audio(archive, record_id + '/audio.wav')
                audit.require(rate == 44100, 'Raw sample rate differs')
                start = math.ceil(metadata['timing']['excitation_request_frame_estimate'])
                onset = metadata['timing']['excitation_request_boottime_ns']
                times, xyz = dsp.read_accelerometer(archive, record_id + '/accelerometer.csv', onset)
                active = signal[start:start + SAMPLES]
                audit.require(len(active) == SAMPLES, 'Raw prefix coverage differs')
                visible = (times >= 0) & (times < DURATION)
                motion, diagnostics = dsp.accel_features(times[visible], xyz[visible], DURATION)
                expected = np.concatenate([dsp.audio_features(active, rate), motion]).astype(np.float32)
                actual = np.asarray(arrays['tabular'][i])
                audit.require(np.allclose(actual, expected, rtol=1e-6, atol=1e-6), 'Raw prefix features differ: ' + record_id)
                error = float(np.max(np.abs(actual - expected)))
                maximum_error = max(maximum_error, error)
                audit.require(row['audio_start_frame'] == start and row['audio_end_frame_exclusive'] == start + SAMPLES,
                              'Raw audio anchor/bounds differ')
                audit.require(row['accelerometer_start_boottime_ns_inclusive'] == onset and
                              row['accelerometer_end_boottime_ns_exclusive'] == onset + 1500000000,
                              'Raw acceleration request anchor/bounds differ')
                audit.require(row['accelerometer_feature_diagnostics'] == diagnostics, 'Acceleration interpolation diagnostics differ')
                audit.require(row['parent_quality']['metadata'] == metadata.get('quality', {}), 'Original raw quality metadata differs')
                checked.append({'group': group, 'parent_index': i, 'parent_record_id': record_id,
                                'max_feature_absolute_error': error, 'accelerometer_diagnostics': diagnostics})
    audit.require(len(checked) == 84, 'Raw sampling must cover 84 parents')
    return {'status': 'passed', 'parents_checked': 84, 'prefixes_checked': 84,
            'duration_seconds': DURATION, 'audio_samples_per_prefix': SAMPLES,
            'cache_manifest_sha256': audit.sha(args.cache / 'manifest.json'),
            'max_feature_absolute_error': maximum_error, 'checked_parents': checked,
            'scope': 'First, middle and last parent per physical group; independent raw prefix bounds, using unchanged fixed DSP functions'}


def checkpoint(path, signature, train, val, test, groups, config):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    audit.require(saved['run_signature'] == signature, 'Checkpoint run signature differs')
    audit.require(saved['model_config'] == config, 'Checkpoint differs from fixed FT64 configuration')
    audit.require(saved['class_order'] == audit.CLASSES, 'Checkpoint class order differs')
    split = saved['split']
    audit.require(split['train_indices'] == train.tolist() and
                  split['train_groups'] == np.unique(groups[train]).tolist(), 'Checkpoint training rows/groups differ')
    if val is not None:
        audit.require(split['validation_indices'] == val.tolist() and split['excluded_outer_indices'] == test.tolist(),
                      'Checkpoint validation/excluded outer rows differ')
    else:
        audit.require(split['test_indices'] == test.tolist(), 'Checkpoint test rows differ')
    audit.require(saved['required_duration_seconds'] == DURATION and
                  saved['architecture']['required_duration_seconds'] == DURATION, 'Checkpoint duration differs')
    audit.require(saved['optimizer_steps'] == saved['epochs'] * math.ceil(len(train) / 128),
                  'Checkpoint optimizer-step accounting differs')
    audit.require(saved['input_interval_seconds'] == INTERVAL and
                  saved['architecture']['input_interval_seconds'] == INTERVAL and
                  saved['architecture']['input_contract'] == {'tabular': [None, 108]}, 'Checkpoint input scope changed')
    audit.require(split['input_interval_seconds'] == INTERVAL and split['selected_segment_indices'] == [0],
                  'Checkpoint split includes later segments')
    audit.require(split['train_parent_indices'] == train.tolist(), 'Checkpoint parent training split differs')
    if val is not None:
        audit.require(split['validation_parent_indices'] == val.tolist() and split['excluded_outer_parent_indices'] == test.tolist(),
                      'Inner parent split differs')
    else:
        audit.require(split['test_parent_indices'] == test.tolist(), 'Test parent split differs')
    return saved


def compare_run(directory, y, groups, primary):
    run, report = audit.read(directory / 'run.json'), audit.read(directory / 'metrics.json')
    audit.marker(directory, 'COMPLETED.json', run['run_signature'])
    audit.require(report['input_interval_seconds'] == [0, 1], 'Historical comparison must be the first-second-only run')
    with np.load(directory / 'oof_predictions.npz', allow_pickle=False) as saved:
        audit.require(np.array_equal(saved['indices'], np.arange(N)) and
                      np.array_equal(saved['parent_index'], np.arange(N)) and np.all(saved['segment_index'] == 0),
                      'Historical parent/prefix OOF ordering differs')
        selected, expected = np.arange(N), report['primary']
        audit.require(np.array_equal(saved['y'][selected], y) and np.array_equal(saved['groups'][selected], groups),
                      'Comparison labels/physical groups differ')
        result = audit.scores(y, saved['logits'][selected], groups)
    audit.compare_scores(result, expected, 'Comparison result')
    return {'metrics': result, 'current_minus_reference_percentage_points':
            100 * (primary['group_balanced_accuracy'] - result['group_balanced_accuracy']),
            'paired_group_differences_percentage_points': {
                key: 100 * (primary['per_group_accuracy'][key] - value)
                for key, value in result['per_group_accuracy'].items()},
            'scope': 'Historical reused-group comparison; no new independent test claim'}


def verify(args):
    manifest, arrays, parent_audit = parent_correspondence(args)
    protocol, run = audit.read(args.protocol), audit.read(args.run / 'run.json')
    signature = run['run_signature']
    audit.require(run['protocol_sha256'] == audit.sha(args.protocol), 'Protocol hash mismatch')
    audit.require(run['input_interval_seconds'] == INTERVAL and run['training_segment_indices'] == [0], 'Run input interval mismatch')
    for name, digest in run['source_hashes'].items():
        audit.require(audit.sha(args.run / 'sources' / name) == digest, 'Frozen source mismatch: ' + name)
    for filename, digest in run['cache_hashes'].items():
        audit.require(audit.sha(args.cache / filename) == digest, 'Run/cache mismatch: ' + filename)
    audit.marker(args.run, 'COMPLETED.json', signature)
    seal = audit.read(args.run / 'FINAL_MODELS_SEALED.json')
    audit.require(seal['run_signature'] == signature and seal['inner_jobs_complete'] == 12 and
                  seal['outer_refits_complete'] == 4 and seal['outer_tests_evaluated_at_sealing'] is False,
                  'Invalid outer-test seal')
    for outer, artifacts in seal['outer_artifacts'].items():
        for name, digest in artifacts.items():
            audit.require(audit.sha(args.run / ('outer_' + outer) / name) == digest, 'Sealed artifact changed')
    x = arrays['tabular']
    y, groups, pose, parent, segment = [np.asarray(arrays[k]) for k in ('y', 'groups', 'pose', 'parent_index', 'segment_index')]
    config = {**protocol['frozen_search_space']['common'], **protocol['frozen_search_space']['presets']['ft64']}
    audit.require(config['variant'] == 'ft' and config['tabular_features'] == 108, 'Unexpected model inputs')
    jobs, folds, combined, coverage = [], [], np.empty((N, 7), np.float32), np.zeros(N, np.int32)
    for outer in range(4):
        folder = args.run / f'outer_{outer}'
        test, best_epochs = np.flatnonzero(pose == outer), []
        for inner in range(4):
            if inner == outer:
                continue
            directory = folder / f'inner_{inner}' / 'ft64'
            completion = audit.marker(directory, 'COMPLETED.json', signature)
            audit.require(completion['completed_at_utc'] <= seal['sealed_at_utc'], 'Inner job finished after the seal')
            result, history = audit.read(directory / 'result.json'), audit.read(directory / 'history.json')
            train, val = np.flatnonzero((pose != outer) & (pose != inner)), np.flatnonzero(pose == inner)
            group_sets = [set(groups[indices].tolist()) for indices in (train, val, test)]
            audit.require(tuple(map(len, group_sets)) == (14, 7, 7) and not
                          (group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2] or group_sets[1] & group_sets[2]),
                          'Inner physical-group leakage')
            best = min(history, key=lambda row: (-row['validation_metrics']['group_balanced_accuracy'],
                                                row['validation_metrics']['group_balanced_cross_entropy'], row['epoch']))
            audit.require(result['best_epoch'] == best['epoch'], 'Best epoch selection differs')
            ck = checkpoint(directory / 'best.pt', signature, train, val, test, groups, config)
            audit.require(ck['epochs'] == best['epoch'] and ck['seed'] == 20261007 + outer * 100 + inner * 10,
                          'Inner checkpoint epoch/seed differs')
            norm = audit.norm_check(x, train, ck['normalization'], f'outer{outer}/inner{inner}')
            logits = audit.prediction_file(directory / 'validation_outputs.npz', val, y, groups, parent, segment)
            score = audit.scores(y[val], logits, groups[val])
            audit.compare_scores(score, result['validation_metrics'], 'Inner result')
            audit.compare_scores(score, best['validation_metrics'], 'Best history entry')
            best_epochs.append(best['epoch'])
            jobs.append({'outer': outer, 'inner': inner, 'best_epoch': best['epoch'], 'normalization_max_error': norm})
        completion = audit.marker(folder, 'REFIT_COMPLETED.json', signature)
        audit.require(completion['completed_at_utc'] <= seal['sealed_at_utc'], 'Refit finished after the seal')
        selection = audit.read(folder / 'selection.json')
        epochs = math.ceil(float(np.median(best_epochs)))
        audit.require(selection['selected_candidate'] == 'ft64' and selection['refit_epochs'] == epochs, 'Refit epoch/config choice differs')
        train = np.flatnonzero(pose != outer)
        audit.require(len(np.unique(groups[train])) == 21 and not set(groups[train]) & set(groups[test]), 'Refit group leakage')
        ck = checkpoint(folder / 'final.pt', signature, train, None, test, groups, config)
        audit.require(ck['epochs'] == epochs and ck['seed'] == 20261007 + outer * 100 + 99, 'Refit epoch/seed differs')
        norm = audit.norm_check(x, train, ck['normalization'], f'outer{outer}/refit')
        logits = audit.prediction_file(folder / 'test_outputs.npz', test, y, groups, parent, segment)
        combined[test], coverage[test] = logits, coverage[test] + 1
        folds.append({'outer': outer, 'epochs': epochs, 'normalization_max_error': norm,
                      'metrics': audit.scores(y[test], logits, groups[test])})
    audit.require(np.all(coverage == 1), 'Test coverage is not exactly once per parent')
    oof = audit.prediction_file(args.run / 'oof_predictions.npz', np.arange(N), y, groups, parent, segment)
    audit.require(np.array_equal(combined, oof), 'Combined fold predictions differ from OOF')
    primary, report = audit.scores(y, combined, groups), audit.read(args.run / 'metrics.json')
    audit.require(report['input_interval_seconds'] == INTERVAL and report['training_segment_indices'] == [0] and
                  report['test_segment_indices'] == [0], 'Report includes other intervals')
    audit.compare_scores(primary, report['primary'], 'Primary first-1500ms result')
    audit.require(len(report['per_segment']) == 1 and report['per_segment'][0]['segment_index'] == 0 and
                  report['first_1500ms']['segment_index'] == 0, 'Unexpected per-segment results')
    audit.compare_scores(primary, report['per_segment'][0]['metrics'], 'Only segment result')
    audit.compare_scores(primary, report['first_1500ms']['metrics'], 'First-1500ms result')
    for row in report['folds']:
        audit.compare_scores(folds[row['outer_pose']]['metrics'], row['metrics'], 'Outer-fold result')
    for name, row in report['subsets'].items():
        selected = np.isin(y, [audit.CLASSES.index(value) for value in row['classes']])
        audit.require(row['original_seven_class_predictions'] is True, 'Subset prediction space changed')
        audit.compare_scores(audit.scores(y[selected], combined[selected], groups[selected]), row['metrics'], 'Subset ' + name)
    directory = args.run / 'deployment'
    completion = audit.marker(directory, 'COMPLETED.json', signature)
    audit.require(completion['independent_test_claim'] is False, 'All-data model claims independent testing')
    selection = audit.read(directory / 'selection.json')
    inner_epochs = [job['best_epoch'] for job in jobs]
    epochs = math.ceil(float(np.median(inner_epochs)))
    audit.require(selection['best_inner_epochs'] == inner_epochs and selection['refit_epochs'] == epochs and
                  selection['selected_candidate'] == 'ft64' and selection['outer_test_scores_used'] is False,
                  'Deployment selection uses different evidence')
    ck = checkpoint(directory / 'model.pt', signature, np.arange(N), None, np.asarray([], np.int64), groups, config)
    audit.require(ck['epochs'] == epochs and ck['seed'] == 20261407 and ck['role'] == 'all_data_deployment' and
                  ck['independent_test_accuracy'] is None, 'Deployment epoch/seed/role mismatch')
    deployment = {'epochs': epochs, 'seed': 20261407, 'independent_test_claim': False,
                  'normalization_max_error': audit.norm_check(x, np.arange(N), ck['normalization'], 'Deployment')}
    raw_check = raw_dsp_check(args, manifest, arrays) if args.raw_check else {'status': 'not_requested'}
    return {'status': 'verified', 'run_signature': signature, 'source_protocol_sha256': audit.sha(args.protocol),
            'rows': N, 'parents': N, 'physical_groups': 28, 'input_interval_seconds': INTERVAL, 'selected_segment_indices': [0],
            'parent_correspondence': parent_audit, 'inner_jobs': jobs, 'outer_folds': folds, 'primary': primary,
            'deployment': deployment,
            'prior_first_second': compare_run(args.prior, y, groups, primary) if args.prior else None,
            'raw_dsp_check': raw_check,
            'input_scope': 'All fitting, normalization and testing use the excitation-relative [0,1.5) interval only.',
            'verification_scope': 'Independent metrics and centered two-pass normalization; all parent identities, immutable artifacts and checkpoint epoch/split checks; optional raw feature recomputation.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'run', 'protocol', 'parent-cache', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--raw-check', action='store_true')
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
    result.update(verified_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  verifier_sha256=audit.sha(__file__), independent_helper_sha256=audit.sha(audit.__file__))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'verified', 'rows': N, 'first_1500ms_group_accuracy': result['primary']['group_balanced_accuracy']}), flush=True)


if __name__ == '__main__':
    main()

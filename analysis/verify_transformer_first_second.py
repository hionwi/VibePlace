"""Independent audit of first-second-only FT64 training; lab Linux only.

Reuse numerical audit helpers from the previous independent verifier, never
training metrics or fitted preprocessing. The source segment cache is fully
hash-checked; all 27,999 selected rows must exactly equal its segment-zero rows.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import platform

import numpy as np
import verify_transformer_1s as audit


N = 27999
KEYS = ('tabular', 'y', 'groups', 'pose', 'parent_index', 'segment_index')


def exact_subset(args):
    source, original = audit.cache(args.source_segments)
    manifest, arrays = audit.cache(args.cache)
    audit.require(source['record_count'] == 3 * N and source['parent_record_count'] == N,
                  'Source cache must contain all three segments of the same parents')
    audit.require(source['segment_offsets_seconds'] == [0, 1, 2] and source['duration_seconds'] == 1.0,
                  'Source segment contract differs')
    audit.require(manifest['record_count'] == N and manifest['parent_record_count'] == N and manifest['group_count'] == 28,
                  'First-second cache row/parent/group count differs')
    audit.require(manifest['duration_seconds'] == 1.0 and manifest['segment_offsets_seconds'] == [0]
                  and manifest['input_interval_seconds'] == [0, 1], 'Cache includes a later interval')
    audit.require(manifest['classes'] == source['classes'] == audit.CLASSES, 'Class order changed')
    audit.require(manifest['source_segments_manifest_sha256'] == audit.sha(args.source_segments / 'manifest.json'),
                  'Derived cache points to a different source manifest')
    audit.require(manifest['source_segments_records_sha256'] == audit.sha(args.source_segments / 'records.json'),
                  'Derived cache points to different source records')
    audit.require(manifest['source_segments_arrays'] == source['arrays'], 'Source array provenance changed')
    audit.require(manifest['source_segments_batches'] == source['batches'], 'Source batch table provenance changed')
    audit.require(manifest['source_segments_source_code_sha256'] == source['source_code_sha256'],
                  'Source DSP/code provenance changed')
    for key in ('parent_cache_manifest_sha256', 'parent_cache_records_sha256', 'parent_exclusions',
                'parent_exclusion_counts', 'sourcehashes', 'pose_order'):
        audit.require(manifest[key] == source[key], 'Parent/source provenance changed: ' + key)
    audit.require(source['parent_exclusion_counts'] == {'audio_read_stall': 1} and
                  source['parent_exclusions'][0]['record_id'] == '20260926T212624035Z_c32dfaf3-fbe2-4f25-8249-71749839a0bf'
                  and not manifest['exclusions'] and not source['exclusions'], 'Unexpected exclusions')
    audit.require(set(arrays) == set(original) == set(KEYS), 'Unexpected feature or metadata array')
    audit.require(np.array_equal(original['parent_index'], np.repeat(np.arange(N), 3)) and
                  np.array_equal(original['segment_index'], np.tile(np.arange(3), N)), 'Source segment ordering changed')
    for key in KEYS:
        audit.require(arrays[key].dtype == original[key].dtype and
                      np.array_equal(arrays[key], original[key][::3]), 'Not the exact segment-zero subset: ' + key)
    audit.require(arrays['tabular'].shape == (N, 108) and np.isfinite(arrays['tabular']).all(), 'Invalid feature matrix')
    audit.require(np.array_equal(arrays['parent_index'], np.arange(N)) and np.all(arrays['segment_index'] == 0),
                  'First-second parents are missing or duplicated')
    audit.require(np.array_equal(arrays['groups'], 4 * arrays['y'] + arrays['pose']), 'Class/group/pose mismatch')
    audit.require(set(np.unique(arrays['pose'])) == set(range(4)), 'Incomplete pose coverage')
    for group in range(28):
        audit.require(int(np.sum(arrays['groups'] == group)) == (999 if group == 0 else 1000), 'Group size changed')
    records = audit.read(args.cache / 'records.json')
    previous = audit.read(args.source_segments / 'records.json')
    audit.require(len(records) == N and len(previous) == 3 * N, 'Record metadata count differs')
    for i, row in enumerate(records):
        expected = dict(previous[3 * i], row_index=i, source_segment_row_index=3 * i)
        audit.require(row == expected, 'Record is not exact source segment zero with reindexed provenance: ' + str(i))
        audit.require(row['parent_index'] == i and row['segment_index'] == 0 and row['offset_seconds'] == 0 and
                      row['duration_seconds'] == 1.0, 'Incorrect record interval/parent: ' + str(i))
        for field, key in [('class_index', 'y'), ('group', 'groups'), ('pose', 'pose')]:
            audit.require(row[field] == arrays[key][i], 'Record/array mismatch: ' + field)
        audit.require(row['audio_end_frame_exclusive'] - row['audio_start_frame'] == 44100,
                      'Incorrect one-second audio bounds')
        audit.require(row['accelerometer_end_boottime_ns_exclusive'] - row['accelerometer_start_boottime_ns_inclusive'] == 1000000000,
                      'Incorrect one-second acceleration bounds')
    audit.require(len({row['parent_record_id'] for row in records}) == N, 'Repeated parent record identities')
    batches = manifest['batches']
    audit.require(len(batches) == 28 and {row['batch_index'] for row in batches} == set(range(28)),
                  'First-second batch table is incomplete or duplicated')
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
    audit.require(not batch_discrepancies, 'First-second batch counts/ranges differ from arrays: ' + str(batch_discrepancies))
    return manifest, arrays, {
        'rows_checked': N, 'feature_values_checked': N * 108, 'exact_source_segment_zero': True,
        'source_manifest_sha256': audit.sha(args.source_segments / 'manifest.json'),
        'source_records_sha256': audit.sha(args.source_segments / 'records.json'),
        'record_metadata_checked': 'All fields retained exactly; only row_index changed and source_segment_row_index added',
        'raw_dsp': 'No new raw recomputation; exact identity to the previously independently verified segment-zero features',
        'batch_table_discrepancies': batch_discrepancies,
        'batch_table_scope': 'All 28 first-second batch counts/ranges must match checked arrays; the original three-segment batch table is preserved separately and verified against its source.',
    }


def checkpoint(path, signature, train, val, test, groups, config):
    saved = audit.check_checkpoint(path, signature, train, val, test, groups, config)
    audit.require(saved['input_interval_seconds'] == [0, 1] and
                  saved['architecture']['input_interval_seconds'] == [0, 1] and
                  saved['architecture']['input_contract'] == {'tabular': [None, 108]}, 'Checkpoint input scope changed')
    split = saved['split']
    audit.require(split['input_interval_seconds'] == [0, 1] and split['selected_segment_indices'] == [0],
                  'Checkpoint split includes later segments')
    audit.require(split['train_parent_indices'] == train.tolist(), 'Checkpoint parent training split differs')
    if val is not None:
        audit.require(split['validation_parent_indices'] == val.tolist() and split['excluded_outer_parent_indices'] == test.tolist(),
                      'Inner parent split differs')
    else:
        audit.require(split['test_parent_indices'] == test.tolist(), 'Test parent split differs')
    return saved


def compare_run(directory, y, groups, primary, previous_segment_model=False):
    run, report = audit.read(directory / 'run.json'), audit.read(directory / 'metrics.json')
    audit.marker(directory, 'COMPLETED.json', run['run_signature'])
    with np.load(directory / 'oof_predictions.npz', allow_pickle=False) as saved:
        if previous_segment_model:
            audit.require(np.array_equal(saved['indices'], np.arange(3 * N)), 'Previous 3-segment OOF ordering differs')
            selected = np.flatnonzero(saved['segment_index'] == 0)
            audit.require(np.array_equal(selected, 3 * np.arange(N)) and np.array_equal(saved['parent_index'][selected], np.arange(N)),
                          'Previous first-second OOF parent alignment differs')
            expected = report['first_second']['metrics']
        else:
            audit.require(np.array_equal(saved['indices'], np.arange(N)), '3s-control OOF ordering differs')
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
    manifest, arrays, subset_audit = exact_subset(args)
    protocol, run = audit.read(args.protocol), audit.read(args.run / 'run.json')
    signature = run['run_signature']
    audit.require(run['protocol_sha256'] == audit.sha(args.protocol), 'Protocol hash mismatch')
    audit.require(run['input_interval_seconds'] == [0, 1] and run['training_segment_indices'] == [0], 'Run input interval mismatch')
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
    audit.require(report['input_interval_seconds'] == [0, 1] and report['training_segment_indices'] == [0] and
                  report['test_segment_indices'] == [0], 'Report includes other intervals')
    audit.compare_scores(primary, report['primary'], 'Primary first-second result')
    audit.require(len(report['per_segment']) == 1 and report['per_segment'][0]['segment_index'] == 0 and
                  report['first_second']['segment_index'] == 0, 'Unexpected per-segment results')
    audit.compare_scores(primary, report['per_segment'][0]['metrics'], 'Only segment result')
    audit.compare_scores(primary, report['first_second']['metrics'], 'First-second result')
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
    return {'status': 'verified', 'run_signature': signature, 'source_protocol_sha256': audit.sha(args.protocol),
            'rows': N, 'parents': N, 'physical_groups': 28, 'input_interval_seconds': [0, 1], 'selected_segment_indices': [0],
            'exact_source_subset': subset_audit, 'inner_jobs': jobs, 'outer_folds': folds, 'primary': primary,
            'deployment': deployment,
            'matched_three_second_control': compare_run(args.control, y, groups, primary) if args.control else None,
            'prior_three_segment_model_first_second': compare_run(args.prior, y, groups, primary, True) if args.prior else None,
            'input_scope': 'All current fitting, normalization and testing use segment0 only; older predictions are read solely as optional historical comparisons.',
            'verification_scope': 'Independent metrics and centered two-pass normalization; exact all-row source subset, immutable artifacts and checkpoint epoch/split checks.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'run', 'protocol', 'source-segments', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--control', type=Path)
    parser.add_argument('--prior', type=Path)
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
    print(json.dumps({'status': 'verified', 'rows': N, 'first_second_group_accuracy': result['primary']['group_balanced_accuracy']}), flush=True)


if __name__ == '__main__':
    main()

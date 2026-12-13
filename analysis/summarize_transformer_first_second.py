"""Summarize first-second-only Transformer training on laboratory Linux.

Compare the same 28 placement groups. The prior three-segment experiment enters
this report only through its first-second predictions. No additional test set is
created by this follow-up analysis of an already inspected dataset.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def accuracy(metrics):
    return metrics['group_balanced_accuracy']


def first_phase(result):
    phases = [row for row in result['per_segment'] if row['segment_index'] == 0]
    require(len(phases) == 1, 'Expected exactly one result for the first second')
    return phases[0]['metrics']


def group_map(metrics):
    rows = metrics['per_group']
    mapping = {row['group']: row for row in rows}
    require(len(rows) == len(mapping) == 28 and set(mapping) == set(range(28)),
            'Comparison requires all 28 unique physical placement groups')
    for group, row in mapping.items():
        require(row['class_index'] == group // 4 and row['records'] == (999 if group == 0 else 1000),
                'Group identity or record count differs from the original first-second parents')
    require(metrics['records'] == 27999, 'Comparison must use exactly 27,999 parent recordings')
    return mapping


def grid(metrics):
    values = np.full((7, 4), np.nan)
    for group, row in group_map(metrics).items():
        values[row['class_index'], group % 4] = 100 * row['accuracy']
    require(np.isfinite(values).all(), 'Incomplete comparison grid')
    return values


def refit_cost(directory):
    rows = []
    run_manifest = read(directory / 'run.json')
    batch_size = run_manifest.get('settings', {}).get('batch_size', 128)
    for outer in range(4):
        folder = directory / f'outer_{outer}'
        history = read(folder / 'refit_history.json')
        split = read(folder / 'refit_split.json')
        train_records = len(split['train_indices'])
        rows.append({'outer_pose': outer, 'train_rows': train_records, 'epochs': len(history),
                     'optimizer_steps': len(history) * math.ceil(train_records / batch_size),
                     'epoch_seconds_sum': sum(row['seconds'] for row in history)})
    return {'batch_size': batch_size, 'outer_refits': rows,
            'outer_optimizer_steps': sum(row['optimizer_steps'] for row in rows),
            'outer_epoch_seconds_sum': sum(row['epoch_seconds_sum'] for row in rows),
            'environment': run_manifest.get('environment', {}),
            'timing_scope': 'Recorded laboratory outer-refit epoch times; environments retained separately, no phone timing claim'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prior-segments', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != 'Linux':
        raise RuntimeError('Run numerical result summaries and scientific plotting on laboratory Linux')
    directories = {'first_second_only': args.run, 'prior_three_segment_training': args.prior_segments,
                   'matched_three_second': args.control, 'historical_multiarchitecture_three_second': args.prior}
    for name, directory in directories.items():
        require((directory / 'COMPLETED.json').exists(), 'Comparison run is incomplete: ' + name)
    result, mixed, control, historical = [read(directory / 'metrics.json') for directory in directories.values()]
    audit = read(args.run / 'independent_verification.json')
    require(audit['status'] == 'verified', 'Independent first-second result verification has not passed')
    require(len(result['per_segment']) == 1 and result['per_segment'][0]['segment_index'] == 0,
            'New experiment must contain only first-second results')
    primary, new_first = result['primary'], first_phase(result)
    require(primary['records'] == new_first['records'] == 27999 and
            math.isclose(accuracy(primary), accuracy(new_first), abs_tol=1e-12) and
            primary['confusion_matrix'] == new_first['confusion_matrix'],
            'New primary result differs from its first-second result')
    old_first, three_second = first_phase(mixed), control['primary']
    classes = result['class_order']
    require(all(report['class_order'] == classes for report in (mixed, control, historical)),
            'Class order differs between comparison runs')
    group_sets = {name: group_map(metrics) for name, metrics in (
        ('first_second_only', primary), ('prior_three_segment_first_second', old_first),
        ('matched_three_second', three_second))}
    for group in range(28):
        rows = [mapping[group] for mapping in group_sets.values()]
        require(len({(row['class_index'], row['surface'], row['records']) for row in rows}) == 1,
                'Matched group differs across runs')
    class_maps = {name: {row['class_index']: row for row in metrics['per_class']} for name, metrics in (
        ('new', primary), ('old_first', old_first), ('three_second', three_second))}
    per_class = []
    for index, surface in enumerate(classes):
        current = class_maps['new'][index]
        older = class_maps['old_first'][index]
        control_row = class_maps['three_second'][index]
        per_class.append({'class_index': index, 'surface': surface, 'records': current['records'],
                          'first_second_only_recall': current['recall'],
                          'prior_three_segment_first_second_recall': older['recall'],
                          'matched_three_second_recall': control_row['recall'],
                          'new_minus_old_first_percentage_points': 100 * (current['recall'] - older['recall']),
                          'new_minus_three_second_percentage_points': 100 * (current['recall'] - control_row['recall'])})
    per_group = []
    for group in range(28):
        current = group_sets['first_second_only'][group]
        older = group_sets['prior_three_segment_first_second'][group]
        control_row = group_sets['matched_three_second'][group]
        per_group.append({'group': group, 'pose': group % 4, 'class_index': group // 4,
                          'surface': current['surface'], 'records': current['records'],
                          'first_second_only_accuracy': current['accuracy'],
                          'prior_three_segment_first_second_accuracy': older['accuracy'],
                          'matched_three_second_accuracy': control_row['accuracy'],
                          'new_minus_old_first_percentage_points': 100 * (current['accuracy'] - older['accuracy']),
                          'new_minus_three_second_percentage_points': 100 * (current['accuracy'] - control_row['accuracy'])})
    new_folds = {row['outer_pose']: row for row in result['folds']}
    control_folds = {row['outer_pose']: row for row in control['folds']}
    old_folds = {row['outer_pose']: row for row in mixed['folds']}
    require(set(new_folds) == set(control_folds) == set(old_folds) == set(range(4)), 'Missing outer fold')
    folds = []
    for outer in range(4):
        group_rows = [row for row in per_group if row['pose'] == outer]
        first_score = float(np.mean([row['first_second_only_accuracy'] for row in group_rows]))
        require(math.isclose(first_score, accuracy(new_folds[outer]['metrics']), abs_tol=1e-12), 'Fold/group metric mismatch')
        folds.append({'pose': outer, 'first_second_only_accuracy': first_score,
                      'prior_three_segment_first_second_accuracy': float(np.mean([row['prior_three_segment_first_second_accuracy'] for row in group_rows])),
                      'matched_three_second_accuracy': accuracy(control_folds[outer]['metrics']),
                      'first_second_only_epochs': new_folds[outer]['epochs'],
                      'prior_three_segment_epochs': old_folds[outer]['epochs'],
                      'matched_three_second_epochs': control_folds[outer]['epochs']})
    summary = {
        'status': 'complete', 'input_interval_seconds': [0, 1], 'record_count': 27999,
        'independent_placement_groups': 28, 'class_order': classes,
        'primary_first_second_accuracy': accuracy(primary),
        'primary_first_second_micro_accuracy': primary['micro_accuracy'],
        'primary_first_second_macro_class_recall': primary['macro_class_recall'],
        'primary_first_second_macro_f1': primary['macro_f1'],
        'prior_three_segment_training_first_second_accuracy': accuracy(old_first),
        'matched_three_second_accuracy': accuracy(three_second),
        'historical_multiarchitecture_three_second_accuracy': accuracy(historical['primary']),
        'new_minus_prior_three_segment_first_second_percentage_points': 100 * (accuracy(primary) - accuracy(old_first)),
        'new_minus_matched_three_second_percentage_points': 100 * (accuracy(primary) - accuracy(three_second)),
        'numerical_reference_target': 0.8655,
        'meets_numerical_reference_target': accuracy(primary) >= 0.8655,
        'primary_confusion_matrix': primary['confusion_matrix'], 'per_class': per_class, 'per_group': per_group, 'folds': folds,
        'group_differences_new_minus_prior_first_second_percentage_points': (grid(primary) - grid(old_first)).tolist(),
        'group_differences_new_minus_three_second_percentage_points': (grid(primary) - grid(three_second)).tolist(),
        'training_cost': {name: refit_cost(directory) for name, directory in directories.items()
                          if name != 'historical_multiarchitecture_three_second'},
        'deployment': read(args.run / 'deployment/selection.json'),
        'verification': {'status': audit['status'], 'sha256': digest(args.run / 'independent_verification.json')},
        'source_metrics_sha256': {name: digest(directory / 'metrics.json') for name, directory in directories.items()},
        'summary_source_sha256': digest(Path(__file__)),
        'comparison_scope': 'Same FT64 architecture and same 27999 parents/28 placement groups; new model trains and tests only on request-aligned [0,1) seconds. Prior segment-trained model is compared using its first-second predictions only.',
        'historical_scope': 'The multiarchitecture three-second score is retained as an additional historical number; it used a different candidate search.',
        'evaluation_limit': 'This is a follow-up experiment after inspecting earlier outer-test results. The reused dataset is not a new independent test set; recordings within each stationary placement remain correlated.',
        'capture_limit': 'First-second features were extracted from recordings planned for three seconds. Actual stop-at-one-second capture and end-to-end phone latency remain unmeasured.',
        'reference_limit': 'The paper reports a different dataset/protocol; 86.55% serves only as a numerical project target.',
    }
    (args.run / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.6))
    titles = [f'Previous segment-trained FT64 | First second: {100 * accuracy(old_first):.2f}%',
              f'First-second-only FT64 | First second: {100 * accuracy(primary):.2f}%']
    for ax, values, title in zip(axes, [grid(old_first), grid(primary)], titles):
        ax.imshow(values, vmin=0, vmax=100, cmap='Blues', aspect='auto')
        ax.set_yticks(range(7), classes)
        ax.set_xticks(range(4), ['Up\nvertical', 'Down\nvertical', 'Up\nhorizontal', 'Down\nhorizontal'])
        ax.set_xlabel('Held-out phone screen direction and placement', labelpad=9)
        ax.set_title(title, loc='left', pad=13, fontweight='bold', fontsize=10.4)
        ax.tick_params(length=0, pad=7)
        for class_index in range(7):
            for pose in range(4):
                score = values[class_index, pose]
                ax.text(pose, class_index, f'{score:.1f}', ha='center', va='center', fontsize=10,
                        color='white' if score > 55 else '#182a3b')
    fig.suptitle('Surface recognition using only the first second', x=.04, y=.97,
                 ha='left', fontsize=16, fontweight='bold')
    fig.text(.04, .914, 'Seven surfaces; four held-out poses per surface. Cell values are accuracy (%).',
             fontsize=10.5, color='#4c5966')
    fig.text(.04, .145,
             f'New vs previous first-second result: {summary["new_minus_prior_three_segment_first_second_percentage_points"]:+.2f} pp'
             f'    |    Same-architecture 3 s control: {100 * accuracy(three_second):.2f}%'
             f'    |    Historical 3 s search: {100 * accuracy(historical["primary"]):.2f}%',
             fontsize=10)
    fig.text(.04, .083,
             '27,999 original recordings across 28 stationary placement groups; both panels show the same first-second samples.',
             fontsize=9, color='#4c5966')
    fig.text(.04, .040,
             'Follow-up experiment on previously inspected test batches. Repeated recordings within each placement are correlated.',
             fontsize=9, color='#4c5966')
    fig.subplots_adjust(left=.13, right=.982, top=.80, bottom=.285, wspace=.46)
    fig.savefig(args.run / 'first_second_results.png', dpi=180, facecolor='white')
    fig.savefig(args.run / 'first_second_results.pdf', facecolor='white')
    plt.close(fig)
    print(json.dumps({key: summary[key] for key in (
        'primary_first_second_accuracy', 'prior_three_segment_training_first_second_accuracy',
        'matched_three_second_accuracy', 'historical_multiarchitecture_three_second_accuracy',
        'new_minus_prior_three_segment_first_second_percentage_points', 'per_class', 'folds')}), flush=True)


if __name__ == '__main__':
    main()

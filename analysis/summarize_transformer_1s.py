"""Summarize the fixed-architecture duration comparison on laboratory Linux."""
import argparse
import json
import math
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def accuracy(metrics):
    return metrics['group_balanced_accuracy']


def grid(metrics):
    result = np.zeros((7, 4))
    for row in metrics['per_group']:
        result[row['class_index'], row['group'] % 4] = 100 * row['accuracy']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != 'Linux':
        raise RuntimeError('Run research result calculations and plots on laboratory Linux')
    for directory in (args.run, args.control, args.prior):
        if not (directory / 'COMPLETED.json').exists():
            raise RuntimeError('A comparison run has not completed')
    result, control, previous = [read(p / 'metrics.json') for p in (args.run, args.control, args.prior)]
    audits = read(args.run / 'independent_verification.json')
    if audits['status'] != 'verified':
        raise RuntimeError('Independent result verification has not passed')
    raw = read(args.run / 'raw_segment_verification.json')
    if raw['status'] != 'passed':
        raise RuntimeError('Raw segment verification has not passed')
    primary, reference = result['primary'], control['primary']
    phases = result['per_segment']
    classes = result['class_order']
    costs = {}
    for name, directory in [('one_second', args.run), ('matched_three_second', args.control)]:
        rows = []
        for outer in range(4):
            folder = directory / f'outer_{outer}'
            history = read(folder / 'refit_history.json')
            split = read(folder / 'refit_split.json')
            rows.append({'outer_pose': outer, 'train_rows': len(split['train_indices']),
                         'epochs': len(history), 'optimizer_steps': len(history) * math.ceil(len(split['train_indices']) / 128),
                         'epoch_seconds_sum': sum(row['seconds'] for row in history)})
        costs[name] = {'outer_refits': rows,
                       'outer_optimizer_steps': sum(row['optimizer_steps'] for row in rows),
                       'outer_epoch_seconds_sum': sum(row['epoch_seconds_sum'] for row in rows)}
    per_class = []
    for i, name in enumerate(classes):
        per_class.append({'surface': name, 'three_second_recall': reference['per_class'][i]['recall'],
                          'one_second_all_recall': primary['per_class'][i]['recall'],
                          'one_second_startup_recall': phases[0]['metrics']['per_class'][i]['recall'],
                          'one_second_second_recall': phases[1]['metrics']['per_class'][i]['recall'],
                          'one_second_third_recall': phases[2]['metrics']['per_class'][i]['recall']})
    summary = {'primary_one_second_accuracy': accuracy(primary),
               'primary_one_second_micro_accuracy': primary['micro_accuracy'],
               'primary_one_second_macro_f1': primary['macro_f1'],
               'per_segment': [{'segment_index': row['segment_index'], 'group_accuracy': accuracy(row['metrics']),
                                'micro_accuracy': row['metrics']['micro_accuracy']} for row in phases],
               'matched_three_second_accuracy': accuracy(reference),
               'one_second_all_minus_matched_three_second_percentage_points': 100 * (accuracy(primary) - accuracy(reference)),
               'first_second_minus_matched_three_second_percentage_points': 100 * (accuracy(phases[0]['metrics']) - accuracy(reference)),
               'historical_multiarchitecture_three_second_accuracy': accuracy(previous['primary']),
               'per_class': per_class,
               'folds': [{'pose': row['outer_pose'], 'one_second_accuracy': accuracy(row['metrics']),
                          'matched_three_second_accuracy': accuracy(control['folds'][i]['metrics']),
                          'one_second_epochs': row['epochs'], 'three_second_epochs': control['folds'][i]['epochs']}
                         for i, row in enumerate(result['folds'])],
               'training_cost': costs,
               'deployment': read(args.run / 'deployment/selection.json'),
               'group_differences_percentage_points': (grid(primary) - grid(reference)).tolist(),
               'comparison_scope': 'Fixed FT64 architecture and parent/group splits; one-second training has three segment rows per parent. Existing dataset reused for follow-up.'}
    (args.run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.7))
    for ax, data, title in zip(axes, [grid(reference), grid(phases[0]['metrics'])],
                               ['3 s input | Fixed FT64 control', 'First 1 s input | Retrained FT64']):
        ax.imshow(data, vmin=0, vmax=100, cmap='Blues', aspect='auto')
        ax.set_yticks(range(7), classes)
        ax.set_xticks(range(4), ['Up\nvertical', 'Down\nvertical', 'Up\nhorizontal', 'Down\nhorizontal'])
        ax.set_xlabel('Held-out phone screen direction and placement')
        ax.set_title(title, loc='left', pad=12, fontweight='bold')
        ax.tick_params(length=0, pad=7)
        for i in range(7):
            for j in range(4):
                ax.text(j, i, f'{data[i,j]:.1f}', ha='center', va='center', fontsize=10,
                        color='white' if data[i,j] > 55 else '#182a3b')
    phase_text = ' | '.join(f"{i}-{i+1} s: {100*accuracy(row['metrics']):.2f}%" for i, row in enumerate(phases))
    fig.suptitle(f"Duration comparison | 3 s: {100*accuracy(reference):.2f}% | First 1 s: {100*accuracy(phases[0]['metrics']):.2f}%",
                 x=.035, ha='left', fontsize=15, fontweight='bold')
    fig.text(.035, .085, phase_text + f" | All 1 s segments: {100*accuracy(primary):.2f}%", fontsize=10)
    fig.text(.035, .018, '83,997 segments from 27,999 original recordings; 28 stationary groups. Each parent remains in one split.\n'
             'Later segments come from already-running vibration. Same previously evaluated dataset reused for this follow-up.',
             fontsize=8.5, color='#4c5966')
    fig.subplots_adjust(left=.12, right=.985, top=.83, bottom=.25, wspace=.4)
    fig.savefig(args.run / 'duration_comparison.png', dpi=180, facecolor='white')
    fig.savefig(args.run / 'duration_comparison.pdf', facecolor='white')
    plt.close(fig)
    print(json.dumps({k: summary[k] for k in ['primary_one_second_accuracy', 'per_segment',
                                            'matched_three_second_accuracy', 'first_second_minus_matched_three_second_percentage_points',
                                            'per_class', 'folds']}), flush=True)


if __name__ == '__main__':
    main()

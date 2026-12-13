"""Render held-out metrics on the lab host; never choose models from these plots."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != 'Linux':
        raise RuntimeError('Render research figures on laboratory Linux')
    report = json.loads((args.run / 'metrics.json').read_text())
    if report['status'] != 'complete' or not (args.run / 'COMPLETED.json').exists():
        raise RuntimeError('Need a completed immutable nested experiment')
    classes = report['class_order']
    primary = report['primary']
    cm = np.asarray(primary['confusion_matrix'])
    percentages = cm / cm.sum(1, keepdims=True) * 100
    groups = np.zeros((7, 4))
    for row in primary['per_group']:
        groups[row['class_index'], row['pose']] = row['accuracy'] * 100
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={'width_ratios': [1.25, 1]})
    for ax, data in zip(axes, [percentages, groups]):
        im = ax.imshow(data, vmin=0, vmax=100, cmap='Blues', aspect='auto')
        ax.set_yticks(range(7), classes)
        ax.tick_params(length=0, pad=8)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = data[i, j]
                ax.text(j, i, f'{value:.1f}', ha='center', va='center',
                        color='white' if value > 55 else '#172738', fontsize=9)
    axes[0].set_xticks(range(7), classes, rotation=35, ha='right')
    axes[0].set_xlabel('Predicted surface')
    axes[0].set_ylabel('Actual surface')
    axes[0].set_title('Held-out confusion matrix (% of each class)', loc='left', pad=12)
    axes[1].set_xticks(range(4), ['Screen up\nvertical', 'Screen down\nvertical',
                                'Screen up\nhorizontal', 'Screen down\nhorizontal'])
    axes[1].set_xlabel('Held-out placement')
    axes[1].set_title('Accuracy of each stationary group (%)', loc='left', pad=12)
    fig.suptitle(f"Seven-surface Transformer | Group-balanced accuracy: {primary['group_balanced_accuracy'] * 100:.2f}%",
                 x=.045, ha='left', fontsize=15, fontweight='bold')
    fig.text(.045, .025, '27,999 recordings in 28 stationary placement groups. Nested four-pose CV; each recording tested once.\n'
             'The paper reports 86.55% on a different 24-class dataset; this figure is not a same-dataset comparison.',
             fontsize=9, color='#4c5966')
    fig.subplots_adjust(left=.12, right=.97, bottom=.26, top=.84, wspace=.42)
    fig.savefig(args.run / 'transformer_results.png', dpi=180, facecolor='white')
    fig.savefig(args.run / 'transformer_results.pdf', facecolor='white')
    plt.close(fig)
    brief = {'primary_group_accuracy': primary['group_balanced_accuracy'],
             'micro_accuracy': primary['micro_accuracy'], 'macro_f1': primary['macro_f1'],
             'target': report['numerical_reference_target'],
             'target_met': report['meets_numerical_reference_target'],
             'folds': [{'pose': row['outer_pose'], 'candidate': row['candidate'],
                        'epochs': row['epochs'], 'accuracy': row['metrics']['group_balanced_accuracy']}
                       for row in report['folds']],
             'per_class': primary['per_class'],
             'new_classes_accuracy': report['subsets']['new_classes']['metrics']['group_balanced_accuracy'],
             'previous_classes_accuracy': report['subsets']['previously_inspected_classes']['metrics']['group_balanced_accuracy']}
    (args.run / 'summary.json').write_text(json.dumps(brief, indent=2) + '\n')
    print(json.dumps(brief), flush=True)


if __name__ == '__main__':
    main()

"""Audit unchanged held-out records and summarize exploratory VibePlace searches.

Run on the laboratory Linux host. Plotting and metric computation are remote.
"""
import argparse
import csv
import json
import platform
from pathlib import Path


def main():
    if platform.system() != 'Linux':
        raise SystemExit('Laboratory Linux required')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import explore_tabular_models as base
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    arrays, manifest, lookup, records, hashes = base.load_features(args.features)
    y, groups = np.asarray(arrays['y']), np.asarray(arrays['group'])
    configs = []
    for run in ['tabular-base', 'tabular-legacy', 'tabular-allviews']:
        for family in ['ridge', 'knn', 'mlp']:
            configs.append((run, family, 8, f'{run}/fold_{{fold}}/{family}'))
    for run, count in [('cnn-v2', 8), ('refit-cnn-v3', 12)]:
        for family in ['gn_shape_stats', 'gn_fixed', 'bn_fixed']:
            configs.append((run, family, count, f'{run}/{family}/fold_{{fold}}'))
    for family in ['ridge_anchor', 'plain_selected', 'residual_selected']:
        configs.append(('residual-v2', family, 8, f'residual-v2/fold_{{fold}}/{family}'))
    for run, count, families in [
        ('pose-v2', 8, ['plain_ridge','plain_mlp','sign_mlp','heads_mlp','gated_ridge']),
        ('refit-mlp-v3', 12, ['ridge','tabular_mlp','plain','residual']),
        ('refit-pose-v3', 12, ['plain_ridge','plain_mlp','sign_mlp']),
    ]:
        for family in families:
            configs.append((run, family, count, f'{run}/fold_{{fold}}/{family}'))
    args.output.mkdir(parents=True, exist_ok=True)
    rows, all_outputs, skipped = [], {}, []
    for run, family, training_groups, pattern in configs:
        paths = [args.results / pattern.format(fold=i) / 'test_outputs.npz' for i in range(4)]
        if not all(p.exists() for p in paths):
            skipped.append(run + '/' + family)
            continue
        parts, folds = [], []
        for fold, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as z:
                indices = np.asarray(z['indices'])
                _, _, expected = base.split_indices(groups, lookup, fold)
                assert np.array_equal(indices, expected), f'Test identity/order changed: {path}'
                assert np.array_equal(z['y'], y[indices])
                assert np.array_equal(z['groups'], groups[indices])
                if 'probabilities' in z:
                    prob = z['probabilities']
                else:
                    logits = z['logits']
                    if logits.ndim == 3:
                        assert logits.shape[0] == 1
                        logits = logits[0]
                    v = np.exp(logits - logits.max(axis=1, keepdims=True))
                    prob = v / v.sum(axis=1, keepdims=True)
                assert prob.shape == (len(indices), 4) and np.isfinite(prob).all()
                assert np.allclose(prob.sum(axis=1), 1, atol=1e-5)
                parts.append((indices.copy(), prob.copy()))
                folds.append(float((prob.argmax(1) == y[indices]).mean()))
            marker = path.parent / 'COMPLETED.json'
            if marker.exists():
                marker_data = json.loads(marker.read_text())
                expected_hash = marker_data.get('sha256', {}).get(path.name)
                if expected_hash:
                    assert base.sha256(path) == expected_hash, str(path)
        indices = np.concatenate([p[0] for p in parts])
        probabilities = np.concatenate([p[1] for p in parts])
        assert len(indices) == len(y) and np.array_equal(np.sort(indices), np.arange(len(y)))
        order = np.argsort(indices)
        probabilities = probabilities[order]
        metric = base.metrics(y, probabilities, groups)
        row = {'run': run, 'family': family, 'training_groups': training_groups,
               'test_groups_per_fold': 4, 'records': len(y), 'fold_accuracy': folds,
               'accuracy': metric['pooled']['accuracy'],
               'macro_f1': metric['pooled']['macro_f1'],
               'class_recall': metric['pooled']['class_recall'],
               'confusion_matrix': metric['pooled']['confusion_matrix'],
               'prediction_sha256': [base.sha256(p) for p in paths]}
        rows.append(row)
        all_outputs[run + '/' + family] = probabilities
    assert rows, 'No completed models'
    base.write_json(args.output / 'audited_results.json', {
        'hostname': platform.node(), 'feature_hashes': hashes,
        'checked': ['Exact original per-fold test indices/order', 'Exact labels and groups',
                    'All 15999 valid rows tested once per family', 'Finite normalized predictions',
                    'Prediction hashes in completion markers when available'],
        'selection_scope': 'Exploratory reused outer folds; no fresh confirmatory evidence',
        'models': rows, 'incomplete_or_absent': skipped})
    with (args.output / 'model_comparison.csv').open('w', newline='') as stream:
        fields = ['run','family','training_groups','records','accuracy','macro_f1']
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    candidates = [r for r in rows if r['training_groups'] == 12 and
                  r['family'] in ['tabular_mlp','plain_mlp','sign_mlp','plain','residual',
                                  'gn_shape_stats','gn_fixed','bn_fixed']]
    best = max(candidates, key=lambda r: r['accuracy'])
    base.write_json(args.output / 'best_neural_exploratory.json', best)
    colors = ['#64748b' if r['training_groups'] == 8 else '#0f766e' for r in rows]
    fig, ax = plt.subplots(figsize=(12, max(7, len(rows) * .28)))
    pos = np.arange(len(rows))
    ax.barh(pos, [r['accuracy'] * 100 for r in rows], color=colors)
    ax.set_yticks(pos, [r['run'] + '/' + r['family'] for r in rows], fontsize=8)
    for i, r in enumerate(rows):
        ax.text(r['accuracy']*100+.5, i, f"{r['accuracy']*100:.2f}", va='center', fontsize=8)
    ax.axvline(86.55, color='#b45309', linestyle='--', linewidth=1)
    ax.set_xlim(0, 105); ax.invert_yaxis()
    ax.set_xlabel('Pooled held-out accuracy (%)')
    ax.set_title('VibePlace exploratory model search | same 15,999 outer-test records\nGray: 8 training groups; green: 12 after frozen inner selection')
    fig.text(.01, .005, 'Dashed line: VibroTag 86.55%, a different 24-location dataset/protocol; numerical context only.', fontsize=8)
    fig.tight_layout(rect=[0,.02,1,1]); fig.savefig(args.output/'model_comparison.png', dpi=160); plt.close(fig)
    cm = np.asarray(best['confusion_matrix'])
    normalized = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{int(cm[i,j])}\n{100*normalized[i,j]:.1f}%', ha='center', va='center',
                    color='white' if normalized[i,j] > .55 else 'black')
    ax.set_xticks(range(4), base.CLASSES); ax.set_yticks(range(4), base.CLASSES)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title(f"{best['run']}/{best['family']}\nFourfold exploratory accuracy {best['accuracy']:.2%}")
    fig.colorbar(im, ax=ax, label='Within-class fraction')
    fig.tight_layout(); fig.savefig(args.output/'best_neural_confusion.png', dpi=170); plt.close(fig)
    lines = ['# Audited exploratory search', '',
             'All complete models below use the same original whole-batch held-out indices and 15,999 valid records. '
             'Training counts refer to groups per fold. Twelve-group results refit the original training plus validation '
             'groups after freezing inner-selected configurations and epochs. The fourfold estimate combines four distinct models.', '',
             '| Run / family | Training groups | Accuracy | Macro F1 |', '|---|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['run']}/{r['family']} | {r['training_groups']} | {r['accuracy']:.2%} | {r['macro_f1']:.4f} |")
    lines += ['', 'These tests have informed repeated model development. The result is exploratory. '
              'Raw filename, batch ID, date and true label are not predictive inputs. '
              'Independent repeat-placement collection is needed for a final project claim.', '']
    (args.output/'report.md').write_text('\n'.join(lines))
    print('AUDIT PASSED', len(rows), 'model families;', len(y), 'records each')
    print('BEST NEURAL', best['run'], best['family'], best['accuracy'])


if __name__ == '__main__':
    main()

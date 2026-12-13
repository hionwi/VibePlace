"""Compare the newly trained [0,1.5) model with frozen prefix controls."""
import argparse
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from summarize_transformer_first_second import read, digest, require, accuracy, grid, group_map, refit_cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['run', 'prior', 'control', 'mixed']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    require(platform.system() == 'Linux', 'Run result calculations and plots on laboratory Linux')
    folders = {'first_1500ms': args.run, 'first_second': args.prior, 'fixed_3s': args.control, 'mixed_training': args.mixed}
    reports, runs, markers = {}, {}, {}
    for name, folder in folders.items():
        marker, run = read(folder / 'COMPLETED.json'), read(folder / 'run.json')
        require(marker['status'] == 'complete' and marker['run_signature'] == run['run_signature'], 'Uncompleted comparison run')
        require(marker['files']['metrics.json'] == digest(folder / 'metrics.json'), 'Comparison metrics changed')
        reports[name] = read(folder / 'metrics.json')
        runs[name], markers[name] = run, marker
    audit = read(args.run / 'independent_verification.json')
    require(audit['status'] == 'verified', 'Independent verification required')
    require(audit['raw_dsp_check']['status'] == 'passed', 'Raw 1.5-second prefix verification required')
    new = reports['first_1500ms']
    require(new['input_interval_seconds'] == [0, 1.5] and new['duration_seconds'] == 1.5, 'Wrong input interval')
    prior = reports['first_second']
    require(prior['input_interval_seconds'] == [0, 1], 'Wrong one-second comparison')
    for key in ['parent_cache_manifest_sha256', 'parent_cache_records_sha256']:
        require(runs['first_1500ms'][key] == runs['first_second'][key], 'Actual parent cache identity differs')
    for name in ['first_1500ms', 'first_second']:
        require(markers[name]['files']['oof_predictions.npz'] == digest(folders[name] / 'oof_predictions.npz'),
                'Comparison predictions changed')
    scores = {name: row['primary'] for name, row in reports.items() if name != 'mixed_training'}
    scores['mixed_training_first_second'] = reports['mixed_training']['first_second']['metrics']
    classes = new['class_order']
    require(all(row['class_order'] == classes for row in reports.values()), 'Class order changed')
    maps = {name: group_map(score) for name, score in scores.items()}
    for group in range(28):
        require(len({(m[group]['class_index'], m[group]['surface'], m[group]['records']) for m in maps.values()}) == 1,
                'Comparison group identity changed')
    with np.load(args.run / 'oof_predictions.npz', allow_pickle=False) as now, np.load(args.prior / 'oof_predictions.npz', allow_pickle=False) as old:
        for key in ['indices','y','groups','pose','parent_index']:
            require(np.array_equal(now[key], old[key]), 'Prefix comparison parent alignment changed')
    per_class = []
    for i, name in enumerate(classes):
        per_class.append({'surface': name, 'class_index': i, **{
            method + '_recall': score['per_class'][i]['recall'] for method,score in scores.items()}})
    folds = []
    for pose in range(4):
        row = {'pose': pose}
        for name in ['first_1500ms','first_second','fixed_3s']:
            fold = next(f for f in reports[name]['folds'] if f['outer_pose'] == pose)
            row[name + '_accuracy'] = accuracy(fold['metrics'])
            row[name + '_epochs'] = fold['epochs']
        folds.append(row)
    summary = {'status': 'complete', 'input_interval_seconds': [0, 1.5], 'records': 27999, 'independent_placements': 28,
               'accuracies': {name: accuracy(score) for name,score in scores.items()},
               'first_1500ms_minus_first_second_percentage_points': 100 * (accuracy(scores['first_1500ms']) - accuracy(scores['first_second'])),
               'micro_accuracy': scores['first_1500ms']['micro_accuracy'], 'macro_f1': scores['first_1500ms']['macro_f1'],
               'per_class': per_class, 'folds': folds,
               'per_group': [{**maps['first_1500ms'][g], 'prior_first_second_accuracy':maps['first_second'][g]['accuracy'],
                              'difference_percentage_points':100*(maps['first_1500ms'][g]['accuracy']-maps['first_second'][g]['accuracy'])} for g in range(28)],
               'deployment':read(args.run/'deployment/selection.json'),
               'training_cost': {name:refit_cost(folders[name]) for name in ['first_1500ms','first_second','fixed_3s']},
               'source_metrics_sha256': {name:digest(folder/'metrics.json') for name,folder in folders.items()},
               'summary_source_sha256':digest(Path(__file__)),
               'summary_helper_sha256':digest(Path(__file__).with_name('summarize_transformer_first_second.py')),
               'limits':['Same previously inspected dataset reused for a follow-up; no new independent test set.',
                         'Same architecture, row count, group splits and optimizer settings; validation-selected epochs may differ.',
                         'Only 28 independent stationary placements. Actual stop-at-1.5-second capture and phone latency remain unmeasured.']}
    (args.run/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.6))
    for ax,name,title in zip(axes,['first_second','first_1500ms'],['First 1.0 s','First 1.5 s']):
        values=grid(scores[name]);ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        ax.set_yticks(range(7),classes)
        ax.set_xticks(range(4),['Up\nvertical','Down\nvertical','Up\nhorizontal','Down\nhorizontal'])
        ax.set_title(f'{title} training and test | Accuracy: {100*accuracy(scores[name]):.2f}%',loc='left',pad=13,fontweight='bold',fontsize=10.4)
        ax.set_xlabel('Held-out phone screen direction and placement',labelpad=9)
        ax.tick_params(length=0,pad=7)
        for i in range(7):
            for j in range(4):
                value=values[i,j];ax.text(j,i,f'{value:.1f}',ha='center',va='center',color='white' if value>55 else '#182a3b')
    fig.suptitle('Surface classification from the first 1.5 seconds',x=.04,y=.97,ha='left',fontsize=16,fontweight='bold')
    fig.text(.04,.914,'Same FT64 architecture and 27,999 parent recordings; each model uses its own contiguous prefix.',fontsize=10.5,color='#4c5966')
    fig.text(.04,.145,f'1.5 s minus 1.0 s: {summary["first_1500ms_minus_first_second_percentage_points"]:+.2f} pp'
             f'    |    Fixed FT64 3 s control: {100*accuracy(scores["fixed_3s"]):.2f}%',fontsize=10)
    fig.text(.04,.083,'28 stationary placements; repeated recordings within each placement are correlated.',fontsize=9,color='#4c5966')
    fig.text(.04,.040,'Follow-up on previously inspected groups. Raw-prefix DSP verified separately; actual phone stopping latency unmeasured.',fontsize=9,color='#4c5966')
    fig.subplots_adjust(left=.13,right=.982,top=.80,bottom=.285,wspace=.46)
    fig.savefig(args.run/'first_1500ms_results.png',dpi=180,facecolor='white')
    fig.savefig(args.run/'first_1500ms_results.pdf',facecolor='white');plt.close(fig)
    print(json.dumps({k:summary[k] for k in ['accuracies','first_1500ms_minus_first_second_percentage_points','per_class','folds']}),flush=True)


if __name__ == '__main__':
    main()

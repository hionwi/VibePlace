"""Post-test diagnostics of frozen first-second models; no fitting or tuning.

Run on laboratory Linux. Training accuracy measures fit only; distance probes
are descriptive and do not identify physical causes.
"""
import argparse
import hashlib
import json
import platform
import socket
from pathlib import Path

import numpy as np
import torch
from surface_transformer import SurfaceTransformer


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['cache', 'run', 'prior', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    a = parser.parse_args()
    if platform.system() != 'Linux':
        raise RuntimeError('Laboratory Linux only')
    if a.output.exists():
        raise RuntimeError('Use a new output file')
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run, manifest = read(a.run / 'run.json'), read(a.cache / 'manifest.json')
    assert sha(a.cache / 'manifest.json') == run['cache_manifest_sha256']
    arrays = {}
    for name in ['tabular', 'y', 'groups', 'pose']:
        p = a.cache / manifest['arrays'][name]['file']
        assert sha(p) == manifest['arrays'][name]['sha256']
        arrays[name] = np.load(p, allow_pickle=False)
    x, y, groups, pose = [arrays[k] for k in ['tabular', 'y', 'groups', 'pose']]
    classes = manifest['classes']
    train, test = pose != 3, pose == 3
    result = {'scope': 'Post-test diagnosis using fixed checkpoints; no refit or selection',
              'host': socket.gethostname(), 'torch': str(torch.__version__),
              'cache_manifest_sha256': sha(a.cache / 'manifest.json'),
              'script_sha256': sha(Path(__file__)), 'models': {}, 'feature_summaries': []}
    for tag, directory in [('first_second_only', a.run), ('prior_mixed_training', a.prior)]:
        path = directory / 'outer_3/final.pt'
        ck = torch.load(path, map_location='cpu', weights_only=True)
        assert ck['outer_pose'] == 3 and ck['candidate'] == 'ft64'
        assert set(ck['split']['train_groups']) == set(np.unique(groups[train]).tolist())
        model = SurfaceTransformer(ck['model_config']).cuda().eval()
        model.load_state_dict(ck['state_dict'])
        mean = np.array(ck['normalization']['tabular_mean'], np.float32)
        std = np.array(ck['normalization']['tabular_std'], np.float32)
        z = np.clip((x - mean) / std, -8, 8)
        logits, embedded = [], []
        with torch.inference_mode():
            for start in range(0, len(x), 256):
                out, embedding = model(tabular=torch.from_numpy(z[start:start+256]).cuda(), return_embedding=True)
                logits.append(out.cpu().numpy()); embedded.append(embedding.cpu().numpy())
        logits, embedding = np.concatenate(logits), np.concatenate(embedded)
        predictions = logits.argmax(1)
        probs = np.exp(logits - logits.max(1, keepdims=True)); probs /= probs.sum(1, keepdims=True)
        # The seven held-out groups must reproduce their previously frozen test predictions.
        previous = np.load(directory / 'outer_3/test_outputs.npz', allow_pickle=False)
        old_selected = previous['segment_index'] == 0
        assert np.array_equal(previous['y'][old_selected], y[test])
        assert np.array_equal(previous['groups'][old_selected], groups[test])
        assert np.array_equal(previous['prediction'][old_selected], predictions[test])
        model_result = {'checkpoint_sha256': sha(path), 'epochs': ck['epochs'], 'optimizer_steps': ck['optimizer_steps'],
                        'training_first_second_accuracy': float(np.mean(predictions[train] == y[train])),
                        'test_first_second_accuracy': float(np.mean(predictions[test] == y[test])), 'groups': []}
        for group in range(28):
            rows = np.flatnonzero(groups == group)
            model_result['groups'].append({'group': group, 'surface': classes[group//4], 'is_training_group': group%4 != 3,
                'records':len(rows), 'accuracy':float(np.mean(predictions[rows] == y[rows])),
                'predicted_class_counts':dict(zip(classes,np.bincount(predictions[rows],minlength=7).tolist())),
                'median_winning_probability':float(np.median(probs[rows].max(1))),
                'median_true_class_probability':float(np.median(probs[rows,y[rows]])),
                'chronological_quarter_accuracy':[float(np.mean(predictions[s] == y[s])) for s in np.array_split(rows,4)]})
        # Describe where the unseen stone group falls relative to training groups.
        rows = np.flatnonzero(groups == 27)
        model_result['stone_nearest_training_group_centroids'] = {}
        for mode, values in [('audio_features',z[:,:72]),('accel_features',z[:,72:]),('all_features',z),('learned_embedding',embedding)]:
            train_groups = np.unique(groups[train])
            centers = np.stack([np.median(values[groups == g],axis=0) for g in train_groups])
            sample_distances = np.sqrt(((values[rows,None,:] - centers[None,:,:])**2).mean(2))
            nearest = train_groups[sample_distances.argmin(1)]
            query = np.median(values[rows],axis=0)
            center_distances = np.sqrt(((centers-query)**2).mean(1))
            best = np.argsort(center_distances)[:6]
            model_result['stone_nearest_training_group_centroids'][mode] = {
                'definition':'RMS Euclidean distance to training-group componentwise medians; descriptive only',
                'top_training_groups':[{'group':int(train_groups[i]),'surface':classes[int(train_groups[i])//4], 'distance':float(center_distances[i])} for i in best],
                'nearest_group_sample_counts':{str(int(g)):int(np.sum(nearest==g)) for g in np.unique(nearest)}}
        result['models'][tag] = model_result
    names = manifest['preprocessing']['tabular']['columns']
    for group in [12,13,14,15,24,25,26,27]:
        rows = x[groups == group]
        picked = [64,65,66,67,68,72,73,74,84,85]
        result['feature_summaries'].append({'group':group,'surface':classes[group//4],
             'features':{names[i]:{'median':float(np.median(rows[:,i])), 'p10':float(np.percentile(rows[:,i],10)), 'p90':float(np.percentile(rows[:,i],90))} for i in picked}})
    with np.load(a.run/'oof_predictions.npz',allow_pickle=False) as oof:
        wrong=oof['prediction']!=oof['y']; total=int(wrong.sum())
        result['oof_error_concentration']={'total_errors':total,
             'stone_down_horizontal_errors':int(np.sum(wrong & (oof['groups']==27))),
             'sofa_down_horizontal_errors':int(np.sum(wrong & (oof['groups']==23))),
             'remaining_26_group_mean_accuracy':float(np.mean([np.mean(~wrong[oof['groups']==g]) for g in range(28) if g not in [23,27]]))}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'complete','errors':result['oof_error_concentration'],
                      'training_fit':{name:row['training_first_second_accuracy'] for name,row in result['models'].items()}}),flush=True)


if __name__ == '__main__':
    main()

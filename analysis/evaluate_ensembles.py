"""Validate calibration/mixture weights on val groups, evaluate original tests on Linux."""
import argparse
import json
import os
import platform
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features',type=Path,required=True)
    parser.add_argument('--legacy-features',type=Path,required=True)
    parser.add_argument('--legacy-models',type=Path,required=True)
    parser.add_argument('--cnn-models',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if platform.system()!='Linux':raise SystemExit('Laboratory Linux required')
    import numpy as np
    import torch
    import explore_tabular_models as tab
    import train_cnn as base
    import train_cnn_v2 as v2
    from torch_model_v2 import CompactShiftCNN
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'aggregate.json').exists():raise SystemExit('Completed experiment already exists')
    arrays, records, manifest, lookup, hashes=base.load_features(args.features)
    bank=v2.ShiftFeatureBank(arrays,torch.device('cuda'))
    feature=np.load(args.legacy_features)['legacy_fusion']
    y=np.asarray(arrays['y']);groups=np.asarray(arrays['group'])
    names=['ridge','knn','mlp','cnn']
    temperatures=(.5,1.,2.,4.,8.)
    def softmax(x):
        z=x-x.max(axis=1,keepdims=True);p=np.exp(z);return p/p.sum(axis=1,keepdims=True)
    grids=[]
    for i in range(6):
        for j in range(6-i):
            for k in range(6-i-j):grids.append(np.array([i,j,k,5-i-j-k])/5.)
    families=('val_accuracy','val_logloss','equal_four','equal_without_knn')
    oof={name:[] for name in families};audit=[]
    protocol={'models':names,'calibration_temperatures':temperatures,'mixture_weights':'simplex in increments0.2',
              'families':families,'selection':'validation-only temperatures/logloss and either BA or logloss mixture weights; equal mixtures fixed',
              'test_split':'unchanged v1 fourfold','status':'exploratory reuse of already inspected tests',
              'feature_hashes':hashes,'code_sha256':tab.sha256(__file__)}
    tab.write_json(args.output/'protocol.json',protocol)
    for fold in range(4):
        train,val,test=base.split_indices(groups,lookup,fold)
        d=args.output/f'fold_{fold}';d.mkdir(exist_ok=True)
        logits={name:{} for name in names};sources={}
        for family in names[:3]:
            directory=args.legacy_models/f'fold_{fold}'/family
            result=json.loads((directory/'result.json').read_text())
            assert result['selected_config']['view']=='legacy_fusion'
            config=result['selected_config']
            sources[family]=dict(path=str(directory),parameters_sha256=tab.sha256(directory/'parameters.npz'))
            with np.load(directory/'parameters.npz') as p:
                mean,std=p['mean'],p['std']
                for split,indices in (('val',val),('test',test)):
                    x=torch.as_tensor(np.clip((feature[indices]-mean)/std,-8,8),device='cuda')
                    with torch.inference_mode():
                        if family=='ridge':
                            w=torch.as_tensor(p['coefficients'],device='cuda')
                            z=(torch.cat([x,torch.ones((len(x),1),device='cuda')],dim=1)@w).cpu().numpy()
                        elif family=='knn':
                            template=torch.as_tensor(p['templates'],device='cuda');labels=torch.as_tensor(p['labels'],device='cuda')
                            neighbors=tab.nearest_neighbors(x,template,config['distance'],config['k'])
                            prob=tab.neighbor_probabilities(neighbors,labels,config['k'])
                            z=np.log(np.maximum(prob,1e-12))
                        else:
                            model=tab.SmallMLP(x.shape[1],config['hidden']).cuda().eval()
                            model.load_state_dict({k:torch.from_numpy(p[k]) for k in p.files if k not in ('mean','std')})
                            z=model(x).cpu().numpy()
                    logits[family][split]=z
            saved=np.load(directory/'test_outputs.npz')
            assert np.array_equal(saved['indices'],test)
            assert np.array_equal(logits[family]['test'].argmax(1),saved['probabilities'].argmax(1))
        directory=args.cnn_models/'gn_shape_stats'/f'fold_{fold}'
        checkpoint=torch.load(directory/'best.pt',weights_only=True,map_location='cpu')
        model=CompactShiftCNN('gn_shape_stats').cuda().eval();model.load_state_dict(checkpoint['state_dict'])
        norm={key:torch.tensor(value,device='cuda') for key,value in checkpoint['norm'].items() if key.endswith('_mean') or key.endswith('_std')}
        sources['cnn']=dict(path=str(directory),checkpoint_sha256=tab.sha256(directory/'best.pt'))
        for split,indices in (('val',val),('test',test)):
            _,logits['cnn'][split]=v2.evaluate3(model,bank,indices,norm,y,groups,128)
        saved=np.load(directory/'test_outputs.npz')
        assert np.array_equal(saved['indices'],test) and np.array_equal(saved['logits'][0].argmax(1),logits['cnn']['test'].argmax(1))
        calibrated={};chosen=[]
        for name in names:
            scores=[tab.metrics(y[val],softmax(logits[name]['val']/t),groups[val])['batch_balanced']['cross_entropy'] for t in temperatures]
            temperature=temperatures[int(np.argmin(scores))];chosen.append(temperature)
            calibrated[name]={split:softmax(logits[name][split]/temperature) for split in ('val','test')}
        val_stack=np.stack([calibrated[name]['val'] for name in names])
        test_stack=np.stack([calibrated[name]['test'] for name in names])
        grid_metrics=[tab.metrics(y[val],np.einsum('m,mnc->nc',w,val_stack),groups[val]) for w in grids]
        selectors={'val_accuracy':grids[max(range(len(grids)),key=lambda i:tab.preference(grid_metrics[i]))],
                   'val_logloss':grids[min(range(len(grids)),key=lambda i:grid_metrics[i]['batch_balanced']['cross_entropy'])],
                   'equal_four':np.full(4,.25),'equal_without_knn':np.array([1/3,0,1/3,1/3])}
        fold_audit={'fold':fold,'temperatures':dict(zip(names,chosen)),'source_models':sources,'grid_validation':grid_metrics,'families':{}}
        for family,w in selectors.items():
            validation=np.einsum('m,mnc->nc',w,val_stack);pred=np.einsum('m,mnc->nc',w,test_stack)
            row={'weights':dict(zip(names,w.tolist())),'validation':tab.metrics(y[val],validation,groups[val]),'test':tab.metrics(y[test],pred,groups[test])}
            fold_audit['families'][family]=row
            np.savez_compressed(d/(family+'.npz'),indices=test,y=y[test],groups=groups[test],probabilities=pred,val_indices=val,val_probabilities=validation)
            oof[family].append((test,pred));print('fold',fold,family,'test',round(row['test']['pooled']['accuracy'],5),'weights',w,flush=True)
        np.savez_compressed(d/'component_logits.npz',val_indices=val,test_indices=test,**{name+'_'+split:z for name,by_split in logits.items() for split,z in by_split.items()})
        tab.write_json(d/'result.json',fold_audit);audit.append(fold_audit)
    result={'families':{},'folds':audit,'protocol':protocol}
    for family,values in oof.items():
        indices=np.concatenate([i for i,p in values]);p=np.concatenate([p for i,p in values])
        assert len(np.unique(indices))==len(y)
        result['families'][family]=tab.metrics(y[indices],p,groups[indices])
    tab.write_json(args.output/'aggregate.json',result)
    print({k:v['pooled']['accuracy'] for k,v in result['families'].items()},flush=True)


if __name__=='__main__':main()

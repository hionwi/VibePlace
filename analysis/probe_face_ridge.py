"""Measured-gravity gating diagnostic, original groups, laboratory Linux only."""
import argparse
import json
import os
import platform
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,required=True);p.add_argument('--legacy',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if platform.system()!='Linux':raise SystemExit('Laboratory Linux required')
    import numpy as np
    import torch
    import explore_tabular_models as t
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    arrays,m,lookup,records,hashes=t.load_features(a.features)
    x=np.load(a.legacy)['legacy_fusion'];y=np.asarray(arrays['y']);g=np.asarray(arrays['group'])
    z=np.array([r['quality']['accelerometer']['pre_gravity_median_xyz_m_s2'][2] for r in records]);side=(z>=0).astype(int)
    assert np.isfinite(z).all() and np.all(abs(z)>1e-6)
    print('low_absolute_gravity_z_retained',int((abs(z)<5).sum()),flush=True)
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'aggregate.json').exists():raise SystemExit('Existing run')
    def prob(x):
        v=x-x.max(1,keepdims=True);e=np.exp(v);return e/e.sum(1,keepdims=True)
    all_rows=[];oof={mode:[] for mode in ('same_side','shared_and_side')}
    for fold in range(4):
        train,val,test=t.split_indices(g,lookup,fold)
        for mode in oof:
            norm={};matrix=np.empty((len(x),x.shape[1]),np.float64)
            for s in (0,1):
                indices=train[side[train]==s];assert set(y[indices])=={0,1,2,3}
                mu,sigma=t.fit_norm(x,indices,g);norm[s]=(mu,sigma)
                matrix[side==s]=np.clip((x[side==s]-mu)/sigma,-8,8)
            if mode=='shared_and_side':
                matrix=np.c_[matrix,matrix*(2*side[:,None]-1)]
                matrix=np.c_[matrix,side]
            candidates=[];best=None
            for alpha in (1e-5,1e-4,1e-3,.01,.1,1.):
                scores=np.empty((len(x),4));weights={}
                heads=(0,1) if mode=='same_side' else (-1,)
                for s in heads:
                    index=train[side[train]==s] if s>=0 else train
                    query=np.flatnonzero(side==s) if s>=0 else np.arange(len(x))
                    xt=torch.as_tensor(np.c_[matrix[index],np.ones(len(index))],dtype=torch.float64,device='cuda')
                    target=torch.nn.functional.one_hot(torch.tensor(y[index],device='cuda'),4).double()
                    sample=torch.tensor(t.sample_weights(g[index]),device='cuda')
                    penalty=torch.eye(xt.shape[1],device='cuda',dtype=torch.float64)*alpha;penalty[-1,-1]=0
                    coef=torch.linalg.solve((xt.T*sample)@xt/len(index)+penalty,(xt.T*sample)@target/len(index))
                    weights[str(s)]=coef.cpu().numpy()
                    scores[query]=np.c_[matrix[query],np.ones(len(query))]@weights[str(s)]
                validation=t.metrics(y[val],prob(scores[val]),g[val]);candidates.append(dict(alpha=alpha,validation=validation))
                if best is None or t.preference(validation)>t.preference(best['validation']):
                    best=dict(alpha=alpha,validation=validation,scores=scores.copy(),weights=weights)
            predictions=prob(best['scores'][test]);metric=t.metrics(y[test],predictions,g[test])
            row=dict(fold=fold,mode=mode,alpha=best['alpha'],validation=best['validation'],test=metric,candidates=candidates,
                     train_sides=side[train].tolist(),val_sides=np.unique(side[val]).tolist(),test_sides=np.unique(side[test]).tolist())
            all_rows.append(row);oof[mode].append((test,predictions))
            d=a.output/f'{mode}-fold{fold}';d.mkdir(exist_ok=True)
            np.savez_compressed(d/'model.npz',**{'coef_'+k:v for k,v in best['weights'].items()},mean0=norm[0][0],std0=norm[0][1],mean1=norm[1][0],std1=norm[1][1])
            np.savez_compressed(d/'test.npz',indices=test,probabilities=predictions,y=y[test]);t.write_json(d/'result.json',row)
            print(mode,fold,'val',round(best['validation']['pooled']['accuracy'],4),'test',round(metric['pooled']['accuracy'],4),flush=True)
    summary={'results':all_rows,'families':{},'measured_side_only':True,'feature_hashes':hashes,
             'source_sha256':t.sha256(__file__),'note':'Measured pre-gravity z sign; no pose filenames. Original complete test batches. Each val fold only observes one side; alpha transfers to both sides. Exploratory.'}
    for mode,values in oof.items():
        indices=np.concatenate([i for i,_ in values]);predictions=np.concatenate([v for _,v in values])
        summary['families'][mode]=t.metrics(y[indices],predictions,g[indices])
    t.write_json(a.output/'aggregate.json',summary)
    print({k:v['pooled']['accuracy'] for k,v in summary['families'].items()},flush=True)


if __name__=='__main__':main()

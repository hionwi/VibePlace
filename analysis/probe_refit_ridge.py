"""Fixed-alpha ridge refit on all non-test groups, preserving each outer test."""
import argparse
import json
import os
import platform
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('features','legacy','source','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if platform.system()!='Linux':raise SystemExit('Laboratory Linux required')
    import numpy as np
    import torch
    import explore_tabular_models as t
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    arrays,m,lookup,records,hashes=t.load_features(a.features)
    x=np.load(a.legacy)['legacy_fusion'];y=np.asarray(arrays['y']);g=np.asarray(arrays['group'])
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'aggregate.json').exists():raise SystemExit('Completed run exists')
    all_indices=[];all_prob=[];rows=[]
    for fold in range(4):
        oldtrain,oldval,test=t.split_indices(g,lookup,fold);train=np.sort(np.r_[oldtrain,oldval])
        source=a.source/f'fold_{fold}'/'ridge'
        selected=json.loads((source/'result.json').read_text());alpha=selected['selected_config']['alpha']
        old=np.load(source/'test_outputs.npz');assert np.array_equal(test,old['indices'])
        mean,std=t.fit_norm(x,train,g);normalized=np.clip((x-mean)/std,-8,8)
        xt=torch.as_tensor(np.c_[normalized[train],np.ones(len(train))],dtype=torch.float64,device='cuda')
        target=torch.nn.functional.one_hot(torch.tensor(y[train],device='cuda'),4).double()
        sample=torch.tensor(t.sample_weights(g[train]),device='cuda')
        penalty=torch.eye(xt.shape[1],device='cuda',dtype=torch.float64);penalty[-1,-1]=0
        coef=torch.linalg.solve((xt.T*sample)@xt/len(train)+alpha*penalty+1e-7*torch.eye(xt.shape[1],device='cuda',dtype=torch.float64),(xt.T*sample)@target/len(train)).float()
        query=torch.as_tensor(np.c_[normalized[test],np.ones(len(test))],dtype=torch.float32,device='cuda')
        prob=(query@coef).softmax(1).cpu().numpy();metric=t.metrics(y[test],prob,g[test])
        d=a.output/f'fold_{fold}';d.mkdir(exist_ok=True)
        row={'fold':fold,'alpha':alpha,'source_result_sha256':t.sha256(source/'result.json'),'test':metric,
             'inner_train_indices':oldtrain.tolist(),'inner_val_indices':oldval.tolist(),'refit_train_indices':train.tolist(),'test_indices':test.tolist(),
             'test_identical_to_source':True,'refit_train_groups':np.unique(g[train]).tolist(),'test_groups':np.unique(g[test]).tolist()}
        assert not set(g[train])&set(g[test]) and len(np.unique(g[train]))==12
        t.write_json(d/'result.json',row);np.savez(d/'parameters.npz',coefficients=coef.cpu().numpy(),mean=mean,std=std)
        np.savez_compressed(d/'test_outputs.npz',indices=test,y=y[test],probabilities=prob)
        rows.append(row);all_indices.append(test);all_prob.append(prob)
        print('fold',fold,'train',len(train),'test',round(metric['pooled']['accuracy'],5),flush=True)
    indices=np.concatenate(all_indices);prob=np.concatenate(all_prob);assert len(np.unique(indices))==len(y)
    result={'protocol':'v3 all12 non-test-group refit after inner-validation alpha selection','folds':rows,
            'aggregate':t.metrics(y[indices],prob,g[indices]),'feature_hashes':hashes,'source_sha256':t.sha256(__file__),'host':platform.node()}
    t.write_json(a.output/'aggregate.json',result);print('OOF',result['aggregate']['pooled']['accuracy'],flush=True)


if __name__=='__main__':main()

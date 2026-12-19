"""Frozen-backbone CPU Ridge controls C0--C4. No backbone training."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse
import hashlib
import json
import csv
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from layers_KAEM import channel_residual as ridge
from models.MultiScaleSpectralKAEM_MSE_RevIN_nobaseline import Model


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def stats(x,r):
    pairs=[(np.ascontiguousarray(x[:,c]),np.ascontiguousarray(r[:,c])) for c in range(7)]
    return (np.stack([v.T@v for v,y in pairs]),np.stack([v.T@y for v,y in pairs]),
            np.square(r).sum((0,2)),len(x)*r.shape[-1])


def loss(w,st):
    g,h,rr,n=st
    return (rr-2*np.einsum('cij,cij->c',w,h)+np.einsum('cij,cij->c',w,g@w))/n


def candidates(st,grid,shared=False):
    g,h,_,_=st
    if shared: g,h=g.sum(0,keepdims=True),h.sum(0,keepdims=True)
    e,v=np.linalg.eigh(g); proj=v.transpose(0,2,1)@h
    return [v@(proj/(np.maximum(e,0)[...,None]+a)) for a in grid]


def choose(ws,st,gate=False,per_channel=False):
    scores=np.array([loss(w,st) for w in ws])
    if per_channel:
        idx=scores.argmin(0); w=np.stack([ws[i][c] for c,i in enumerate(idx)])
    else:
        i=int((np.minimum(scores,st[2]/st[3]) if gate else scores).mean(1).argmin())
        idx=np.full(7,i); w=ws[i].copy()
    if gate:
        on=loss(w,st)<st[2]/st[3];w[~on]=0
    else: on=np.ones(7,dtype=bool)
    return w,idx,on


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path,required=True)
    a=ap.parse_args();ck=a.checkpoint
    out=ROOT/'results/residual_ridge_alpha_followup';out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ck/'config.json').read_text())
    ref=json.loads((ck/'residual_ridge/report.json').read_text())
    files=[ck/'checkpoint.pth',ck/'config.json',ROOT/'dataset/ETTh2.csv']
    hashes={str(p):sha(p) for p in files}
    torch.set_num_threads(4)
    model=Model(active_bands=len(cfg['active_bands']),basis_type=cfg['basis_type'],
        legendre_degree=cfg['basis_count'],conditioner_type='two_stream',hidden=cfg['hidden'],
        dropout=cfg['dropout'],cmax=cfg['cmax'],order=cfg['order'],radius=cfg['radius'],
        intervals=cfg['intervals'],revin_affine=cfg['revin_affine'],**cfg['two_stream_config']).float()
    model.load_state_dict(torch.load(ck/'checkpoint.pth',map_location='cpu',weights_only=True),strict=True)
    model.eval().requires_grad_(False)
    frame=pd.read_csv(ROOT/'dataset/ETTh2.csv');channels=list(frame.columns[1:])
    assert channels==cfg['channels']
    raw=frame.iloc[:,1:].to_numpy(dtype=np.float64)
    scaler=StandardScaler().fit(raw[:8640]);data={}
    for split,(start,end) in {'train':(0,8640),'val':(8544,11520)}.items():
        values=scaler.transform(raw[start:end]).astype(np.float32)
        windows=np.lib.stride_tricks.sliding_window_view(values,192,axis=0).transpose(0,2,1)
        xx,rr=[],[]
        for i in range(0,len(windows),64):
            batch=torch.from_numpy(windows[np.arange(i,min(i+64,len(windows)))].copy())
            x,y=batch[:,:96],batch[:,96:]
            pred=model(x)
            xx.append(ridge.features(x.transpose(1,2)))
            rr.append((y.double()-pred.double()).transpose(1,2).numpy())
        data[split]=(np.concatenate(xx),np.concatenate(rr))
        print('CPU extraction:',split,len(windows),flush=True)
    xt,rt=data['train'];xv,rv=data['val'];grid=ref['alpha_grid']
    ws=candidates(stats(xt,rt),grid)
    mid=len(xv)//2
    splits={'val':(xv,rv),'val1':(xv[:mid-95],rv[:mid-95]),'val2':(xv[mid:],rv[mid:])}
    # Three expanding rolling origins. All 192 raw timestamps are disjoint
    # across each fit/hold boundary and across adjacent hold blocks.
    edges=np.linspace(len(xt)//2,len(xt),4,dtype=int)
    folds=[];scores=[]
    for k,(start,end) in enumerate(zip(edges[:-1],edges[1:])):
        start,end=int(start),int(end)
        fit_end=start-191
        hold_end=end-191 if k<2 else end
        assert fit_end-1+191<start
        st=stats(xt[:fit_end],rt[:fit_end]);hold=stats(xt[start:hold_end],rt[start:hold_end])
        fw=candidates(st,grid)
        scores.append(np.vstack([np.array([loss(w,hold) for w in fw]),hold[2]/hold[3]]))
        folds.append(dict(fit_end=fit_end,hold_start=start,hold_end=hold_end,gap_windows=191))
        print('Rolling fold completed',k+1,flush=True)
    scores=np.array(scores)
    def select(score,one_se,allow_none):
        # Alpha order is ascending; None is treated as maximal regularization.
        usable=score if allow_none else score[:,:len(grid)]
        means=usable.mean(0);se=usable.std(0,ddof=1)/np.sqrt(len(usable))
        best=means.argmin(0);chosen=best.copy();limits=means[best,np.arange(7)]
        if one_se:
            limits=limits+se[best,np.arange(7)]
            for c in range(7): chosen[c]=np.flatnonzero(means[:,c]<=limits[c])[-1]
        weights=np.stack([np.zeros((96,96)) if i==len(grid) else ws[i][c] for c,i in enumerate(chosen)])
        return weights,[None if i==len(grid) else float(grid[i]) for i in chosen],dict(
            candidate_mean=means.tolist(),candidate_se=se.tolist(),limits=limits.tolist())
    experiments={}
    for name,one_se,off in [('E1_rolling',False,False),('E2_oneSE',True,False),('E3_oneSE_None',True,True)]:
        experiments[name]=select(scores,one_se,off)
    # Alpha selection uses Val-1 only. Val-2 does not enter the selector.
    blocks=[]
    for start,end in zip(np.linspace(0,mid-95,4,dtype=int)[:-1],np.linspace(0,mid-95,4,dtype=int)[1:]):
        # Adjacent validation blocks have disjoint target timestamps.
        end=int(end)-95
        hold=stats(xv[int(start):end],rv[int(start):end])
        blocks.append(np.vstack([np.array([loss(w,hold) for w in ws]),hold[2]/hold[3]]))
    experiments['E4_Val1_oneSE_None']=select(np.array(blocks),True,True)
    experiments['D1_rolling_min_None']=select(scores,False,True)
    experiments['D2_Val1_min_None']=select(np.array(blocks),False,True)
    results={}
    for name,(weights,alpha,selection) in experiments.items():
        result=dict(alpha=alpha,selection=selection,metrics={})
        for split,(x,residual) in splits.items():
            e=residual-np.einsum('nci,cij->ncj',x,weights,optimize=True)
            channel=np.square(e).mean((0,2));bandsum=np.zeros(6)
            for i in range(0,len(e),128):
                spectrum=model.wavelet(torch.from_numpy(e[i:i+128]))
                a4,*bands=spectrum.split(model.wavelet.band_sizes,-1);dc=a4.mean(-1,keepdim=True)
                energies=[(dc.square()*a4.shape[-1]).sum(),(a4-dc).square().sum()]
                energies.extend(b.square().sum() for b in bands)
                bandsum+=np.array([v.item() for v in energies])
            band=bandsum/(len(e)*7*96)
            assert abs(band.sum()-channel.mean())<1e-7
            result['metrics'][split]=dict(mse=float(channel.mean()),channel_mse=channel.tolist(),
                 band_mse=dict(zip(['a4_dc','a4_shape','d4','d3','d2','d1'],band.tolist())))
        results[name]=result;ridge.save(out/(name+'_weights.npz'),weights,channels)
        print(name,alpha,{s:m['mse'] for s,m in result['metrics'].items()},flush=True)
    old=json.loads((ROOT/'results/residual_ridge_step1/report.json').read_text())
    c3=old['controls']['C3']['metrics'];c0=old['controls']['C0']['metrics']
    criteria={}
    for name,res in results.items():
        val=res['metrics']['val']['mse'];v2=res['metrics']['val2']['mse']
        gap=abs(val-c3['val']['mse']);gap2=abs(v2-c3['val2']['mse'])
        stable=v2<=c0['val2']['mse'] and gap2<=0.0005
        criteria[name]=dict(passed=gap<=0.0005 and stable,val_gap_C3=gap,val2_gap_C3=gap2,
            val2_gain_C0=c0['val2']['mse']-v2,val2_stable=stable)
    assert all(sha(Path(p))==h for p,h in hashes.items())
    report=dict(experiments=results,criteria=criteria,channels=channels,alpha_grid=grid,folds=folds,
       source_hashes=hashes,threshold=0.0005,checkpoint_selection_completed=False,
       oneSE='Largest alpha (None considered strongest) within mean(best)+SE(best); SE across 3 temporal blocks.',
       notes=['Fixed backbone and Train scaler reused; this is conditional Ridge OOF, not full pipeline OOF.',
       'One checkpoint available: Val2 evaluates the fixed checkpoint, no new checkpoint selection performed.',
       'Backbone previously selected on full Val; Val2 also examined in step1, so not an untouched holdout.',
       'Three temporal blocks provide a heuristic SE, not independent statistical evidence.',
       'E1-E3 use rolling Train only; E4 uses Val1 only for alpha. No test evaluation or selection.'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['experiment','split','mse']+channels+['a4_dc','a4_shape','d4','d3','d2','d1'])
        for name,res in results.items():
            for split,m in res['metrics'].items():writer.writerow([name,split,m['mse']]+m['channel_mse']+list(m['band_mse'].values()))
    print(json.dumps(criteria,indent=2),flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):main()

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
    return (np.einsum('nci,ncj->cij',x,x,optimize=True),
            np.einsum('nci,ncj->cij',x,r,optimize=True),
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
    out=ROOT/'results/residual_ridge_step1';out.mkdir(parents=True,exist_ok=True)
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
    train=stats(xt,rt);val=stats(xv,rv)
    ws=candidates(train,grid)
    pooled=[np.broadcast_to(w,(7,96,96)).copy() for w in candidates(train,grid,True)]
    controls={'C0':(np.zeros((7,96,96)),[None]*7,[False]*7)}
    for name,cands,gate,per in [('C1',pooled,False,False),('C2',ws,False,False),
                              ('C2b',ws,True,False),('C3',ws,True,True)]:
        w,idx,on=choose(cands,val,gate,per)
        controls[name]=(w,[float(grid[i]) if enabled else None for i,enabled in zip(idx,on)],on.tolist())
    # Expanding train folds. Last training target precedes first OOF target.
    edges=np.linspace(len(xt)//2,len(xt),4,dtype=int)
    fold_scores=np.zeros((len(grid),7));zero=np.zeros(7);count=0;folds=[]
    for start,end in zip(edges[:-1],edges[1:]):
        fit_end=int(start)-95
        assert fit_end-1+191 < int(start)+96
        train_fold=stats(xt[:fit_end],rt[:fit_end]);hold=stats(xt[start:end],rt[start:end])
        fw=candidates(train_fold,grid)
        fold_scores+=np.array([loss(w,hold) for w in fw])*hold[3]
        zero+=hold[2];count+=hold[3]
        folds.append(dict(fit_windows=fit_end,oof_start=int(start),oof_end=int(end),purge_windows=95))
    idx=fold_scores.argmin(0);on=fold_scores[idx,np.arange(7)]<zero
    w=np.stack([ws[i][c] if enabled else np.zeros((96,96)) for c,(i,enabled) in enumerate(zip(idx,on))])
    controls['C4']=(w,[float(grid[i]) if enabled else None for i,enabled in zip(idx,on)],on.tolist())
    mid=len(xv)//2
    splits={'train':(xt,rt),'val':(xv,rv),'val1':(xv[:mid-95],rv[:mid-95]),'val2':(xv[mid:],rv[mid:])}
    results={}
    for name,(w,alpha,on) in controls.items():
        result=dict(alpha=alpha,channel_enabled=on,metrics={})
        for split,(x,r) in splits.items():
            residual=r-np.einsum('nci,cij->ncj',x,w,optimize=True)
            channel=np.square(residual).mean((0,2))
            # Orthogonal Parseval energy in original standardized forecast units.
            band_total=np.zeros(6)
            for i in range(0,len(residual),128):
                spec=model.wavelet(torch.from_numpy(residual[i:i+128]))
                a4,*bands=spec.split(model.wavelet.band_sizes,-1)
                dc=a4.mean(-1,keepdim=True)
                energies=[(dc.square()*a4.shape[-1]).sum(),(a4-dc).square().sum()]
                energies.extend(b.square().sum() for b in bands)
                band_total+=np.array([v.item() for v in energies])
            components=band_total/(len(residual)*7*96)
            assert abs(components.sum()-channel.mean())<1e-7
            result['metrics'][split]=dict(mse=float(channel.mean()),channel_mse=channel.tolist(),
                band_mse=dict(zip(['a4_dc','a4_shape','d4','d3','d2','d1'],components.tolist())),windows=len(x))
        results[name]=result
        ridge.save(out/(name+'_weights.npz'),w,channels)
        print(name,'val',result['metrics']['val']['mse'],flush=True)
    baseline=results['C0']['metrics']
    for result in results.values():
        for split,m in result['metrics'].items():m['gain_vs_C0']=baseline[split]['mse']-m['mse']
    m=lambda name,split='val':results[name]['metrics'][split]['mse']
    gain=m('C0')-m('C3');ratio=(m('C0')-m('C1'))/gain if gain>0 else None
    gap2=abs(m('C2')-m('C3'));gap2b=abs(m('C2b')-m('C3'));gap4=abs(m('C4')-m('C3'))
    stable=(m('C4','val2')<=m('C0','val2') and abs(m('C4','val2')-m('C3','val2'))<=0.0005)
    criteria={
      'C1_recovers_80_percent_gain':dict(pass_=ratio is not None and ratio>=0.8,value=ratio,threshold=0.8),
      'C2_close_to_C3':dict(pass_=gap2<=0.0003,value=gap2,threshold=0.0003),
      'C2b_close_to_C3':dict(pass_=gap2b<=0.0003,value=gap2b,threshold=0.0003),
      'C3_clearly_beats_C2_and_C2b':dict(pass_=m('C2')-m('C3')>0.0003 and m('C2b')-m('C3')>0.0003,
         value=[m('C2')-m('C3'),m('C2b')-m('C3')],threshold=0.0003),
      'C4_close_to_C3_and_stable_Val2':dict(pass_=gap4<=0.0005 and stable,value=gap4,threshold=0.0005,val2_stable=stable),
      'C4_significantly_worse':dict(pass_=m('C4')-m('C3')>0.0005,value=m('C4')-m('C3'),threshold=0.0005)}
    # Independent shared-module C3 regression on identical extracted data.
    w3,a3=ridge.fit(xt,rt,xv,rv,grid)
    module_gap=abs(float(np.square(rv-np.einsum('nci,cij->ncj',xv,w3)).mean())-m('C3'))
    assert module_gap<1e-6
    assert all(sha(Path(p))==h for p,h in hashes.items())
    report=dict(controls=results,criteria=criteria,channels=channels,alpha_grid=grid,folds=folds,
        device='CPU',solver='float64 eigendecomposition, unnormalized SSE + alpha ||B||^2',
        module_C3_mse_gap=module_gap,source_hashes=hashes,
        val_partition=dict(val1_windows=mid-95,purged_windows=95,val2_windows=len(xv)-mid),
        definitions=dict(C1='shared B and alpha; no channel fallback',C2='per-channel B, one alpha; no fallback',
        C2b='per-channel B, one alpha, per-channel fallback selected on full Val',
        C3='per-channel B and alpha, per-channel fallback selected on full Val',
        C4='per-channel B, alpha and fallback selected on pooled rolling Train-OOF; refit on full Train'),
        caveats=['C1-C3 and C2b select on full Val; Val1/Val2 are descriptive diagnostics, not untouched holdouts.',
        'C4 is conditional Ridge OOF: fixed backbone trained on full Train and selected on Val.',
        'Stable Val2 means gain >= 0 vs C0 and absolute gap to C3 <= 0.0005.',
        'Clearly beats/significantly worse use the supplied closeness thresholds as operational definitions.'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['control','split','mse','gain_vs_C0']+channels+['a4_dc','a4_shape','d4','d3','d2','d1'])
        for name,result in results.items():
            for split,mtr in result['metrics'].items():writer.writerow([name,split,mtr['mse'],mtr['gain_vs_C0']]+mtr['channel_mse']+list(mtr['band_mse'].values()))
    print(json.dumps(criteria,indent=2),flush=True)


if __name__=='__main__':main()

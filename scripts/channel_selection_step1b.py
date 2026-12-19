"""Step 1B: frozen CPU float64 channel-selection diagnostics, Train/Val only."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse, csv, hashlib, json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.MultiScaleSpectralKAEM_MSE_RevIN_nobaseline import Model
BANDS=['a4_dc','a4_shape','d4','d3','d2','d1']


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def stats(x,r):
    pairs=[(np.ascontiguousarray(x[:,c]),np.ascontiguousarray(r[:,c])) for c in range(7)]
    return dict(g=np.stack([a.T@a for a,b in pairs]),h=np.stack([a.T@b for a,b in pairs]),
                rr=np.square(r).sum((0,2)),n=len(x)*r.shape[-1])


def solve(st,grid,shared=False):
    g,h=st['g'],st['h']
    if shared:g,h=g.sum(0,keepdims=True),h.sum(0,keepdims=True)
    eig,vec=np.linalg.eigh(g);rhs=vec.transpose(0,2,1)@h
    out=[vec@(rhs/(np.maximum(eig,0)[...,None]+a)) for a in grid]
    if shared:out=[np.broadcast_to(b,(7,96,96)).copy() for b in out]
    return np.stack(out)


def terms(b,st):
    return np.einsum('cij,cij->c',b,st['h']),np.einsum('cij,cij->c',b,st['g']@b)


def mse(b,g,st):
    rd,dd=terms(b,st)
    return (st['rr']-2*g*rd+g*g*dd)/st['n']


def gate(b,st,kind,eta=0.):
    rd,dd=terms(b,st)
    if kind=='none':return np.ones(7),0.
    if kind=='binary':return (2*rd>dd).astype(np.float64),0.
    penalty=float(eta*dd.mean())
    return np.clip(np.divide(rd,dd+penalty,out=np.zeros_like(rd),where=dd+penalty>0),0,1),penalty


def spec(model,residual):
    total=np.zeros((7,6))
    for i in range(0,len(residual),128):
        spectrum=model.wavelet(torch.from_numpy(np.ascontiguousarray(residual[i:i+128])))
        a4,*bs=spectrum.split(model.wavelet.band_sizes,-1);dc=a4.mean(-1,keepdim=True)
        energies=[(dc.square()*a4.shape[-1]).sum((0,2)),(a4-dc).square().sum((0,2))]
        energies.extend(b.square().sum((0,2)) for b in bs)
        total+=torch.stack(energies,-1).numpy()
    result=total/(len(residual)*96)
    assert np.max(np.abs(result.sum(-1)-np.square(residual).mean((0,2))))<1e-7
    return result


def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
    raise TypeError(type(x))


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path,required=True);a=ap.parse_args()
    ck=a.checkpoint;out=ROOT/'results/channel_selection_step1b';out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ck/'config.json').read_text());old=json.loads((ROOT/'results/residual_ridge_step1/report.json').read_text())
    ref=json.loads((ck/'residual_ridge/report.json').read_text());grid=np.array(old['alpha_grid'])
    inventory=[]
    for folder in [ROOT/'results/residual_ridge_step0',ROOT/'results/residual_ridge_step1',
                   ROOT/'results/residual_ridge_alpha_followup',ROOT/'results/per_channel_residual_ridge_20261213',ck/'residual_ridge']:
        for f in sorted(folder.iterdir()):
            if f.name not in ('report.json','selection.json','metrics.csv'):continue
            text=f.read_text();obj=list(csv.DictReader(text.splitlines())) if f.suffix=='.csv' else json.loads(text)
            inventory.append(dict(path=str(f),sha256=digest(f),records_or_keys=len(obj),read_complete=True))
    provenance={str(p):digest(p) for p in [ck/'checkpoint.pth',ck/'config.json',ROOT/'dataset/ETTh2.csv']}
    # Hashing entire CSV is provenance only. Numerical loading stops at Val's end.
    torch.set_num_threads(4)
    model=Model(active_bands=len(cfg['active_bands']),basis_type=cfg['basis_type'],legendre_degree=cfg['basis_count'],
        conditioner_type='two_stream',hidden=cfg['hidden'],dropout=cfg['dropout'],cmax=cfg['cmax'],
        order=cfg['order'],radius=cfg['radius'],intervals=cfg['intervals'],revin_affine=cfg['revin_affine'],**cfg['two_stream_config']).double()
    state=torch.load(ck/'checkpoint.pth',map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True);model.eval().requires_grad_(False)
    before={k:v.clone() for k,v in model.state_dict().items()}
    frame=pd.read_csv(ROOT/'dataset/ETTh2.csv',nrows=11520)
    channels=list(frame.columns[1:]);assert channels==cfg['channels']
    raw=frame.iloc[:,1:].to_numpy(dtype=np.float64);assert len(raw)==11520
    scaler=StandardScaler().fit(raw[:8640]);data={}
    cache=out/'train_val_cpu64_predictions.npz'
    cache_key=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
    if cache.exists():
        with np.load(cache,allow_pickle=False) as f:
            assert str(f['key'])==cache_key
            for split in ('train','val'):data[split]=(f[split+'_x'].copy(),f[split+'_r'].copy())
        print('Loaded CPU float64 Train/Val cache',flush=True)
    else:
        arrays={}
        for split,(start,end) in {'train':(0,8640),'val':(8544,11520)}.items():
            values=scaler.transform(raw[start:end])
            windows=np.lib.stride_tricks.sliding_window_view(values,192,axis=0).transpose(0,2,1)
            xx,rr,pp=[],[],[]
            for i in range(0,len(windows),64):
                batch=torch.from_numpy(windows[np.arange(i,min(i+64,len(windows)))].copy())
                x,y=batch[:,:96],batch[:,96:];prediction=model(x)
                xx.append((x.transpose(1,2)-x.transpose(1,2).mean(-1,keepdim=True)).numpy())
                rr.append((y-prediction).transpose(1,2).numpy());pp.append(prediction.transpose(1,2).numpy())
            data[split]=(np.concatenate(xx),np.concatenate(rr))
            arrays.update({split+'_x':data[split][0],split+'_r':data[split][1],split+'_pred':np.concatenate(pp)})
            print('CPU float64 forward complete:',split,len(windows),flush=True)
        np.savez_compressed(cache,key=np.array(cache_key),**arrays)
    xt,rt=data['train'];xv,rv=data['val'];mid=len(xv)//2
    splits={'Train':(xt,rt),'Val1':(xv[:mid-95],rv[:mid-95]),'Val2':(xv[mid:],rv[mid:]),'Val':(xv,rv)}
    full=stats(xt,rt);pc=solve(full,grid);shared=solve(full,grid,True)
    validation=stats(xv,rv);val1=stats(*splits['Val1'])
    # Reproduce existing C4 folds and selector; no new OOF-alpha search.
    folds=[];oof_score=np.zeros((len(grid),7));oof_rr=np.zeros(7);oof_n=0
    for f in old['folds']:
        fit_end=f['fit_windows'];s=f['oof_start'];e=f['oof_end']
        assert fit_end-1+191<s+96
        xp,rp=xt[s:e],rt[s:e];hold=stats(xp,rp)
        fp=solve(stats(xt[:fit_end],rt[:fit_end]),grid)
        fs=solve(stats(xt[:fit_end],rt[:fit_end]),grid,True)
        for j,b in enumerate(fp):oof_score[j]+=mse(b,np.ones(7),hold)*hold['n']
        oof_rr+=hold['rr'];oof_n+=hold['n']
        folds.append(dict(meta=f,x=xp,r=rp,pc=fp,shared=fs))
    oof_score/=oof_n
    finite4=oof_score.argmin(0)
    alpha4=np.array([np.argmin(abs(grid-a)) if a is not None else finite4[c] for c,a in enumerate(old['controls']['C4']['alpha'])])
    mask4=np.array(old['controls']['C4']['channel_enabled'],dtype=np.float64)
    def make(name,kind,indices,g,penalty=0.,eta=0.,selection=None):
        source=shared if kind=='shared' else pc
        return dict(name=name,kind=kind,indices=np.array(indices,dtype=int),
            b=np.stack([source[j,c] for c,j in enumerate(indices)]),gate=np.array(g),lambda_g=penalty,eta=eta,selection=selection)
    def select_common(name,cands,kind,st,gkind,eta=0.):
        choices=[]
        for j,b in enumerate(cands):
            gates,penalty=gate(b,st,gkind,eta);choices.append((float(mse(b,gates,st).mean()),j,gates,penalty))
        best=min(choices,key=lambda z:z[0]);_,j,g,penalty=best
        return make(name,kind,[j]*7,g,penalty,eta)
    def select_individual(st):
        scores=np.array([mse(b,np.ones(7),st) for b in pc]);idx=scores.argmin(0)
        b=np.stack([pc[j,c] for c,j in enumerate(idx)]);g,_=gate(b,st,'binary')
        return idx,g
    protocols={}
    for protocol,selector in [('A_FullVal',validation),('B_Val1',val1)]:
        idx3,g3=select_individual(selector)
        if protocol=='A_FullVal':
            # Keep exact finite alphas/masks of saved C3 to isolate C4's failure.
            idx3=np.array([np.argmin(abs(grid-v)) if v is not None else idx3[c] for c,v in enumerate(old['controls']['C3']['alpha'])])
            g3=np.array(old['controls']['C3']['channel_enabled'],dtype=np.float64)
        methods={}
        methods['C0']=make('C0','pc',[0]*7,np.zeros(7))
        methods['C1']=select_common('C1',shared,'shared',selector,'none')
        methods['C2']=select_common('C2',pc,'pc',selector,'none')
        methods['C2b']=select_common('C2b',pc,'pc',selector,'binary')
        methods['C3']=make('C3','pc',idx3,g3)
        methods['C4']=make('C4','pc',alpha4,mask4)
        methods['C5']=select_common('C5',shared,'shared',selector,'binary')
        methods['C6']=select_common('C6',pc,'pc',selector,'binary')
        methods['C7']=select_common('C7',pc,'pc',selector,'continuous')
        methods['C8']=select_common('C8',pc,'pc',selector,'continuous',0.1)
        # Sensitivity values are predetermined, not tuned on Val2.
        methods['C8_eta0.01']=select_common('C8_eta0.01',pc,'pc',selector,'continuous',0.01)
        methods['C8_eta1']=select_common('C8_eta1',pc,'pc',selector,'continuous',1.)
        methods['Mask3_Alpha4']=make('Mask3_Alpha4','pc',alpha4,g3)
        methods['Mask4_Alpha3']=make('Mask4_Alpha3','pc',idx3,mask4)
        assert np.array_equal(methods['C6']['b'],methods['C2b']['b'])
        assert np.array_equal(methods['C6']['gate'],methods['C2b']['gate'])
        assert len(set(methods['C5']['indices']))==1
        assert np.all(methods['C5']['b']==methods['C5']['b'][:1])
        protocols[protocol]=methods
    baseline={}
    for split,(x,r) in splits.items():baseline[split]=dict(mse=np.square(r).mean((0,2)),bands=spec(model,r))
    ox=np.concatenate([f['x'] for f in folds]);orr=np.concatenate([f['r'] for f in folds])
    baseline['TrainOOF']=dict(mse=np.square(orr).mean((0,2)),bands=spec(model,orr))
    rows=[];results={};stability=[];spectral_cache={}
    for protocol,methods in protocols.items():
        results[protocol]={}
        for name,method in methods.items():
            b,g=method['b'],method['gate'];metrics={}
            for split in list(splits)+['TrainOOF']:
                if split=='TrainOOF':
                    ds=[];rs=[]
                    for fold in folds:
                        fb=np.stack([fold[method['kind']][j,c] for c,j in enumerate(method['indices'])])
                        if name=='C0':fb=np.zeros_like(fb)
                        ds.append(np.einsum('nci,cij->ncj',fold['x'],fb,optimize=True)*g[None,:,None]);rs.append(fold['r'])
                    correction=np.concatenate(ds);residual=np.concatenate(rs)
                else:
                    x,residual=splits[split];correction=np.einsum('nci,cij->ncj',x,b,optimize=True)*g[None,:,None]
                after=residual-correction;cmse=np.square(after).mean((0,2))
                key=(split,method['kind'],tuple(method['indices']),b.tobytes(),g.tobytes())
                if key not in spectral_cache:spectral_cache[key]=spec(model,after)
                bands=spectral_cache[key]
                base=baseline[split];gain=base['mse']-cmse;bgain=base['bands']-bands
                rms=np.sqrt(np.square(correction).mean((0,2)))
                metrics[split]=dict(mse=float(cmse.mean()),gain=float(gain.mean()),baseline_mse=base['mse'],
                    channel_mse=cmse,channel_gain=gain,band_mse=bands,band_gain=bgain,correction_rms=rms)
                for c,ch in enumerate(channels):
                    active=float(g[c]);finite=float(grid[method['indices'][c]])
                    row=dict(protocol=protocol,control=name,split=split,channel=ch,baseline_mse=float(base['mse'][c]),
                        alpha_selected=finite if active else None,alpha_finite=finite,gate=active,
                        mse_before=float(base['mse'][c]),mse_after=float(cmse[c]),gain=float(gain[c]),
                        correction_rms=float(rms[c]),B_frobenius_full_train=float(np.linalg.norm(b[c])) if name!='C0' else 0.,
                        effective_B_norm_full_train=float(np.linalg.norm(b[c])*active),lambda_g=method['lambda_g'])
                    row.update({band+'_gain':float(bgain[c,i]) for i,band in enumerate(BANDS)})
                    row.update({band+'_mse_before':float(base['bands'][c,i]) for i,band in enumerate(BANDS)})
                    row.update({band+'_mse_after':float(bands[c,i]) for i,band in enumerate(BANDS)})
                    rows.append(row)
            # Fixed alpha/gate on four chronological Val blocks; no reselection.
            edges=np.linspace(0,len(xv),5,dtype=int)
            seg_gain=[];local_gates=[];raw_gains=[]
            for k,(s,e) in enumerate(zip(edges[:-1],edges[1:])):
                e=int(e)-95 if k<3 else int(e);s=int(s)
                sx,sr=xv[s:e],rv[s:e];st=stats(sx,sr)
                gain=st['rr']/st['n']-mse(b,g,st)
                gate_kind='continuous' if name.startswith(('C7','C8')) else 'binary'
                local,_=gate(b,st,gate_kind,method['eta'])
                seg_gain.append(gain);local_gates.append(local);raw_gains.append(st["rr"]/st["n"]-mse(b,np.ones(7),st))
            seg_gain=np.array(seg_gain);local_gates=np.array(local_gates);raw_gains=np.array(raw_gains)
            for c,ch in enumerate(channels):
                v=seg_gain[:,c];tol=1e-10
                status='changes_sign' if np.any(v>tol) and np.any(v<-tol) else ('positive_all' if np.all(v>tol) else ('negative_all' if np.all(v<-tol) else 'zero_or_mixed_zero'))
                stability.append(dict(protocol=protocol,control=name,channel=ch,status=status,
                    segment_gain=v.tolist(),ungated_segment_gain=raw_gains[:,c].tolist(),local_gate=local_gates[:,c].tolist(),fixed_gate=float(g[c])))
            results[protocol][name]=dict(alpha_finite=grid[method['indices']],gate=g,lambda_g=method['lambda_g'],
                eta=method['eta'],kind=method['kind'],metrics=metrics)
            np.savez_compressed(out/(protocol+'_'+name+'_weights.npz'),B=b,gate=g,alpha_finite=grid[method['indices']],channels=np.array(channels))
            print(protocol,name,'Val',metrics['Val']['mse'],'Val2',metrics['Val2']['mse'],flush=True)
    decomposition={}
    for protocol,methods in results.items():
        decomposition[protocol]={}
        for split in ('TrainOOF','Val1','Val2','Val'):
            m4=methods['C4']['metrics'][split]['channel_mse'];m3=methods['C3']['metrics'][split]['channel_mse']
            swapm=methods['Mask3_Alpha4']['metrics'][split]['channel_mse'];swapa=methods['Mask4_Alpha3']['metrics'][split]['channel_mse']
            mask=.5*((m4-swapm)+(swapa-m3));alpha=.5*((m4-swapa)+(swapm-m3))
            assert np.allclose(mask+alpha,m4-m3,atol=1e-12,rtol=0)
            decomposition[protocol][split]=dict(channel_C4_minus_C3=m4-m3,mask_contribution=mask,
                alpha_contribution=alpha,mean_mask=float(mask.mean()),mean_alpha=float(alpha.mean()),
                mean_total=float((m4-m3).mean()))
    gaps={name:abs(results['A_FullVal'][name]['metrics']['Val']['mse']-old['controls'][name]['metrics']['val']['mse']) for name in ('C0','C2b','C3','C4')}
    assert max(gaps[n] for n in ('C0','C2b','C3'))<=1e-6,('CPU64 reproduction differs',gaps)
    assert gaps['C4']<=1e-5,('C4 CPU64 numerical drift too large',gaps)
    for protocol,methods in results.items():
        selector='Val' if protocol=='A_FullVal' else 'Val1'
        assert methods['C7']['metrics'][selector]['mse']<=methods['C6']['metrics'][selector]['mse']+1e-10
        assert methods['C7']['metrics'][selector]['mse']<=methods['C8']['metrics'][selector]['mse']+1e-10
        assert methods['C6']['metrics'][selector]['mse']<=methods['C2']['metrics'][selector]['mse']+1e-10
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert all(digest(Path(p))==h for p,h in provenance.items())
    ares=results['A_FullVal'];bres=results['B_Val1']
    val=lambda name:ares[name]['metrics']['Val']['mse']
    total=val('C0')-val('C3')
    recovery=dict(C2b_fraction=(val('C0')-val('C2b'))/total,
                  C2_to_C2b_fraction=(val('C2')-val('C2b'))/total,
                  C5_fraction=(val('C0')-val('C5'))/total)
    report=dict(protocols=results,decomposition=decomposition,stability=stability,channels=channels,bands=BANDS,
        input_inventory=inventory,source_hashes=provenance,alpha_grid=grid,original_oof_folds=old['folds'],
        regularization=dict(main_eta=0.1,sensitivity_eta=[0.01,1.],definition='lambda_g = eta * mean_c sum(D_c**2) on selector; one common scalar per alpha candidate',
            tuning='eta fixed in advance; shared alpha minimizes selector corrected MSE; no Val2 tuning'),
        recovery=recovery,reproduction_mse_gaps=gaps,
        checks=dict(cpu_float64=True,backbone_unchanged=True,no_test_predictions=True,no_training=True,
           C6_equals_C2b=True,continuous_selector_dominates_binary=True,shapley_decomposition_exact=True,
           C4_reproduced_within_1e_6=gaps['C4']<=1e-6),
        conventions=['For disabled C3/C4 channels, finite alpha is the best finite candidate under that method selector (full Val or old pooled TrainOOF). Original gates and active finite alphas retained for A.',
        'Protocol B reselects C2b/C3/C5-C8 on Val1 only. C4 remains original TrainOOF control; swap uses B C3.',
        'TrainOOF refits B within old rolling folds with each method alpha and gate fixed. It is not nested alpha/gate evaluation. C4 alpha/gate originally selected on those OOF scores.',
        'TrainOOF row B norms refer to full-Train coefficient; correction RMS and gain use fold-refitted B.',
        'C4 with its tiny finite alphas has CPU64 MSE drift recorded separately (allowed up to 1e-5); C0/C2b/C3 must match within 1e-6.',
        'All forward/feature/residual/solver computations CPU float64. Predictions regenerated because old per-window predictions were absent; C0/C2b/C3 must match within 1e-6; C4 drift is explicitly reported.',
        'Historical JSON files contain old Test metrics, but this script never computes/evaluates Test. CSV numeric read capped at 11520 rows; whole file hash is provenance only.',
        'Val1 has 1297 windows, 95-window target purge, Val2 has 1393 windows. Four stability blocks also purge 95 windows between target sets.',
        'Backbone and scaler fitted on full Train; backbone selected using full Val, Val2 previously examined. These are diagnostics, not independent holdout/causal evidence.',
        'Continuous regularization eta is not optimized on Val2; sensitivity runs are descriptive only.'])
    (out/'report.json').write_text(json.dumps(report,indent=2,default=serial)+'\n')
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/'gate_stability.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['protocol','control','channel','status','fixed_gate']+[f'Q{i}_gain' for i in range(1,5)]+[f'Q{i}_local_gate' for i in range(1,5)])
        for s in stability:w.writerow([s['protocol'],s['control'],s['channel'],s['status'],s['fixed_gate']]+s['segment_gain']+s['local_gate'])
    print('RECOVERY',json.dumps(recovery),flush=True)
    print('DECOMPOSITION',json.dumps(decomposition['A_FullVal']['Val'],default=serial),flush=True)
    print('REPORT',out,flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):main()

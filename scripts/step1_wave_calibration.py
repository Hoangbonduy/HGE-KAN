"""Frozen C0: independent wave-position calibration, shared across channels.

DirectML float32 extraction; CPU float64 fitting and metrics. Train objective: SUM(mult**2 * wave_error**2)
+ lambda * SUM((a-1)**2); intercept b is unpenalized. No cross-position mixing.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.MultiScaleSpectralKAEM_MSE_RevIN_nobaseline import Model

GRID = [0., .01, .1, 1., 10., 100., 1000., 10000., 100000.]
BANDS = ['a4_dc', 'a4_shape', 'd4', 'd3', 'd2', 'd1']
DEFAULT = ('checkpoints/long_term_forecast_ETTh2_96_96_twostream_ci_rawbands_'
           'per_channel_residual_ridge_fromscratch_cq0.5_wu3_lr0.001_'
           'MultiScaleSpectralKAEM_MSE_RevIN_nobaseline_ETTh2_ftM_sl96_ll0_pl96_Exp_0/checkpoint.pth')

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def dump(p, obj):
    def cast(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        raise TypeError(type(v))
    p.write_text(json.dumps(obj, indent=2, default=cast), encoding='utf-8')

def table(p, rows):
    with p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def metrics(d, a, b, q):
    residual = (d['u_pred']*a+b-d['u_true'])*d['mult']
    # Reconstruct using actual C0 prediction, so identity is exactly C0.
    err = (d['pred']-d['true'] +
           (((a-1)*d['u_pred']+b) @ q)*d['mult'])
    spectrum = err @ q.T
    a4 = spectrum[..., :6]; dc = a4.mean(-1, keepdims=True)
    energies = [6*np.square(dc).sum(), np.square(a4-dc).sum()]
    energies += [np.square(v).sum() for v in np.split(spectrum[..., 6:], [6,18,42], -1)]
    mse = float(np.square(err).mean()); bands = np.array(energies)/err.size
    gap = max(abs(bands.sum()-mse), abs(np.square(residual).mean()-mse))
    assert gap < 1e-6, ('Parseval mismatch', gap)
    return dict(mse=mse, mae=float(np.abs(err).mean()),
                bands=dict(zip(BANDS, bands)), parseval_gap=gap,
                near_1_48_mse=float(np.square(err[..., :48]).mean()),
                far_49_96_mse=float(np.square(err[..., 48:]).mean()),
                channel_mse=np.square(err).mean((0,2)))

@torch.no_grad()
def extract(ck, out, threads, backend, gpu):
    cfg_path = ck.parent/'config.json'; dataset = ROOT/'dataset/ETTh2.csv'
    provenance = {str(p):sha(p) for p in (ck,cfg_path,dataset)}
    key = hashlib.sha256(json.dumps(dict(provenance=provenance,backend=backend,gpu=gpu), sort_keys=True).encode()).hexdigest()
    cache = out/'cache'; cache.mkdir(exist_ok=True)
    manifest = cache/'manifest.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        assert saved['key'] == key, 'Cache provenance changed: use a new --output'
        assert all(sha(cache/name)==digest for name,digest in saved['files'].items())
        print('Using verified extraction cache', flush=True)
        return {s:dict(np.load(cache/(s+'.npz'))) for s in ('Train','Val','Test')}, np.load(cache/'q.npy'), provenance
    assert not any(cache.iterdir()), 'Incomplete cache: use a fresh --output directory'
    cfg = json.loads(cfg_path.read_text())
    assert cfg['lookback']==cfg['horizon']==96 and len(cfg['channels'])==7
    torch.set_num_threads(threads)
    m = Model(active_bands=len(cfg['active_bands']),basis_type=cfg['basis_type'],
              legendre_degree=cfg['basis_count'],conditioner_type='two_stream',
              hidden=cfg['hidden'],dropout=cfg['dropout'],cmax=cfg['cmax'],
              order=cfg['order'],radius=cfg['radius'],intervals=cfg['intervals'],
              revin_affine=cfg['revin_affine'],**cfg['two_stream_config']).double()
    m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
    m.eval().requires_grad_(False); assert m.residual_ridge is None
    q = m.wavelet.matrix.numpy().copy(); np.save(cache/'q.npy',q)
    if backend == 'directml':
        from utils.directml import acquire_directml_device
        device,adapter = acquire_directml_device(gpu)
        m = m.float().to(device)
        dtype = torch.float32
        print('DIRECTML GPU:',adapter,'forward float32; CPU fit/metrics float64',flush=True)
    else:
        device,adapter,dtype = torch.device('cpu'),'CPU',torch.float64
    before = {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    affine_weight = m.normalization.affine_weight.detach().cpu().double().numpy().reshape(1,-1,1) if m.normalization.affine else 1.
    affine_bias = m.normalization.affine_bias.detach().cpu().double().numpy().reshape(1,-1,1) if m.normalization.affine else 0.
    frame = pd.read_csv(dataset,nrows=14400)
    assert list(frame.columns[1:])==cfg['channels'] and len(frame)==14400
    raw = frame.iloc[:,1:].to_numpy(dtype=np.float64)
    scaler = StandardScaler().fit(raw[:8640])
    dump(cache/'scaler.json', dict(mean=scaler.mean_,scale=scaler.scale_,fit_rows=[0,8640]))
    data = {}
    for split,(start,end) in dict(Train=(0,8640),Val=(8544,11520),Test=(11424,14400)).items():
        values = scaler.transform(raw[start:end])
        windows = np.lib.stride_tricks.sliding_window_view(values,192,axis=0).transpose(0,2,1)
        pieces = {k:[] for k in ('u_pred','u_true','mult','pred','true')}
        for i in range(0,len(windows),64):
            batch = torch.from_numpy(windows[i:i+64].copy()).to(dtype=dtype,device=device)
            x,y = batch[:,:96],batch[:,96:].transpose(1,2)
            f = m.forward_details(x); stats = f['stats']; norm = m.normalization
            mean = stats.mean.cpu().double().numpy()
            scale = stats.scale.cpu().double().numpy()
            mult = scale/(affine_weight+norm.eps**2) if norm.affine else scale
            y64 = y.cpu().double().numpy()
            truth = ((y64-mean)/mult+affine_bias) @ q.T
            vals = dict(u_pred=f['u_pred'].cpu().double().numpy(),u_true=truth,mult=mult,
                        pred=f['prediction'].transpose(1,2).cpu().double().numpy(),true=y64)
            for k,v in vals.items(): pieces[k].append(v)
        data[split] = {k:np.concatenate(v) for k,v in pieces.items()}
        assert all(v.dtype==np.float64 for v in data[split].values())
        np.savez(cache/(split+'.npz'),**data[split])
        print('Extracted',split,len(windows),'windows, backend='+backend,flush=True)
    assert all(torch.equal(v.detach().cpu(),before[k]) for k,v in m.state_dict().items())
    assert all(sha(Path(p))==digest for p,digest in provenance.items())
    files = {p.name:sha(p) for p in cache.iterdir()}
    dump(manifest,dict(key=key,provenance=provenance,files=files,
                       channels=cfg['channels'],stored_dtype='float64',forward_dtype=str(dtype),backend=backend,adapter=adapter,frozen=True))
    return data,q,provenance

def fit(d, lam, intercept):
    x,y,w = d['u_pred'],d['u_true'],np.square(d['mult'])
    sw = w.sum((0,1)); sx = (w*x).sum((0,1)); sy = (w*y).sum((0,1))
    xx = (w*x*x).sum((0,1)); xy = (w*x*y).sum((0,1))
    if intercept:
        xx -= sx*sx/sw; xy -= sx*sy/sw
    denominator = xx+lam
    a = np.divide(xy+lam,denominator,out=np.ones(96),where=denominator>0)
    b = (sy-a*sx)/sw if intercept else np.zeros(96)
    assert a.shape==b.shape==(96,) and np.isfinite(a).all() and np.isfinite(b).all()
    # Verify stationarity of the actual weighted objective.
    r = x*a+b-y
    ga = (w*x*r).sum((0,1))+lam*(a-1)
    assert np.max(np.abs(ga)/(1+np.abs((w*x*y).sum((0,1)))+lam))<1e-9
    if intercept: assert np.max(np.abs((w*r).sum((0,1)))/(1+np.abs(sy)))<1e-9
    return a,b

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variant',choices=['1A','1B','both'],default='both')
    ap.add_argument('--checkpoint',type=Path,default=ROOT/DEFAULT)
    ap.add_argument('--output',type=Path,default=ROOT/'results/step1_wave_position_calibration')
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--device',choices=['cpu','directml'],default='directml')
    ap.add_argument('--gpu',type=int,default=0)
    args=ap.parse_args(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    data,q,provenance=extract(args.checkpoint.resolve(),out,args.threads,args.device,args.gpu)
    baseline={s:metrics(d,np.ones(96),np.zeros(96),q) for s,d in data.items()}
    refs={'Val':('mse',.208249),'Test':('mse',.285378)}
    for s,(k,v) in refs.items(): assert abs(baseline[s][k]-v)<1e-6,(s,baseline[s])
    assert abs(baseline['Test']['mae']-.336950)<1e-6
    dump(out/'C0_identity_audit.json',dict(metrics=baseline,provenance=provenance,passed=True))
    print('C0 identity / Parseval PASS',json.dumps(baseline,default=lambda v:v.tolist()),flush=True)
    variants=['1A','1B'] if args.variant=='both' else [args.variant]
    for name in variants:
        dest=out/name; dest.mkdir(exist_ok=True)
        assert not (dest/'report.json').exists(), 'Already evaluated; use existing report or a new --output'
        candidates=[]; weights=[]
        # Numerical Test evaluation is absent from this selection loop.
        for lam in GRID:
            a,b=fit(data['Train'],lam,name=='1B')
            val=metrics(data['Val'],a,b,q)
            candidates.append(dict(lambda_value=lam,val_mse=val['mse']))
            weights.append((a,b))
        idx=min(range(len(GRID)),key=lambda i:candidates[i]['val_mse'])
        a,b=weights[idx]; lam=GRID[idx]
        dump(dest/'locked_before_test.json',dict(variant=name,lambda_value=lam,a=a,b=b,
             selection='Minimum Full Val MSE; first grid entry breaks ties',
             objective='Train SUM(mult^2*(a*u_pred+b-u_true)^2) + lambda*SUM((a-1)^2)',
             parameters=96 if name=='1A' else 192,provenance=provenance))
        table(dest/'val_grid.csv',candidates)
        np.savez(dest/'weights.npz',a=a,b=b,lambda_value=lam)
        scores={s:metrics(data[s],a,b,q) for s in ('Train','Val','Test')}
        ranges={'a4':(0,6),'d4':(6,12),'d3':(12,24),'d2':(24,48),'d1':(48,96)}
        distributions={band:dict(mean=a[l:r].mean(),min=a[l:r].min(),max=a[l:r].max(),
                                 negative_count=int((a[l:r]<0).sum())) for band,(l,r) in ranges.items()}
        dump(dest/'report.json',dict(variant=name,lambda_value=lam,baseline=baseline,
             metrics=scores,a_distribution=distributions,provenance=provenance,backend=args.device,
             checks=dict(C0_identity=True,Parseval=True,frozen=True,shared_7_channels=True,
                         no_position_mixing=True,train_only_fit=True,val_only_selection=True)))
        table(dest/'coefficients.csv',[dict(position=j+1,band=next(k for k,(l,r) in ranges.items() if l<=j<r),a=a[j],b=b[j]) for j in range(96)])
        rows=[]
        for control,sm in [('C0',baseline),(name,scores)]:
            for split,m in sm.items():
                rows.append(dict(control=control,split=split,mse=m['mse'],mae=m['mae'],
                                 near_1_48_mse=m['near_1_48_mse'],far_49_96_mse=m['far_49_96_mse'],**m['bands']))
        table(dest/'metrics.csv',rows)
        lines=[f'# Nấc {name}: ETTh2 96 → 96', '',f'λ chọn bằng Val: {lam:g}. C0 đóng băng, forward {args.device} float32; fit/metrics CPU float64.',
               'Penalty dùng tổng SSE có trọng số, không chia số mẫu; b không bị phạt.', '',
               '| Nhánh | Val MSE | Test MSE | Test MAE |','|---|---:|---:|---:|']
        for control,sm in [('C0',baseline),(name,scores)]:
            lines.append(f"| {control} | {sm['Val']['mse']:.9f} | {sm['Test']['mse']:.9f} | {sm['Test']['mae']:.9f} |")
        lines += ['', 'Phân rã Parseval và bước gần 1–48 / xa 49–96: metrics.csv.',
                  'Phân bố a theo 5 dải: report.json; từng vị trí: coefficients.csv.',
                  'Hệ số âm đảo hướng; hệ số dương khác 1 chỉ thay độ lớn. Kết quả là chẩn đoán của một checkpoint.']
        (dest/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print(name,'lambda',lam,'Val',scores['Val']['mse'],'Test',scores['Test']['mse'],scores['Test']['mae'],flush=True)
    assert all(sha(Path(p))==digest for p,digest in provenance.items())

if __name__=='__main__': main()

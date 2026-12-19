"""Frozen ETTh2 96->96 block/full calibration from verified Step 1 cache.
W uses output rows and input columns: row-array prediction = u @ W.T + b.
Objective is weighted SUM SSE + lambda ||W-I||_F^2, with unpenalized b.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
GRID=[0.]+[10.**k for k in range(-2,8)]
RANGES={'a4':(0,6),'d4':(6,12),'d3':(12,24),'d2':(24,48),'d1':(48,96)}
BANDS=['a4_dc','a4_shape','d4','d3','d2','d1']

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def dump(p,d):
 p.write_text(json.dumps(d,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item()),encoding='utf-8')

def table(p,rows):
 with p.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def stats(d):
 x=d['u_pred'].reshape(-1,96);r=(d['u_true']-d['u_pred']).reshape(-1,96)
 w=d['mult'].reshape(-1,1)**2
 return dict(g=x.T@(w*x),h=x.T@(w*r),sx=(w*x).sum(0),sr=(w*r).sum(0),sw=w.sum())

def solve(st,lam,bias,block):
 g,h=st['g'].copy(),st['h'].copy()
 if bias:
  g-=np.outer(st['sx'],st['sx'])/st['sw']
  h-=np.outer(st['sx'],st['sr'])/st['sw']
 D=np.zeros_like(g)
 sections=list(RANGES.values()) if block else [(0,len(g))]
 residuals=[]
 for l,r in sections:
  G=g[l:r,l:r];H=h[l:r,l:r]
  eig,V=np.linalg.eigh((G+G.T)/2)
  assert eig.min()>-1e-9*max(1.,eig.max())
  eig=np.maximum(eig,0.)
  tol=np.finfo(float).eps*len(G)*max(1.,eig.max())
  inv=np.divide(1.,eig+lam,out=np.zeros_like(eig),where=(eig+lam>tol) if lam==0 else (eig+lam>0))
  delta=V@(inv[:,None]*(V.T@H));D[l:r,l:r]=delta
  residuals.append(float(np.linalg.norm((G+lam*np.eye(len(G)))@delta-H)/(1+np.linalg.norm(H))))
 assert max(residuals)<1e-8, residuals
 b=(st['sr']-st['sx']@D)/st['sw'] if bias else np.zeros(len(g))
 return (np.eye(len(g))+D).T,b,max(residuals)

def selfcheck():
 rng=np.random.default_rng(731)
 x=rng.normal(size=(37,5));y=rng.normal(size=x.shape);w=rng.uniform(.2,3,size=(37,1));r=y-x
 st=dict(g=x.T@(w*x),h=x.T@(w*r),sx=(w*x).sum(0),sr=(w*r).sum(0),sw=w.sum())
 for bias in (False,True):
  for lam in (0.,.01,10000000.):
   W,b,_=solve(st,lam,bias,False)
   design=np.c_[x,np.ones(len(x))] if bias else x
   penalty=np.zeros((5,design.shape[1]));penalty[:,:5]=np.eye(5)*np.sqrt(lam)
   coef=np.linalg.lstsq(np.r_[np.sqrt(w)*design,penalty],np.r_[np.sqrt(w)*r,np.zeros((5,5))],rcond=None)[0]
   assert np.allclose(W.T-np.eye(5),coef[:5],atol=1e-10)
   if bias:assert np.allclose(b,coef[-1],atol=1e-10)
 print('Weighted solve vs augmented least-squares: PASS',flush=True)

def score(d,W,b,q):
 delta=d['u_pred']@(W-np.eye(96)).T+b
 error=d['pred']-d['true']+(delta@q)*d['mult']
 residual=(d['u_pred']@W.T+b-d['u_true'])*d['mult']
 spectrum=error@q.T;a=spectrum[...,:6];dc=a.mean(-1,keepdims=True)
 energy=[6*np.square(dc).sum(),np.square(a-dc).sum()]
 energy += [np.square(v).sum() for v in np.split(spectrum[...,6:],[6,18,42],-1)]
 mse=float(np.square(error).mean());bands=np.array(energy)/error.size
 gap=max(abs(bands.sum()-mse),abs(np.square(residual).mean()-mse))
 assert gap<1e-6, gap
 return dict(mse=mse,mae=float(np.abs(error).mean()),bands=dict(zip(BANDS,bands)),parseval_gap=gap,
  near_1_48_mse=float(np.square(error[...,:48]).mean()),far_49_96_mse=float(np.square(error[...,48:]).mean()),
  channel_mse=np.square(error).mean((0,2)))

def structure(W,b,block):
 records=[]
 sections=RANGES if block else {'slow_to_slow':(slice(0,6),slice(0,6)),
  'fast_to_slow':(slice(0,6),slice(6,96)),'slow_to_fast':(slice(6,96),slice(0,6)),
  'fast_to_fast':(slice(6,96),slice(6,96))}
 for name,section in sections.items():
  if block:l,r=section;M=W[l:r,l:r]
  else:M=W[section]
  norm=float(np.linalg.norm(M)); diag=np.zeros_like(M)
  square=(M.shape[0]==M.shape[1]); info=dict(block=name,rows=M.shape[0],columns=M.shape[1],frobenius=norm,
    frobenius_squared=norm**2,share_total_W_energy=norm**2/np.square(W).sum())
  if square:
   diag=np.diag(np.diag(M));off=M-diag
   info.update(identity_distance_relative=float(np.linalg.norm(M-np.eye(len(M)))/np.sqrt(len(M))),
    off_diagonal_over_diagonal=float(np.linalg.norm(off)/max(np.linalg.norm(diag),1e-300)))
  records.append(info)
 return dict(blocks=records,W_identity_distance_relative=float(np.linalg.norm(W-np.eye(96))/np.sqrt(96)),
  bias_l2=float(np.linalg.norm(b)),bias_max_abs=float(np.max(abs(b))))

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--output',type=Path,default=ROOT/'results/step23_wave_matrix_calibration')
 args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
 assert not (out/'locked_before_test.json').exists(),'Already locked: refusing repeat Test evaluation'
 selfcheck()
 previous=ROOT/'results/step1_wave_position_calibration';cache=previous/'cache'
 manifest=json.loads((cache/'manifest.json').read_text())
 for name,digest in manifest['files'].items():assert sha(cache/name)==digest,name
 # Map historical Windows UNC provenance to this repository on either OS.
 inputs={}
 for old,digest in manifest['provenance'].items():
  suffix=old.replace('\\','/').split('/HGE-KAN/',1)[1];p=ROOT/suffix
  assert sha(p)==digest, str(p)
  inputs[suffix]=digest
 q=np.load(cache/'q.npy');data={}
 for split in ('Train','Val','Test'):
  with np.load(cache/(split+'.npz'),allow_pickle=False) as f:data[split]={k:f[k] for k in f.files}
  assert all(v.dtype==np.float64 for v in data[split].values())
  assert data[split]['u_pred'].shape[1:]==(7,96)
 baseline={s:score(d,np.eye(96),np.zeros(96),q) for s,d in data.items()}
 assert abs(baseline['Val']['mse']-.208249)<1e-6
 assert abs(baseline['Test']['mse']-.285378)<1e-6
 assert abs(baseline['Test']['mae']-.336950)<1e-6
 for split,m in baseline.items():
  ref=json.loads((previous/'C0_identity_audit.json').read_text())['metrics'][split]
  assert abs(m['mse']-ref['mse'])<1e-12
 dump(out/'C0_identity_audit.json',dict(passed=True,baseline=baseline,cache_manifest_sha256=sha(cache/'manifest.json'),inputs=inputs,
  offset='Derived exactly as pred - (u_pred @ q) * mult; identity reconstruction equals cached C0',gpu_forward_repeated=False))
 print('C0 identity + Parseval + cache/source hashes: PASS',flush=True)
 st=stats(data['Train']);selected={};selection_rows=[]
 variants={'2A':(False,True,3096),'2B':(True,True,3192),'3A':(False,False,9216),'3B':(True,False,9312)}
 for name,(bias,block,nparams) in variants.items():
  candidates=[]
  for lam in GRID:
   W,b,stationarity=solve(st,lam,bias,block)
   if block:
    mask=np.zeros((96,96),dtype=bool)
    for l,r in RANGES.values():mask[l:r,l:r]=True
    assert not np.any(W[~mask])
   val=score(data['Val'],W,b,q)
   candidates.append((val['mse'],lam,W,b,stationarity))
   selection_rows.append(dict(variant=name,lambda_value=lam,val_mse=val['mse'],stationarity_relative=stationarity))
   print(name,'lambda',lam,'Val MSE',val['mse'],flush=True)
  best=min(candidates,key=lambda v:v[0]);val,lam,W,b,stationarity=best
  dest=out/name;dest.mkdir(exist_ok=True)
  np.savez(dest/'weights.npz',W=W,b=b,lambda_value=lam)
  selected[name]=dict(lambda_value=lam,val_mse=val,parameters=nparams,W=W,b=b,
   stationarity_relative=stationarity,structure=structure(W,b,block),weights_sha256=sha(dest/'weights.npz'))
  print('LOCK CANDIDATE',name,'lambda',lam,'Val',val,flush=True)
 # All four choices are written and locked before any selected transform sees Test.
 table(out/'val_grid.csv',selection_rows)
 dump(out/'locked_before_test.json',dict(variants=selected,grid=GRID,inputs=inputs,
  selection='One lambda per variant by minimum Full Val MSE; first grid entry breaks ties',
  penalty='lambda*SUM((W-I)^2); b unpenalized',orientation='u_out = u_pred @ W.T + b',
  dtype='CPU float64; existing C0 DirectML float32 cache; no GPU forward'))
 lock_hash=sha(out/'locked_before_test.json');print('ALL FOUR LOCKED BEFORE TEST',lock_hash,flush=True)
 runs={};table_rows=[];structure_rows=[]
 for name,d in selected.items():
  scores={s:score(data[s],d['W'],d['b'],q) for s in ('Train','Val','Test')}
  assert abs(scores['Val']['mse']-d['val_mse'])<1e-12
  runs[name]={k:v for k,v in d.items() if k not in ('W','b')};runs[name]['metrics']=scores
  dump(out/name/'report.json',runs[name])
  for info in d['structure']['blocks']:structure_rows.append(dict(variant=name,**info))
  print('RESULT',name,'lambda',d['lambda_value'],'Val',scores['Val']['mse'],'Test',scores['Test']['mse'],scores['Test']['mae'],flush=True)
 assert sha(out/'locked_before_test.json')==lock_hash
 for suffix,digest in inputs.items():assert sha(ROOT/suffix)==digest
 # Include the previously completed diagonal controls without re-evaluating them.
 controls={'C0':dict(parameters=0,lambda_value=None,metrics=baseline)}
 for name,n in [('1A',96),('1B',192)]:
  d=json.loads((previous/name/'report.json').read_text());controls[name]=dict(parameters=n,lambda_value=d['lambda_value'],metrics=d['metrics'])
 controls.update(runs)
 for name,d in controls.items():
  for split,m in d['metrics'].items():table_rows.append(dict(variant=name,split=split,parameters=d['parameters'],lambda_value=d['lambda_value'],
   mse=m['mse'],mae=m['mae'],near_1_48_mse=m['near_1_48_mse'],far_49_96_mse=m['far_49_96_mse'],parseval_gap=m['parseval_gap'],**m['bands']))
 table(out/'metrics.csv',table_rows)
 # Union of fields: rectangular cross blocks have no identity or diagonal diagnostic.
 keys=list(dict.fromkeys(k for row in structure_rows for k in row))
 table(out/'matrix_structure.csv',[{k:row.get(k,None) for k in keys} for row in structure_rows])
 report=dict(controls=controls,inputs=inputs,lock_sha256=lock_hash,checks=dict(cache_verified=True,C0_identity=True,
  Parseval=True,train_only_fit=True,val_only_selection=True,all_locked_before_test=True,no_GPU_forward=True,
  one_shared_transform_for_7_channels=True,all_numerical_solve_checks=True))
 dump(out/'report.json',report)
 lines=['# ETTh2 96 -> 96: Step 2 and Step 3 matrix calibration','',
 'Frozen C0. Reused verified Step 1 cache; no GPU forward. CPU float64 fitting and metrics.',
 'Objective: weighted SUM SSE + lambda ||W-I||_F^2; b unpenalized. One Full-Val-selected lambda per variant.',
 'W has output rows and input columns: u_out = u_pred @ W.T + b. Offset is recovered from cached C0 prediction.',
 'All four transforms were locked together before their single selected Test evaluation. C0 Test is read only for the required identity audit.',
 'Grid: '+str(GRID),'',
 '## Table 1: overall metrics','',
 '| Variant | Parameters | Lambda | Val MSE | Test MSE | Test MAE | Steps 1-48 MSE | Steps 49-96 MSE |',
 '|---|---:|---:|---:|---:|---:|---:|---:|']
 for name,d in controls.items():
  v,t=d['metrics']['Val'],d['metrics']['Test']
  lines.append(f"| {name} | {d['parameters']} | {d['lambda_value']} | {v['mse']:.9f} | {t['mse']:.9f} | {t['mae']:.9f} | {t['near_1_48_mse']:.9f} | {t['far_49_96_mse']:.9f} |")
 lines+=['','## Table 2: Test Parseval decomposition','',
 '| Variant | a4_dc | a4_shape | d4 | d3 | d2 | d1 | Parseval gap |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for name,d in controls.items():
  m=d['metrics']['Test'];lines.append('| '+name+' | '+' | '.join(f'{m["bands"][k]:.9f}' for k in BANDS)+f" | {m['parseval_gap']:.3e} |")
 lines+=['','## Table 3a: within-band structure (Step 2)','',
 '| Variant | Band | Relative distance from I | Off-diagonal / diagonal norm |','|---|---|---:|---:|']
 for name in ('2A','2B'):
  for info in runs[name]['structure']['blocks']:
   lines.append(f"| {name} | {info['block']} | {info['identity_distance_relative']:.6f} | {info['off_diagonal_over_diagonal']:.6f} |")
 lines+=['','## Table 3b: four matrix quadrants (Step 3)','',
 '| Variant | Source -> target | Frobenius norm | Squared Frobenius energy | Share of W energy |','|---|---|---:|---:|---:|']
 for name in ('3A','3B'):
  for info in runs[name]['structure']['blocks']:
   lines.append(f"| {name} | {info['block']} | {info['frobenius']:.6f} | {info['frobenius_squared']:.6f} | {info['share_total_W_energy']:.6%} |")
 lines+=['','slow = a4 (6 coordinates); fast = d4..d1 (90 coordinates). Cross-block norms measure mixing strength, not whether that mixing improves error.',
 'Detailed Train/Val/Test metrics: metrics.csv. Matrix diagnostics: matrix_structure.csv. Weights: each variant/weights.npz.',
 'Cache arrays are float64 storage of the earlier DirectML float32 forward, as in Step 1. Identity is evaluated against the actual cached prediction.']
 (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('REPORT',out,flush=True)

if __name__=='__main__':
 with threadpool_limits(limits=4):main()

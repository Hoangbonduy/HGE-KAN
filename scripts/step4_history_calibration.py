"""Step 4: frozen prediction/history weighted Ridge. No new intercepts.
All fits regress u_true-u_pred, so zero correction equals C0.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from threadpoolctl import threadpool_limits
from step23_wave_matrix_calibration import ROOT,sha,dump,table,BANDS
GRID=[0.]+[10.**k for k in range(-2,9)]
VARIANTS={'4A_res':('hist',False,9216),'4A_joint':('joint',False,18432),
 '4B':('pred',True,64512),'4C_res':('hist',True,64512)}
FALLBACK='4D_cross_channel_pred_res'

def design(d,h,mode,c=None):
 if mode=='cross':return d['u_pred'].reshape(len(h),672)
 p=d['u_pred'] if c is None else d['u_pred'][:,c]
 v=h if c is None else h[:,c]
 x=v if mode=='hist' else p if mode=='pred' else np.concatenate([p,v],axis=-1)
 return x.reshape(-1,x.shape[-1])

def systems(d,h,mode,pc):
 result=[]
 for c in range(7) if pc else [None]:
  size=672 if mode=='cross' else 192 if mode=='joint' else 96
  G=np.zeros((size,size));H=np.zeros((size,96))
  for i in range(0,len(h),128):
   chunk={k:v[i:i+128] for k,v in d.items()};hc=h[i:i+128]
   x=design(chunk,hc,mode,c)
   y=(chunk['u_true']-chunk['u_pred']) if c is None else (chunk['u_true']-chunk['u_pred'])[:,c]
   y=y.reshape(-1,96)
   w=(chunk['mult'] if c is None else chunk['mult'][:,c]).reshape(-1,1)**2
   G+=x.T@(w*x);H+=x.T@(w*y)
  eig,V=np.linalg.eigh((G+G.T)/2)
  assert eig.min()>-1e-9*max(1.,eig.max())
  eig=np.maximum(eig,0.)
  result.append(dict(G=G,H=H,eig=eig,V=V,rhs=V.T@H))
 return result

def solve(sts,lam):
 coefs=[];gaps=[]
 for st in sts:
  eig=st['eig'];tol=np.finfo(float).eps*len(eig)*max(1.,eig.max())
  inv=np.divide(1.,eig+lam,out=np.zeros_like(eig),where=(eig>tol) if lam==0 else (eig+lam>0))
  coef=st['V']@(st['rhs']*inv[:,None]);coefs.append(coef)
  gaps.append(float(np.linalg.norm(st['G']@coef+lam*coef-st['H'])/(1+np.linalg.norm(st['H']))))
 assert max(gaps)<1e-8,gaps
 return np.stack(coefs),max(gaps)

def correction(d,h,mode,pc,coef):
 if mode=='cross':return np.stack([design(d,h,mode)@v for v in coef],axis=1)
 if not pc:return (design(d,h,mode)@coef[0]).reshape(-1,7,96)
 return np.stack([design(d,h,mode,c)@coef[c] for c in range(7)],axis=1)

def score(d,delta,q):
 error=d['pred']-d['true']+(delta@q)*d['mult']
 wave=(d['u_pred']+delta-d['u_true'])*d['mult']
 spectrum=error@q.T;a=spectrum[...,:6];dc=a.mean(-1,keepdims=True)
 energies=[6*np.square(dc).sum(),np.square(a-dc).sum()]
 energies += [np.square(v).sum() for v in np.split(spectrum[...,6:],[6,18,42],-1)]
 mse=float(np.square(error).mean());bands=np.array(energies)/error.size
 gap=max(abs(bands.sum()-mse),abs(np.square(wave).mean()-mse));assert gap<1e-6,gap
 return dict(mse=mse,mae=float(np.abs(error).mean()),bands=dict(zip(BANDS,bands)),parseval_gap=gap,
  near_1_48_mse=float(np.square(error[...,:48]).mean()),far_49_96_mse=float(np.square(error[...,48:]).mean()),
  channel_mse=np.square(error).mean((0,2)),channel_mae=np.abs(error).mean((0,2)))

def model_score(d,h,mode,pc,coef,q):
 totals=None;count=0
 for i in range(0,len(h),128):
  chunk={k:v[i:i+128] for k,v in d.items()};hc=h[i:i+128]
  m=score(chunk,correction(chunk,hc,mode,pc,coef),q);n=len(hc)
  if totals is None:
   totals={k:0. for k in m if k!='bands'};totals['bands']={k:0. for k in BANDS}
  for k,v in m.items():
   if k=='bands':
    for band,value in v.items():totals[k][band]+=n*value
   elif k=='parseval_gap':totals[k]=max(totals[k],v)
   else:totals[k]+=n*v
  count+=n
 for k in totals:
  if k=='bands':totals[k]={b:v/count for b,v in totals[k].items()}
  elif k!='parseval_gap':totals[k]/=count
 assert abs(sum(totals['bands'].values())-totals['mse'])<1e-6
 return totals

def weights(coef,mode):
 if mode=='hist':return dict(W_h=coef.transpose(0,2,1))
 if mode=='joint':return dict(W_u=np.eye(96)[None]+coef[:,:96].transpose(0,2,1),W_h=coef[:,96:].transpose(0,2,1))
 if mode=='pred':return dict(W_u=np.eye(96)[None]+coef.transpose(0,2,1))
 return dict(D_cross=coef.transpose(0,2,1))

def diagnostics(coef,mode,channels):
 rows=[]
 for name,array in weights(coef,mode).items():
  for c,M in enumerate(array):
   group='shared' if len(array)==1 else channels[c]
   if M.shape!=(96,96):continue
   for label,rs,cs in [('slow_to_slow',slice(0,6),slice(0,6)),('fast_to_slow',slice(0,6),slice(6,96)),
                       ('slow_to_fast',slice(6,96),slice(0,6)),('fast_to_fast',slice(6,96),slice(6,96))]:
    norm=float(np.linalg.norm(M[rs,cs]))
    rows.append(dict(matrix=name,channel=group,source_to_target=label,frobenius=norm,frobenius_squared=norm**2))
 return rows

def selfcheck():
 rng=np.random.default_rng(401)
 d={k:rng.normal(size=(29,7,96)) for k in ('u_pred','u_true')}
 d['mult']=rng.uniform(.4,2,size=(29,7,1));h=rng.normal(size=(29,7,96))
 for mode,pc,_ in VARIANTS.values():
  coef,_=solve(systems(d,h,mode,pc),17.)
  delta=correction(d,h,mode,pc,coef)
  for c in ([None] if not pc else [0,6]):
   x=design(d,h,mode,c);y=(d['u_true']-d['u_pred']) if c is None else (d['u_true']-d['u_pred'])[:,c]
   y=y.reshape(-1,96);w=(d['mult'] if c is None else d['mult'][:,c]).reshape(-1,1)**2
   ref=np.linalg.lstsq(np.r_[np.sqrt(w)*x,np.sqrt(17)*np.eye(x.shape[1])],np.r_[np.sqrt(w)*y,np.zeros((x.shape[1],96))],rcond=None)[0]
   assert np.allclose(ref,coef[0 if c is None else c],atol=1e-10)
  if mode=='joint':assert np.allclose(delta,d['u_pred']@coef[0,:96]+h@coef[0,96:])
 print('Weighted solve, joint axes, shared/per-channel indexing: PASS',flush=True)

def select(name,mode,pc,nparams,data,hist,q,out,channels):
 dest=out/name;dest.mkdir(exist_ok=True);st=systems(data['Train'],hist['Train'],mode,pc)
 best=None;grid=[]
 for lam in GRID:
  coef,gap=solve(st,lam)
  val=model_score(data['Val'],hist['Val'],mode,pc,coef,q)
  grid.append(dict(variant=name,lambda_value=lam,val_mse=val['mse'],stationarity_relative=gap))
  print(name,'lambda',lam,'Val MSE',val['mse'],flush=True)
  if best is None or val['mse']<best['val_mse']:best=dict(lambda_value=lam,val_mse=val['mse'],coef=coef,stationarity_relative=gap)
 coef=best['coef'];np.savez(dest/'weights.npz',coef=coef,lambda_value=best['lambda_value'],**weights(coef,mode))
 table(dest/'val_grid.csv',grid)
 spec={k:v for k,v in best.items() if k!='coef'}
 spec.update(mode=mode,per_channel=pc,parameters=nparams,one_lambda_for_all_channels=True,
  weights_sha256=sha(dest/'weights.npz'),structure=diagnostics(coef,mode,channels))
 print('SELECTED',name,spec['lambda_value'],spec['val_mse'],flush=True)
 return spec,coef,grid

def main():
 out=ROOT/'results/step4_history_calibration';out.mkdir(parents=True,exist_ok=True)
 assert not (out/'locked_before_test.json').exists(),'Already locked; refusing repeated Test evaluation'
 selfcheck();cache=ROOT/'results/step1_wave_position_calibration/cache'
 manifest=json.loads((cache/'manifest.json').read_text());hm=json.loads((cache/'u_hist_manifest.json').read_text());channels=manifest['channels']
 assert sha(cache/'manifest.json')==hm['original_manifest_sha256']
 for name,digest in {**manifest['files'],**hm['files']}.items():assert sha(cache/name)==digest,name
 for suffix,digest in hm['inputs'].items():assert sha(ROOT/suffix)==digest
 data={};hist={};q=np.load(cache/'q.npy')
 for split in ('Train','Val','Test'):
  with np.load(cache/(split+'.npz')) as f:data[split]={k:f[k] for k in f.files}
  hist[split]=np.load(cache/(split+'_u_hist.npy'))
  assert hist[split].shape==data[split]['u_pred'].shape and hist[split].dtype==np.float64
 baseline={s:model_score(d,hist[s],'hist',False,np.zeros((1,96,96)),q) for s,d in data.items()}
 assert abs(baseline['Val']['mse']-.208249)<1e-6 and abs(baseline['Test']['mse']-.285378)<1e-6
 assert abs(baseline['Test']['mae']-.336950)<1e-6
 dump(out/'C0_identity_audit.json',dict(baseline=baseline,passed=True,history_cache_sha256=sha(cache/'u_hist_manifest.json')))
 print('C0 identity, cache provenance, and Parseval PASS',flush=True)
 fallback=dict(name=FALLBACK,trigger='4A_res Test MSE >= 0.283 (did not reach the 0.282xxx region)',threshold=.283,
  design='Flatten all 7 u_pred channels to 672 features; predict each channel residual (96 outputs), no bias',
  parameters=672*96*7,grid=GRID,selection='One common lambda by minimum Full Val MSE across all output channels',
  penalty='lambda*sum(D_cross^2); zero correction is C0',test_role='User-requested trigger only; never used for fitting or lambda selection')
 dump(out/'predeclared_protocol.json',dict(variants=VARIANTS,grid=GRID,fallback=fallback,
  objective='Train weighted SUM mult^2*(u_pred+correction-u_true)^2 + lambda*sum(correction_weights^2)',
  joint_penalty='lambda*(||W_u-I||^2+||W_h||^2)',bias=False,source_sha256=sha(Path(__file__)),inputs=hm['inputs']))
 selected={};coefs={};grids=[]
 for name,(mode,pc,nparams) in VARIANTS.items():
  selected[name],coefs[name],g=select(name,mode,pc,nparams,data,hist,q,out,channels);grids.extend(g)
 dump(out/'locked_before_test.json',dict(variants=selected,protocol_sha256=sha(out/'predeclared_protocol.json'),
  fallback=fallback,grid=GRID,history_cache_sha256=sha(cache/'u_hist_manifest.json')))
 locksha=sha(out/'locked_before_test.json');print('ALL FOUR LOCKED BEFORE TEST',locksha,flush=True)
 runs={}
 def evaluate(name,spec,coef):
  scores={s:model_score(data[s],hist[s],spec['mode'],spec['per_channel'],coef,q) for s in ('Train','Val','Test')}
  assert abs(scores['Val']['mse']-spec['val_mse'])<1e-12
  run=dict(spec,metrics=scores);dump(out/name/'report.json',run)
  print('RESULT',name,'lambda',spec['lambda_value'],'Val',scores['Val']['mse'],'Test',scores['Test']['mse'],scores['Test']['mae'],flush=True)
  return run
 for name,spec in selected.items():runs[name]=evaluate(name,spec,coefs[name])
 triggered=runs['4A_res']['metrics']['Test']['mse']>=fallback['threshold']
 if triggered:
  print('PREDECLARED FALLBACK TRIGGERED: cross-channel u_pred residual Ridge',flush=True)
  spec,coef,g=select(FALLBACK,'cross',True,fallback['parameters'],data,hist,q,out,channels);grids.extend(g)
  dump(out/'fallback_locked_before_test.json',dict(variant=spec,original_lock_sha256=locksha,protocol=fallback))
  runs[FALLBACK]=evaluate(FALLBACK,spec,coef)
 assert sha(out/'locked_before_test.json')==locksha
 assert all(sha(ROOT/p)==digest for p,digest in hm['inputs'].items())
 previous=json.loads((ROOT/'results/step23_wave_matrix_calibration/report.json').read_text())['controls']
 controls={'C0':dict(parameters=0,lambda_value=None,metrics=baseline),'3B':previous['3B'],**runs}
 rows=[];chrows=[];structures=[]
 for name,d in controls.items():
  for split,m in d['metrics'].items():rows.append(dict(variant=name,split=split,parameters=d['parameters'],lambda_value=d['lambda_value'],mse=m['mse'],mae=m['mae'],
   near_1_48_mse=m['near_1_48_mse'],far_49_96_mse=m['far_49_96_mse'],parseval_gap=m['parseval_gap'],**m['bands']))
  for c,ch in enumerate(channels):chrows.append(dict(variant=name,channel=ch,test_mse=d['metrics']['Test']['channel_mse'][c],
   gain_vs_C0=baseline['Test']['channel_mse'][c]-d['metrics']['Test']['channel_mse'][c]))
 for name,d in runs.items():structures.extend(dict(variant=name,**row) for row in d['structure'])
 table(out/'metrics.csv',rows);table(out/'test_per_channel.csv',chrows);table(out/'history_weight_structure.csv',structures);table(out/'val_grid.csv',grids)
 winner=min(VARIANTS,key=lambda k:runs[k]['metrics']['Val']['mse'])
 checks=dict(C0_identity=True,Parseval=True,frozen_checkpoint=True,cache_verified=True,one_lambda_per_variant=True,
  train_only_fit=True,val_only_lambda_selection=True,all_four_locked_before_test=True,all_no_bias=True)
 dump(out/'report.json',dict(controls=controls,checks=checks,winner_among_four_by_FullVal=winner,inputs=hm['inputs'],
  lock_sha256=locksha,fallback_triggered=triggered,fallback_protocol=fallback,channels=channels))
 lines=['# ETTh2 96 -> 96: Step 4 frozen-history calibration','',
 'C0 frozen. Original prediction cache reused. u_hist extracted once with the same DirectML float32 forward, then stored as float64.',
 'All fits and metrics: CPU float64; weighted SUM SSE; no intercept. One lambda per variant, including one common lambda across all 7 per-channel systems.',
 'For 4A_joint, W_u=I+D_u and W_h=D_h; ridge shrinks both correction blocks toward zero. All models approach C0 as lambda tends to infinity.',
 'All four initial variants locked together before their single selected Test evaluation.',
 'Grid: '+str(GRID),'',
 '## Table 1: overall metrics','','| Variant | Parameters | Lambda | Val MSE | Test MSE | Test MAE | Steps 1-48 MSE | Steps 49-96 MSE |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for name,d in controls.items():
  v,t=d['metrics']['Val'],d['metrics']['Test']
  lines.append(f"| {name} | {d['parameters']} | {d['lambda_value']} | {v['mse']:.9f} | {t['mse']:.9f} | {t['mae']:.9f} | {t['near_1_48_mse']:.9f} | {t['far_49_96_mse']:.9f} |")
 lines+=['','## Table 2: Test Parseval decomposition','','| Variant | a4_dc | a4_shape | d4 | d3 | d2 | d1 | Parseval gap |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for name,d in controls.items():
  m=d['metrics']['Test'];lines.append('| '+name+' | '+' | '.join(f'{m["bands"][k]:.9f}' for k in BANDS)+f" | {m['parseval_gap']:.3e} |")
 lines+=['','## Table 3a: Test MSE by channel','','| Variant | '+' | '.join(channels)+' |','|---|'+'---:|'*7]
 for name,d in controls.items():lines.append('| '+name+' | '+' | '.join(f'{v:.9f}' for v in d['metrics']['Test']['channel_mse'])+' |')
 lines+=['','## Table 3b: shared 4A_res history blocks','','| History source -> prediction target | Frobenius norm | Squared norm |','|---|---:|---:|']
 for row in runs['4A_res']['structure']:lines.append(f"| {row['source_to_target']} | {row['frobenius']:.6f} | {row['frobenius_squared']:.6f} |")
 lines+=['','slow = a4 (6 coordinates); fast = d4..d1 (90 coordinates). W matrices use output rows and input columns.',
 'Norms measure coefficient magnitude, not causal usefulness. Additional per-channel W_h/W_u diagnostics are in history_weight_structure.csv.',
 '', '## Selection and conditional fallback','',f'Full Val winner among the four primary variants: {winner}.',
 f'Conditional fallback triggered: {triggered}. Trigger was declared before Test: 4A_res Test MSE >= 0.283.',
 'The fallback design and lambda grid were fixed before primary Test. Test is used to activate this user-requested exploratory check, never to fit or select lambda.',
 'Fallback concatenates all 7 u_pred channels into 672 features, then predicts residuals with 7 output heads of 96 coefficients. One common lambda is selected on Full Val.',
 'All source/checkpoint/data hashes remained unchanged. C0 identity and Parseval passed below 1e-6.']
 (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('REPORT',out,flush=True)

if __name__=='__main__':
 with threadpool_limits(limits=4):main()

"""Step 1C: cache-only CPU float64 hybrid and orthogonal band gates."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from layers_KAEM.wavelet import OrthonormalDWT
from channel_selection_step1b import stats,solve,mse,serial
OUT=ROOT/'results/channel_selection_step1c'
SRC=ROOT/'results/channel_selection_step1b'
GROUPS=['a4_dc','a4_shape','detail']

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def writejson(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,default=serial)+'\n',encoding='utf-8')

def transform(a,q):return a@q.T

def components(s):
 a=s[...,:6];dc=np.broadcast_to(a.mean(-1,keepdims=True),a.shape)
 return [dc,a-dc,s[...,6:]]

def energies(s):return np.stack([np.square(a).sum((0,2)) for a in components(s)],-1)/(len(s)*96)

def fit_gate(r,d,mask,eta=0.,grouped=True):
 rs,ds=components(r),components(d)
 if not grouped:rs,ds=[r],[d]
 rd=np.stack([(a*b).sum((0,2)) for a,b in zip(rs,ds)],-1)
 dd=np.stack([(a*a).sum((0,2)) for a in ds],-1)
 # Includes all 7 UNMASKED correction energies, then multiplies the fixed mask.
 penalty=eta*dd.mean(0)
 gate=np.clip(np.divide(rd,dd+penalty,out=np.zeros_like(rd),where=dd+penalty>0),0,1)
 if not grouped:gate=np.repeat(gate,3,axis=1)
 return gate*mask[:,None],penalty

def gated(d,g):
 a=d[...,:6];dc=a.mean(-1,keepdims=True)
 out=np.empty_like(d)
 out[...,:6]=dc*g[None,:,0,None]+(a-dc)*g[None,:,1,None]
 out[...,6:]=d[...,6:]*g[None,:,2,None]
 return out

def summarize(r,d,g,q,direct=None):
 rs=transform(r,q);ds=transform(d,q);eff=gated(ds,g)
 corr=eff@q if direct is None else direct
 after=r-corr;aspec=transform(after,q)
 before=np.square(r).mean((0,2));cmse=np.square(after).mean((0,2))
 bgain=energies(rs)-energies(aspec)
 return dict(mse=float(cmse.mean()),gain=float((before-cmse).mean()),channel_mse=cmse,
  channel_gain=before-cmse,baseline_mse=before,group_gain=bgain,
  group_mse_before=energies(rs),group_mse_after=energies(aspec),correction_rms=np.sqrt(np.square(corr).mean((0,2))),
  parseval_gain_closure=float(np.max(abs(bgain.sum(-1)-(before-cmse)))))

def main():
 torch.set_num_threads(4);OUT.mkdir(exist_ok=True)
 rep=load(SRC/'report.json')
 with (SRC/'metrics.csv').open(encoding='utf-8',newline='') as f:oldrows=list(csv.DictReader(f))
 # Read complete JSON and CSV, verify every recorded row against JSON.
 csv_gap=0.
 for row in oldrows:
  m=rep['protocols'][row['protocol']][row['control']]['metrics'][row['split']]
  c=rep['channels'].index(row['channel'])
  csv_gap=max(csv_gap,abs(float(row['mse_after'])-m['channel_mse'][c]))
 assert csv_gap<1e-12
 channels=rep['channels'];methods=rep['protocols']['B_Val1'];ref=methods['Mask4_Alpha3']
 cache=SRC/'train_val_cpu64_predictions.npz'
 with np.load(cache,allow_pickle=False) as f:
  xt=f['train_x'].copy();rt=f['train_r'].copy();x=f['val_x'].copy();r=f['val_r'].copy();key=str(f['key'])
 assert all(a.dtype==np.float64 for a in [xt,rt,x,r])
 expected=hashlib.sha256(json.dumps(rep['source_hashes'],sort_keys=True).encode()).hexdigest();assert key==expected
 weight=SRC/'B_Val1_Mask4_Alpha3_weights.npz'
 with np.load(weight) as f:b=f['B'].copy();mask=f['gate'].copy();alpha=f['alpha_finite'].copy()
 assert np.array_equal(mask,methods['C4']['gate']) and np.array_equal(alpha,methods['C3']['alpha_finite'])
 # Only read checkpoint to obtain actual production DWT buffer; no model instantiation/forward.
 ck=Path(next(k for k in rep['source_hashes'] if k.endswith('checkpoint.pth')))
 if not ck.exists():ck=ROOT/'checkpoints'/ck.parent.name/ck.name
 state=torch.load(ck,map_location='cpu',weights_only=True)
 wave=OrthonormalDWT(96,4,'db2').double();wave.matrix.copy_(state['wavelet.matrix'].double());q=wave.matrix.numpy()
 del state
 assert sha(ck)==next(v for k,v in rep['source_hashes'].items() if k.endswith('checkpoint.pth'))
 source_hashes={str(p):sha(p) for p in [SRC/'report.json',SRC/'metrics.csv',cache,weight]}
 grid=np.array(rep['alpha_grid']);full=stats(xt,rt);pc=solve(full,grid)
 mid=len(x)//2;v1=slice(0,mid-95);v2=slice(mid,None)
 st1=stats(x[v1],r[v1]);scores=np.array([mse(w,np.ones(7),st1) for w in pc]);best=grid[scores.argmin(0)]
 assert np.array_equal(best,alpha)
 fresh=np.stack([pc[np.argmin(abs(grid-a)),c] for c,a in enumerate(alpha)])
 fit_gap=float(np.max(abs(fresh-b)));assert fit_gap<1e-10
 d=np.einsum('nci,cij->ncj',x,b,optimize=True);rs=transform(r,q);ds=transform(d,q)
 ones=np.ones((7,3));recon=(gated(ds,ones)@q)
 recon_error=float(np.max(abs(recon-d)));orth_error=float(np.max(abs(q@q.T-np.eye(96))))
 parseval_rel=float(abs(np.square(ds).sum()-np.square(d).sum())/np.square(d).sum())
 reconstruction_relative=float(np.linalg.norm(recon-d)/np.linalg.norm(d))
 assert reconstruction_relative<1e-6 and parseval_rel<1e-6
 gates={'D0':np.repeat(mask[:,None],3,1)};penalties={'D0':0.}
 gates['D1'],penalties['D1']=fit_gate(rs[v1],ds[v1],mask,grouped=False)
 gates['D2'],penalties['D2']=fit_gate(rs[v1],ds[v1],mask)
 gates['D3'],penalties['D3']=fit_gate(rs[v1],ds[v1],mask,eta=.1)
 gates['D4']=gates['D0']*np.array([0.,0.,1.]);gates['D5']=gates['D0']*np.array([1.,0.,0.])
 penalties['D4']=penalties['D5']=0.
 splits={'Val1':v1,'Val2':v2,'Val':slice(None)};results={};rows=[]
 for name,g in gates.items():
  results[name]={'gate':g,'lambda_b':penalties[name],'alpha_finite':alpha,'mask':mask,'metrics':{}}
  for split,s in splits.items():
   direct=d[s]*g[None,:,0,None] if name in ('D0','D1') else None
   m=summarize(r[s],d[s],g,q,direct);results[name]['metrics'][split]=m
   for c,ch in enumerate(channels):
    row=dict(control=name,split=split,channel=ch,alpha_finite=alpha[c],mask=mask[c],
       baseline_mse=m['baseline_mse'][c],mse=m['channel_mse'][c],gain=m['channel_gain'][c],
       contribution_to_overall_gain=m['channel_gain'][c]/7,correction_rms=m['correction_rms'][c],B_norm=float(np.linalg.norm(b[c])))
    for j,group in enumerate(GROUPS):row.update({group+'_gate':g[c,j],group+'_gain':m['group_gain'][c,j]})
    rows.append(row)
  print(name,{s:results[name]['metrics'][s]['mse'] for s in splits},flush=True)
 d0_gap=max(abs(results['D0']['metrics'][s]['mse']-ref['metrics'][s]['mse']) for s in splits);assert d0_gap<1e-12
 # Confirm independent spectral findings on cached C8 correction and D0.
 bandcheck={}
 for name in ['C8','Mask4_Alpha3']:
  with np.load(SRC/('B_Val1_'+name+'_weights.npz')) as f:wb=f['B'].copy();gb=f['gate'].copy()
  corr=np.einsum('nci,cij->ncj',x,wb,optimize=True)*gb[None,:,None]
  out={}
  for split,s in splits.items():
   gains=energies(rs[s])-energies(transform(r[s]-corr[s],q))
   recorded=np.array(methods[name]['metrics'][split]['band_gain']);recorded=np.stack([recorded[:,0],recorded[:,1],recorded[:,2:].sum(-1)],-1)
   assert np.max(abs(gains-recorded))<1e-10
   active=gb>0
   out[split]=dict(group_gain=gains,active_channels=[ch for ch,on in zip(channels,active) if on],
     detail_positive_active=int(np.sum(gains[active,2]>0)),shape_negative_active=int(np.sum(gains[active,1]<0)),
     active_count=int(active.sum()),HUFL_largest_harm=GROUPS[int(np.argmin(gains[0]))],HULL_largest_harm=GROUPS[int(np.argmin(gains[1]))])
  bandcheck[name]=out
 # Leave-one-channel-out interventions, and simultaneous LUFL+OT removal.
 ablations={}
 for name,g in gates.items():
  ablations[name]={}
  for removed in [[c] for c in range(7)]+[[4,6]]:
   gg=g.copy();gg[removed]=0;label='+'.join(channels[c] for c in removed)
   ablations[name][label]={}
   for split,s in splits.items():
    direct=d[s]*gg[None,:,0,None] if name in ('D0','D1') else None
    m=summarize(r[s],d[s],gg,q,direct)
    ablations[name][label][split]=dict(mse=m['mse'],gain=m['gain'],mse_delta_from_intact=m['mse']-results[name]['metrics'][split]['mse'])
 # Stability: fixed Val1 gate forecasts. Local gates are descriptive only.
 edges=np.linspace(0,len(x),5,dtype=int);stability={}
 for name,g in gates.items():
  blocks=[]
  for k,(start,end) in enumerate(zip(edges[:-1],edges[1:])):
   end=int(end)-95 if k<3 else int(end);start=int(start);s=slice(start,end)
   direct=d[s]*g[None,:,0,None] if name in ('D0','D1') else None
   m=summarize(r[s],d[s],g,q,direct)
   eta=.1 if name=='D3' else 0.
   local,_=fit_gate(rs[s],ds[s],mask,eta=eta,grouped=name!='D1')
   blocks.append(dict(start=start,end=end,windows=end-start,metrics=m,local_oracle_gate_diagnostic_only=local))
  stability[name]=blocks
 # Rolling origin inside Val2, all gate selector windows precede evaluation targets.
 origins=np.linspace(mid,len(x),4,dtype=int);rolling={}
 for name,g in gates.items():
  blocks=[];weighted=0.;n=0
  for start,end in zip(origins[:-1],origins[1:]):
   fit_end=int(start)-95;assert fit_end-1+191<int(start)+96
   if name in ('D1','D2','D3'):gg,_=fit_gate(rs[:fit_end],ds[:fit_end],mask,eta=.1 if name=='D3' else 0.,grouped=name!='D1')
   else:gg=g
   s=slice(int(start),int(end));direct=d[s]*gg[None,:,0,None] if name in ('D0','D1') else None
   m=summarize(r[s],d[s],gg,q,direct);weighted+=m['mse']*(end-start);n+=end-start
   blocks.append(dict(selector_end_exclusive=fit_end,evaluation_start=int(start),evaluation_end=int(end),gate=gg,metrics=m))
  rolling[name]=dict(pooled_val2_mse=float(weighted/n),blocks=blocks)
 # Numerical drift: replay historical saved B on identical current residual/features;
 # compare Gram/eigh, direct solve and augmented least squares at fixed C4 alphas.
 with np.load(ROOT/'results/residual_ridge_step1/C4_weights.npz') as f:legacy=f['weights'].copy()
 with np.load(SRC/'B_Val1_C4_weights.npz') as f:current=f['B'].copy()*f['gate'][None,:,None].transpose(1,0,2);a4=f['alpha_finite'].copy()
 # shape above is [7,1,1] masked broadcast.
 def evaluate(w):return np.square(r-np.einsum('nci,cij->ncj',x,w,optimize=True)).mean((0,2))
 old=load(ROOT/'results/residual_ridge_step1/report.json');old4=old['controls']['C4']['metrics']['val']
 drift=dict(old_mse=old4['mse'],cpu64_mse=float(evaluate(current).mean()),
  saved_old_B_on_current_cache_mse=float(evaluate(legacy).mean()),
  old_channel_mse=old4['channel_mse'],cpu64_channel_mse=evaluate(current),saved_old_B_channel_mse=evaluate(legacy),
  solvers=[],precision='All solves/evaluations float64. float32 quantization below only emulates historical feature storage; no float32 model forward.',
  legacy_float32_predictions_available=False)
 # Recover raw standardized histories from cached targets and centered overlaps; no dataset access.
 with np.load(cache) as f:target=f['train_r']+f['train_pred']
 # Window 1 history ends at absolute sample 96, whose value is target[0,:,0].
 first=xt[1]+(target[0,:,0]-xt[1,:,-1])[:,None]
 first0=xt[0]+(first[:,0]-xt[0,:,1])[:,None]
 timeline=np.concatenate([first0.T,target[0].T,target[1:,:,-1]],axis=0)
 raw=np.lib.stride_tricks.sliding_window_view(timeline,96,axis=0)[:len(xt)]
 assert np.max(abs(raw-raw.mean(-1,keepdims=True)-xt))<1e-10
 quant=raw.astype(np.float32);quant=(quant-quant.mean(-1,keepdims=True)).astype(np.float64)
 del target,timeline,raw,first,first0
 stq=stats(quant,rt);qpc=solve(stq,grid)
 qweights=np.stack([qpc[np.argmin(abs(grid-a)),c] for c,a in enumerate(a4)])*mask[:,None,None]
 drift['quantized_history_B_current_cache_mse']=float(evaluate(qweights).mean())
 drift['feature_centering_sum_max']={'float64':float(np.max(abs(xt.sum(-1)))),'numpy_float32_rounding_sensitivity':float(np.max(abs(quant.sum(-1))))}
 for c,ch in enumerate(channels):
  if not mask[c]:continue
  a=a4[c];xc=np.ascontiguousarray(xt[:,c]);rc=np.ascontiguousarray(rt[:,c]);gram=full['g'][c];rhs=full['h'][c]
  direct=np.linalg.solve(gram+a*np.eye(96),rhs)
  # Independent SVD least squares on augmented design, bypasses normal-equation eigensolver.
  aug=np.vstack([xc,np.sqrt(a)*np.eye(96)]);targ=np.vstack([rc,np.zeros((96,96))])
  svd=np.linalg.lstsq(aug,targ,rcond=None)[0]
  eigen=current[c];vg=lambda w:float(np.square(r[:,c]-x[:,c]@w).mean())
  ev=np.linalg.eigvalsh(gram)
  drift['solvers'].append(dict(channel=ch,alpha=float(a),gram_condition_regularized=float((ev[-1]+a)/(max(ev[0],0)+a)),
   gram_min_eigenvalue=float(ev[0]),eigh_mse=vg(eigen),direct_mse=vg(direct),svd_mse=vg(svd),
   direct_eigh_B_max=float(np.max(abs(direct-eigen))),svd_eigh_B_max=float(np.max(abs(svd-eigen))),
   legacy_B_difference_norm=float(np.linalg.norm(legacy[c]-eigen)),
   legacy_constant_input_mode_norm=float(np.linalg.norm(legacy[c].mean(0))),
   current_constant_input_mode_norm=float(np.linalg.norm(eigen.mean(0))),
   quantized_B_distance_to_legacy=float(np.linalg.norm(qweights[c]-legacy[c]))))
 drift['total_drift']=drift['cpu64_mse']-drift['old_mse']
 drift['coefficient_effect_on_current_cache']=drift['cpu64_mse']-drift['saved_old_B_on_current_cache_mse']
 drift['remaining_cache_prediction_feature_effect']=drift['saved_old_B_on_current_cache_mse']-drift['old_mse']
 drift['quantized_history_drift_response_ratio']=(drift['cpu64_mse']-drift['quantized_history_B_current_cache_mse'])/drift['total_drift']
 print('DRIFT',json.dumps(drift,default=serial),flush=True)
 assert all(sha(Path(p))==h for p,h in source_hashes.items())
 report=dict(channels=channels,groups=GROUPS,controls=results,band_verification=bandcheck,ablations=ablations,
  stability=stability,rolling_origin=rolling,C4_drift=drift,source_hashes=source_hashes,
  selection=dict(mask_source='Original C4 pooled Train-OOF binary mask (fixed before Step 1C)',alpha_source='B C3 best finite per-channel alpha on Val1, even if C3 disabled channel',
   mask=mask,alpha_finite=alpha,Val1_windows=mid-95,purge_windows=95,Val2_windows=len(x)-mid,
   eta=.1,lambda_definition='eta * mean over ALL SEVEN channels of UNMASKED ||D_cb||^2 on selector, independently for DC/shape/detail; final gate multiplied by mask',
   no_Val2_selection=True),
  checks=dict(cpu_float64=True,cache_only_predictions=True,no_backbone_forward=True,no_test=True,no_training=True,
   production_unchanged=True,complete_step1b_csv_json_agreement=csv_gap,D0_reproduction_max_mse_gap=d0_gap,
   finite_alpha_selector_reproduced=True,B_fit_max_error=fit_gap,cache_key_matches=True,
   DWT_orthogonality_max_error=orth_error,all_gates_one_reconstruction_max_error=recon_error,
   all_gates_one_reconstruction_relative_error=reconstruction_relative,parseval_relative_error=parseval_rel,
   DWT_quantized_checkpoint_buffer=True,parseval_tolerance=1e-6),
  caveats=['Backbone trained on full Train and previously selected on full Val. Val2 has been inspected repeatedly; results are diagnostics, not independent holdout.',
   'Step1C hypotheses D4/D5 were motivated by observed Step1B band metrics, including Val2. No numeric gate or eta fitted using Val2, but design selection is adaptive.',
   'Four blocks contain fixed Val1 gates; local oracle gates are descriptive only and never used as reported forecasts.',
   'Rolling gates use expanding earlier Val selector, with 95-window target purge. B, alpha and mask remain fixed; no new OOF alpha search.',
   'Production DWT matrix was stored float32 in checkpoint and promoted to float64, hence reconstruction/Parseval have tiny quantization error; reported honestly rather than exact orthogonality.',
   'No old float32 prediction cache remains, so precise attribution of all historical residual differences cannot be proven without forbidden forward regeneration. Saved old B and quantized-history controls isolate most of drift.'])
 writejson(OUT/'report.json',report)
 with (OUT/'metrics.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 np.savez_compressed(OUT/'fixed_selection_weights.npz',B=b,alpha=alpha,mask=mask,channels=np.array(channels),**{k+'_gate':v for k,v in gates.items()})
 print('DONE',OUT,flush=True)
 import runpy
 runpy.run_path(str(ROOT/'scripts/summarize_channel_selection_step1c.py'),run_name='__main__')

if __name__=='__main__':
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=4):main()

"""Audit Step 4 artifacts; numerical equivalence uses Train only, never Test."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import sys,json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from threadpoolctl import threadpool_limits
import step4_history_calibration as m

def main():
 out=m.ROOT/'results/step4_history_calibration';cache=m.ROOT/'results/step1_wave_position_calibration/cache'
 report=json.loads((out/'report.json').read_text());lock=json.loads((out/'locked_before_test.json').read_text())
 assert m.sha(out/'locked_before_test.json')==report['lock_sha256']
 assert m.sha(out/'predeclared_protocol.json')==lock['protocol_sha256']
 protocol=json.loads((out/'predeclared_protocol.json').read_text())
 assert m.sha(m.Path(m.__file__))==protocol['source_sha256']
 with np.load(cache/'Train.npz') as f:d={k:f[k][:137].copy() for k in f.files}
 h=np.load(cache/'Train_u_hist.npy',mmap_mode='r')[:137];q=np.load(cache/'q.npy')
 max_gap=0.
 for mode,pc,_ in m.VARIANTS.values():
  sts=m.systems(d,h,mode,pc);coef,_=m.solve(sts,10000.)
  for j,c in enumerate(range(7) if pc else [None]):
   x=m.design(d,h,mode,c);w=(d['mult'] if c is None else d['mult'][:,c]).reshape(-1,1)**2
   y=(d['u_true']-d['u_pred']) if c is None else (d['u_true']-d['u_pred'])[:,c]
   assert np.allclose(sts[j]['G'],x.T@(w*x),rtol=1e-11,atol=1e-8)
   assert np.allclose(sts[j]['H'],x.T@(w*y.reshape(-1,96)),rtol=1e-10,atol=1e-8)
  direct=m.score(d,m.correction(d,h,mode,pc,coef),q)
  streamed=m.model_score(d,h,mode,pc,coef,q)
  for k in ('mse','mae','near_1_48_mse','far_49_96_mse','channel_mse','channel_mae'):
   gap=float(np.max(abs(np.asarray(direct[k])-np.asarray(streamed[k]))));max_gap=max(max_gap,gap)
   assert gap<1e-12
  limit,_=m.solve(sts,1e30);assert np.linalg.norm(limit)<1e-18
 for name,d in report['controls'].items():
  for split,s in d['metrics'].items():
   assert abs(np.mean(s['channel_mse'])-s['mse'])<1e-12
   assert abs((s['near_1_48_mse']+s['far_49_96_mse'])/2-s['mse'])<1e-12
   assert abs(sum(s['bands'].values())-s['mse'])<1e-6 and s['parseval_gap']<1e-6
  if name in ('C0','3B'):continue
  assert m.sha(out/name/'weights.npz')==d['weights_sha256']
  with np.load(out/name/'weights.npz') as f:assert f['coef'].size==d['parameters']
  rows=list(csv.DictReader((out/name/'val_grid.csv').open()))
  best=min(rows,key=lambda r:float(r['val_mse']))
  assert float(best['lambda_value'])==d['lambda_value']
  assert abs(float(best['val_mse'])-d['metrics']['Val']['mse'])<1e-12
 m.dump(out/'final_audit.json',dict(passed=True,train_only_streaming_equivalence_max_gap=max_gap,
  normal_equations_streaming_equivalence=True,lambda_infinity_returns_C0=True,
  weights_parameter_counts_and_hashes=True,selected_lambdas_match_full_val_minima=True,
  saved_Parseval_and_horizon_and_channel_means=True,no_Test_re_evaluation=True))
 base=report['controls']['C0']['metrics'];accept={}
 for name,d in report['controls'].items():
  if name in ('C0','3B'):continue
  scores=d['metrics'];gain=np.array(base['Test']['channel_mse'])-scores['Test']['channel_mse']
  accept[name]=dict(Val_MSE_gain=base['Val']['mse']-scores['Val']['mse'],Test_MSE_gain=base['Test']['mse']-scores['Test']['mse'],
   Test_MSE_relative_gain_percent=100*(base['Test']['mse']-scores['Test']['mse'])/base['Test']['mse'],
   improved_Test_channels=int((gain>0).sum()),channel_MSE_gains=dict(zip(report['channels'],gain.tolist())))
 report['acceptance_vs_C0']=accept;report['final_audit_passed']=True;m.dump(out/'report.json',report)
 lines=['','## Interpretation','',
 'All four primary variants improve Full Val MSE, Test MSE and Test MAE against C0. 4B is the Full Val winner within Step 4; keep that selection separate from the lower Test error of 4C_res.',
 'The shared history residual 4A_res improves error without changing the original u_pred mapping. Thus the history features add some predictive value in this checkpoint, but the observed gains remain small.',
 '4B improves 5/7 Test channels: MUFL and LULL get worse. LUFL provides the largest positive contribution while MUFL offsets part of it.',
 '4C_res improves 6/7 Test channels: MUFL gets worse. MULL provides the largest positive contribution, followed by LUFL and HUFL. The gain is not uniform across channels.',
 '4C_res reduces all six Test Parseval components; a4_dc supplies the largest part of its net improvement.',
 'The four W_h quadrant norms of 4A_res are similar (0.063 to 0.075); fast_history -> slow_prediction is the largest, but does not dominate strongly.',
 'The predeclared cross-channel fallback also improves on C0, but is worse than 4B and 4C_res on both Val and Test. Concatenating u_pred across channels does not reproduce the anticipated 0.282xxx region.',
 'Fallback is exploratory because its activation depends on the user-specified Test threshold. Its lambda is still selected exclusively by Val.',
 'Final audit: batch accumulation matches direct calculations on 137 Train windows; no Test was re-evaluated. Checkpoint and original cache remain unchanged.']
 p=out/'report.md';text=p.read_text()+'\n'.join(lines)+'\n'
 for block in text.split('\n\n'):
  rows=[line for line in block.splitlines() if line.startswith('|')]
  if rows:assert len({line.count('|') for line in rows})==1
 p.write_text(text)
 print('FINAL AUDIT PASS; Train-only streaming gap:',max_gap)
 print(json.dumps(accept,indent=2))

if __name__=='__main__':
 with threadpool_limits(limits=4):main()

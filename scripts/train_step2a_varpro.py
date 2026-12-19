"""Warm-start Step2A: paired fixed-budget alternating full-Train Ridge pilot."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,csv,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from models.MultiScaleSpectralKAEM_MSE_RevIN_nobaseline import Model
from utils.directml import PrimitiveAdamW
from channel_selection_step1c import sha,serial,writejson
BANDS=['a4_dc','a4_shape','d4','d3','d2','d1']

def create(cfg,alpha,mask):
 return Model(active_bands=len(cfg['active_bands']),basis_type=cfg['basis_type'],legendre_degree=cfg['basis_count'],conditioner_type='two_stream',hidden=cfg['hidden'],dropout=cfg['dropout'],cmax=cfg['cmax'],order=cfg['order'],radius=cfg['radius'],intervals=cfg['intervals'],revin_affine=cfg['revin_affine'],**cfg['two_stream_config'],residual_ridge=True,residual_ridge_alpha=alpha,residual_ridge_mask=mask).double()

def optimizer(model,lr):
 groups={}
 for name,p in model.named_parameters():
  no=(name.endswith('log_scale') or name.endswith('.bias') or name=='bias' or name.endswith('.bias_dc') or name=='bias_dc' or name.startswith('normalization.'))
  p1=model.is_phase1_param(name);wd=0. if no else (.05 if name.startswith('conditioner.trend_stream.') else .01)
  rate=lr if p1 else lr*.5
  groups.setdefault((rate,wd),[]).append(p)
 return PrimitiveAdamW([dict(params=ps,lr=rate,weight_decay=wd) for (rate,wd),ps in groups.items()])

@torch.no_grad()
def predict(model,windows,batch=64,base=False):
 model.eval();out=[]
 for w in windows.split(batch):out.append(model.forward_details(w[:,:96],apply_residual=not base)['prediction'])
 return torch.cat(out)

@torch.no_grad()
def fit(model,windows,gram,features):
 pred=predict(model,windows,base=True);r=(windows[:,96:]-pred).transpose(1,2).numpy()
 rhs=np.stack([np.ascontiguousarray(features[:,c]).T@np.ascontiguousarray(r[:,c]) for c in range(7)])
 model.residual_ridge.fit_full_train(gram,rhs)
 return pred

@torch.no_grad()
def metrics(pred,target,q):
 err=target-pred;n=err.numel();per=err.shape[0]*96
 channel_mse=err.square().sum((0,1))/per;channel_mae=err.abs().sum((0,1))/per
 spec=err.transpose(1,2)@q.T;a,*detail=spec.split((6,6,12,24,48),-1);dc=a.mean(-1,keepdim=True)
 bands=torch.stack([(dc.square()*6).sum((0,2)),(a-dc).square().sum((0,2))]+[v.square().sum((0,2)) for v in detail],-1)/per
 return dict(mse=float(err.square().sum()/n),mae=float(err.abs().sum()/n),channel_mse=channel_mse.numpy(),channel_mae=channel_mae.numpy(),band_mse=bands.numpy(),windows=len(err),elements=n)

def score(pred,windows,q):
 mid=len(windows)//2
 return {name:metrics(pred[s],windows[s,96:],q) for name,s in {'Val1':slice(0,mid-95),'Val2':slice(mid,None),'Val':slice(None)}.items()}

def state(model):return {k:v.detach().clone() for k,v in model.state_dict().items()}

def checkpoint(path,model,epoch,cfg,alpha,mask,updates):
 torch.save(dict(model=state(model),epoch=epoch,base_config=cfg,alpha=alpha,mask=mask,updates=updates,device='cpu',dtype='float64',B_matches_theta=True),path)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=5);ap.add_argument('--lr',type=float,default=1e-4);ap.add_argument('--preflight-only',action='store_true');a=ap.parse_args()
 torch.set_num_threads(4);torch.manual_seed(2021);np.random.seed(2021)
 ck=next((ROOT/'checkpoints').glob('*fromscratch*'));cfg=json.loads((ck/'config.json').read_text());src=ROOT/'results/channel_selection_step1c'
 selection=json.loads((src/'report.json').read_text())['selection'];alpha=selection['alpha_finite'];mask=selection['mask']
 out=ROOT/'results/step2a_varpro_pilot';out.mkdir(exist_ok=True)
 # No accidental second training run overwrites results.
 if (out/'report.json').exists() and not a.preflight_only:raise RuntimeError('Completed pilot exists; choose a new output explicitly before training again')
 files=[ck/'checkpoint.pth',ck/'config.json',src/'report.json',ROOT/'results/channel_selection_step1b/train_val_cpu64_predictions.npz']
 hashes={str(p):sha(p) for p in files}
 frame=pd.read_csv(ROOT/'dataset/ETTh2.csv',nrows=11520);raw=frame.iloc[:,1:].to_numpy(dtype=np.float64);assert list(frame.columns[1:])==cfg['channels']
 scaler=StandardScaler().fit(raw[:8640]);windows={}
 for name,(start,end) in {'train':(0,8640),'val':(8544,11520)}.items():
  val=scaler.transform(raw[start:end]);w=np.lib.stride_tricks.sliding_window_view(val,192,axis=0).transpose(0,2,1).copy();windows[name]=torch.from_numpy(w)
 train,val=windows['train'],windows['val'];xt=(train[:,:96].transpose(1,2)-train[:,:96].transpose(1,2).mean(-1,keepdim=True)).numpy()
 gram=np.stack([np.ascontiguousarray(xt[:,c]).T@np.ascontiguousarray(xt[:,c]) for c in range(7)])
 initial=torch.load(ck/'checkpoint.pth',map_location='cpu',weights_only=True)
 model=create(cfg,alpha,mask);missing=model.load_state_dict(initial,strict=False)
 assert set(missing.missing_keys)=={'residual_ridge.B','residual_ridge.alpha','residual_ridge.mask'} and not missing.unexpected_keys
 model.set_warmup_phase(2);model.eval()
 base_train=fit(model,train,gram,xt);base_val=predict(model,val,base=True);d0_val=predict(model,val);q=model.wavelet.matrix
 cache=ROOT/'results/channel_selection_step1b/train_val_cpu64_predictions.npz'
 with np.load(cache) as f:
  feature_gap=float(np.max(abs(xt-f['train_x'])));cache_gap=float(np.max(abs(base_val.transpose(1,2).numpy()-f['val_pred'])))
  expected_correction=np.einsum('nci,cij->ncj',f['val_x'],np.load(src/'fixed_selection_weights.npz')['B'],optimize=True)*np.array(mask)[None,:,None]
  forecast_gap=float(np.max(abs(d0_val.numpy()-(f['val_pred']+expected_correction).transpose(0,2,1))))
 baseline=score(base_val,val,q);d0=score(d0_val,val,q)
 reference=json.loads((src/'report.json').read_text())['controls']['D0']['metrics']
 mse_gap=max(abs(d0[s]['mse']-reference[s]['mse']) for s in d0)
 reference_mae=float(np.abs((val[:,96:].numpy()-(base_val.numpy()+expected_correction.transpose(0,2,1)))).mean())
 mae_gap=abs(d0['Val']['mae']-reference_mae)
 assert feature_gap<1e-12 and cache_gap<1e-10 and forecast_gap<1e-9 and mse_gap<=1e-6 and mae_gap<1e-10
 frozen_state=state(model)
 # Roundtrip checks theta, B, mask and alpha together on real inputs.
 checkpoint(out/'frozen_D0.pt',model,0,cfg,alpha,mask,0)
 loaded=create(cfg,alpha,mask);loaded.load_state_dict(torch.load(out/'frozen_D0.pt',weights_only=True)['model'],strict=True);loaded.eval()
 roundtrip=float((loaded(val[:3,:96])-model(val[:3,:96])).abs().max());assert roundtrip==0
 check=dict(D0_mse_gap=mse_gap,D0_forecast_max_gap=forecast_gap,D0_mae_gap=mae_gap,baseline_prediction_cache_max_gap=cache_gap,
  feature_cache_gap=feature_gap,checkpoint_prediction_max_gap=roundtrip,train_windows=len(train),val_windows=len(val),val1_windows=1297,val2_windows=1393,
  train_only_solve=True,inference_X_only=True,float64_cpu=True,no_test=True)
 writejson(out/'preflight.json',check);print('PREFLIGHT PASS',json.dumps(check),flush=True)
 if a.preflight_only:return
 config=dict(epochs=a.epochs,batch_size=64,seed=2021,lr=a.lr,phase2_lr_factor=.5,scheduler='cosine over fixed 5-epoch budget',
  optimizer='PrimitiveAdamW reset equally for both branches; original no-decay/trend=0.05/other=0.01 groups',
  checkpoint_selection='minimum Val1 MSE over trained epochs 1..5; no Val2 selection; epoch0 kept separately as frozen D0',
  algorithm='Alternating approximation: exact full-Train eval-mode B at start/end of epoch, fixed B for minibatch theta updates; original dropout during theta training',
  threshold=.245695,fixed_alpha=alpha,fixed_mask=mask,source_hashes=hashes)
 writejson(out/'config.json',config)
 history={};selected={};total_start=time.time()
 for branch in ['EBM_only','VarPro']:
  m=create(cfg,alpha,mask);m.load_state_dict(frozen_state,strict=True)
  if branch=='EBM_only':m.residual_ridge.B.zero_()
  m.set_warmup_phase(2);opt=optimizer(m,a.lr);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs)
  best=float('inf');best_epoch=0;history[branch]=[];updates=0
  for epoch in range(1,a.epochs+1):
   start=time.time()
   if branch=='VarPro':fit(m,train,gram,xt)
   torch.manual_seed(2021+epoch);order=np.random.default_rng(2021+epoch).permutation(len(train));m.train();sum_loss=0.;sum_mse=0.;count=0
   for step,s in enumerate(range(0,len(train),64),1):
    w=train[order[s:s+64]];opt.zero_grad();pred=m(w[:,:96]);mse=(pred-w[:,96:]).square().mean();penalty=m.residual_ridge.penalty()/train[:,96:].numel() if branch=='VarPro' else mse.new_zeros(())
    loss=mse+penalty
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
    loss.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()):raise FloatingPointError('Nonfinite gradient')
    opt.step();updates+=1;sum_loss+=loss.item()*len(w);sum_mse+=mse.item()*len(w);count+=len(w)
    if step%50==0:print(branch,'epoch',epoch,'batch',step,'/',math.ceil(len(train)/64),flush=True)
   # Always solve using the SAME theta that is scored and saved.
   if branch=='VarPro':fit(m,train,gram,xt)
   validation=score(predict(m,val),val,q);record=dict(epoch=epoch,updates=updates,train_mse=sum_mse/count,train_objective=sum_loss/count,seconds=time.time()-start,metrics=validation,lr=[g['lr'] for g in opt.param_groups])
   history[branch].append(record)
   if validation['Val1']['mse']<best:
    best=validation['Val1']['mse'];best_epoch=epoch;checkpoint(out/(branch+'_best.pt'),m,epoch,cfg,alpha,mask,updates)
   checkpoint(out/(branch+'_last.pt'),m,epoch,cfg,alpha,mask,updates)
   writejson(out/'history.json',history)
   print(branch,'epoch',epoch,'Val1',validation['Val1']['mse'],'Val2',validation['Val2']['mse'],'seconds',record['seconds'],flush=True)
   sched.step()
  loaded=torch.load(out/(branch+'_best.pt'),weights_only=True);m.load_state_dict(loaded['model'],strict=True);m.eval()
  selected[branch]=dict(epoch=loaded['epoch'],updates_at_selected_checkpoint=loaded['updates'],total_training_updates=updates,metrics=score(predict(m,val),val,q))
 history['frozen_D0']=d0;history['frozen_EBM']=baseline
 var=selected['VarPro']['metrics'];ebm=selected['EBM_only']['metrics']
 criteria=dict(beats_matched_EBM_only=var['Val2']['mse']<ebm['Val2']['mse'],within_D0_plus_0_0003=var['Val2']['mse']<=.245695)
 passed=all(criteria.values());diagnostics={}
 # Refit best and final VarPro to detect stale B/checkpoint mismatch, even on PASS.
 for label in ['best','last']:
  saved=torch.load(out/('VarPro_'+label+'.pt'),weights_only=True);m.load_state_dict(saved['model'],strict=True);before=m.residual_ridge.B.clone();old_pred=predict(m,val)
  fit(m,train,gram,xt);fresh_pred=predict(m,val)
  diagnostics['VarPro_'+label+'_B_refit']=dict(B_max_difference=float((before-m.residual_ridge.B).abs().max()),forecast_max_difference=float((fresh_pred-old_pred).abs().max()),metrics=score(fresh_pred,val,q))
 if not passed:
  saved=torch.load(out/'EBM_only_best.pt',weights_only=True);m.load_state_dict(saved['model'],strict=True);fit(m,train,gram,xt)
  diagnostics['D0_on_matched_EBM_only']=score(predict(m,val),val,q);checkpoint(out/'EBM_only_best_plus_D0.pt',m,saved['epoch'],cfg,alpha,mask,saved['updates'])
 assert all(sha(Path(p))==h for p,h in hashes.items())
 assert selected['VarPro']['total_training_updates']==selected['EBM_only']['total_training_updates']
 report=dict(pilot_pass=passed,criteria=criteria,preflight=check,config=config,selected=selected,frozen_D0=d0,frozen_EBM=baseline,
  diagnostics=diagnostics,channels=cfg['channels'],bands=BANDS,history=history,total_seconds=time.time()-total_start,
  limitations=['Single warm-start seed and fixed 5-epoch pilot; not full training from scratch.',
   'Backbone previously selected using full Val and Val2 repeatedly inspected; diagnostic only.',
   'Alternating B/theta with dropout in minibatches is an approximation; finite-difference test validates reduced objective on a small deterministic problem, not exactness of each minibatch step.',
   'No Test evaluation; Step2B/3/4 not run.'])
 writejson(out/'report.json',report)
 rows=[]
 for branch,values in [('Frozen_EBM',baseline),('Frozen_D0',d0)]+[(k,v['metrics']) for k,v in selected.items()]+([('EBM_only_plus_D0',diagnostics['D0_on_matched_EBM_only'])] if not passed else []):
  for split,mt in values.items():
   for c,ch in enumerate(cfg['channels']):
    row=dict(control=branch,split=split,channel=ch,total_mse=mt['mse'],total_mae=mt['mae'],channel_mse=mt['channel_mse'][c],channel_mae=mt['channel_mae'][c])
    row.update({band+'_mse':mt['band_mse'][c,j] for j,band in enumerate(BANDS)});rows.append(row)
 with (out/'metrics.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=['# Step 2A — Pilot warm-start','',f"Kết quả: {'✅ PASS' if passed else '❌ FAIL'} theo tiêu chí định trước.",'',
  'Hai nhánh cùng checkpoint, 5 epoch × 133 batch = 665 cập nhật, batch 64, CPU float64; AdamW khởi tạo lại, LR 1e-4 và cosine. Chọn checkpoint bằng Val-1. Mask/alpha D0 cố định. Không Test.','',
  '| Đối chứng | Epoch chọn | Val-1 MSE | Val-2 MSE | Full Val MSE | Full Val MAE |','|---|---:|---:|---:|---:|---:|']
 for name,vals,epoch in [('Frozen EBM',baseline,0),('Frozen D0',d0,0)]+[(k,v['metrics'],v['epoch']) for k,v in selected.items()]:lines.append(f"| {name} | {epoch} | {vals['Val1']['mse']:.9f} | {vals['Val2']['mse']:.9f} | {vals['Val']['mse']:.9f} | {vals['Val']['mae']:.9f} |")
 if not passed:
  vals=diagnostics['D0_on_matched_EBM_only'];lines.append(f"| EBM-only + D0 refit | {selected['EBM_only']['epoch']} | {vals['Val1']['mse']:.9f} | {vals['Val2']['mse']:.9f} | {vals['Val']['mse']:.9f} | {vals['Val']['mae']:.9f} |")
 lines+=['','## PASS / FAIL','', '- ✅ Forward, mask, B=0, solver tham chiếu, gradient sai phân hữu hạn, checkpoint và batch cuối đã qua unit test.',f"- ✅ D0 tái hiện: MSE gap={mse_gap:.3g}; forecast max gap={forecast_gap:.3g}; MAE gap={mae_gap:.3g}."]
 for k,v in criteria.items():lines.append(f"- {'✅' if v else '❌'} {k}.")
 for label in ['best','last']:
  z=diagnostics['VarPro_'+label+'_B_refit'];lines.append(f"- Giải lại B tại θ {label}: max |ΔB|={z['B_max_difference']:.3g}; max |Δforecast|={z['forecast_max_difference']:.3g}; Val-2 MSE={z['metrics']['Val2']['mse']:.9f}.")
 lines+=['','## Diễn giải','',
  'Giải B đầu mỗi epoch trên toàn bộ Train, giữ cố định khi update θ theo minibatch; trước validation/checkpoint giải lại trên toàn bộ Train tại đúng θ. Đây là cập nhật luân phiên xấp xỉ, không phải VarPro chính xác ở từng minibatch.',
  'Correction cộng sau inverse RevIN trong đơn vị Train StandardScaler, không intercept, không nhân scale lần hai. B/mask/alpha là buffer trong model và lưu cùng θ. Inference chỉ cần X.',
  'Backbone đã từng được chọn trên full Val; Val-2 đã được xem trước. Kết quả là diagnostic seed 2021, chưa xác nhận tổng quát hóa độc lập. Không tự động chạy 2B/3/4.','',
  'Chi tiết từng channel và sáu band trong metrics.csv; lịch từng epoch và tiêu chí trong report.json.','']
 (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
 print('RESULT',json.dumps(dict(pass_=passed,criteria=criteria,VarPro_Val2=var['Val2']['mse'],EBM_only_Val2=ebm['Val2']['mse'])),flush=True)
 print('REPORT',out,flush=True)
if __name__=='__main__':
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=4):main()

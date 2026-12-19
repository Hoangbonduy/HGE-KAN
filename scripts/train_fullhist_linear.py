"""ETTh2 96->96, C0 +624 parameters: full history for three linear heads.
Random initialization; original C0 optimizer, warmup, LR, and Full Val selection.
No Ridge. --check-only performs architecture and GPU checks, never epochs.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from models.MultiScaleSpectralKAEM_MSE_RevIN_nobaseline import Model
from train_step3_fromscratch import build_optimizer,build_scheduler,batches,evaluate,cpu_state,atomic_torch,ARCHIVE
from channel_selection_step1c import sha,writejson
from utils.directml import acquire_directml_device

MODEL_ID='ETTh2_96_96_twostream_ci_fullhist_linear_cq0.5_wu3_lr0.001'
MODEL_NAME='MultiScaleSpectralKAEM_MSE_RevIN_nobaseline'
SETTING=f'long_term_forecast_{MODEL_ID}_{MODEL_NAME}_ETTh2_ftM_sl96_ll0_pl96_Exp_0'
SHAPES={'conditioner.trend_stream.w_trend_shared.weight':(6,96),
 'conditioner.trend_stream.w_dc_shared.weight':(1,96),'conditioner.w_d4_shared.weight':(6,96)}

def make(cfg,full=True):
 tw=dict(cfg['two_stream_config'],linear_full_history=full)
 return Model(active_bands=5,basis_type=cfg['basis_type'],legendre_degree=cfg['basis_count'],
  conditioner_type='two_stream',hidden=cfg['hidden'],dropout=cfg['dropout'],cmax=cfg['cmax'],
  order=cfg['order'],radius=cfg['radius'],intervals=cfg['intervals'],revin_affine=True,**tw).float()

def check(cfg,ck,device,adapter):
 torch.manual_seed(2021);old=make(cfg,False)
 torch.manual_seed(2021);new=make(cfg,True)
 a,b=old.state_dict(),new.state_dict();assert a.keys()==b.keys()
 assert sum(p.numel() for p in old.parameters())==2569
 assert sum(p.numel() for p in new.parameters())==3193
 for k,v in b.items():
  if k in SHAPES:assert tuple(v.shape)==SHAPES[k] and torch.count_nonzero(v)==0
  else:assert torch.equal(v,a[k]),k
 old.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
 c=new.conditioner
 assert c.coarse_in_dim==48 and c.coarse_hidden==16 and not c.coarse_include_d2_d1
 assert c.coarse_stream.encode.in_features==48 and c.coarse_stream.encode.out_features==16
 assert c.proj_a4_dc_res.in_features==19 and c.c2_coarse_in.in_features==19
 assert new.residual_ridge is None
 seen={};handles=[]
 def capture(name):
  def hook(module,args):seen[name]=args[0].detach().clone()
  return hook
 for name,layer in [('trend',c.trend_stream.w_trend_shared),('dc',c.trend_stream.w_dc_shared),
                    ('d4',c.w_d4_shared),('coarse',c.coarse_stream)]:
  handles.append(layer.register_forward_pre_hook(capture(name)))
 x=torch.randn(2,96,7);new.eval()
 with torch.no_grad():
  new(x);normalized,_=new.normalization(x.transpose(1,2));history=new.history_wavelet(normalized)
  expected=torch.cat((history[...,:24],normalized[...,-24:]),dim=-1)
  for name in ('trend','dc','d4'):assert torch.equal(seen[name],history)
  assert torch.equal(seen['coarse'],expected)
 for h in handles:h.remove()
 # Channel independence under a nonzero learned linear map.
 with torch.no_grad():
  c.trend_stream.w_trend_shared.weight.normal_(0,.01)
  c.trend_stream.w_dc_shared.weight.normal_(0,.01)
  p=new(x);changed=x.clone();changed[:,:,0]+=torch.randn_like(changed[:,:,0])*2
  p2=new(changed);assert torch.equal(p[:,:,1:],p2[:,:,1:])
 # DirectML backward in both existing warmup phases; no optimizer or updates.
 torch.manual_seed(2021);gpu=make(cfg,True).to(device)
 gx=x.to(device);gy=torch.randn_like(x).to(device)
 for phase in (1,2):
  gpu.set_warmup_phase(phase);gpu.train();gpu.zero_grad(set_to_none=True)
  loss=gpu.training_loss(gx,gy);assert torch.isfinite(loss).cpu().item();loss.backward()
  assert all(p.grad is None or torch.isfinite(p.grad).all().cpu().item() for p in gpu.parameters())
  for name in SHAPES:assert dict(gpu.named_parameters())[name].grad is not None
 del old,new,gpu
 return dict(passed=True,adapter=adapter,C0_parameters=2569,parameters=3193,added_parameters=624,
  changed_shapes=SHAPES,other_initial_tensors_identical=True,old_C0_strict_load=True,
  three_heads_receive_full_history=True,coarse_stays_48_hidden16=True,channel_independent=True,
  DirectML_forward_backward_phases=[1,2],optimizer_steps=0,training_epochs=0)

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--check-only',action='store_true')
 ap.add_argument('--resume',action='store_true')
 ap.add_argument('--output',type=Path,default=ROOT/'checkpoints'/SETTING)
 args=ap.parse_args();torch.set_num_threads(2)
 candidates=list((ROOT/'checkpoints').glob('*per_channel_residual_ridge_fromscratch*/checkpoint.pth'))
 assert len(candidates)==1,'Expected exactly one C0 checkpoint'
 ck=candidates[0];cfg=json.loads((ck.parent/'config.json').read_text())
 assert cfg['lookback']==cfg['horizon']==96 and cfg['revin_affine'] and cfg['two_stream_config']['trend_split_dc']
 assert not cfg['two_stream_config']['coarse_include_d2_d1']
 device,adapter=acquire_directml_device(0)
 checks=check(cfg,ck,device,adapter);print('PREFLIGHT PASS',json.dumps(checks),flush=True)
 if args.check_only:return
 out=args.output
 sources={str(p.relative_to(ROOT)):sha(p) for p in [ck,ck.parent/'config.json',ROOT/'dataset/ETTh2.csv',ARCHIVE,
  ROOT/'models/MultiScaleSpectralKAEM_MSE_RevIN_nobaseline.py',ROOT/'layers_KAEM/two_stream_conditioner.py',
  ROOT/'scripts/train_step3_fromscratch.py',ROOT/'scripts/train_fullhist_linear.py',ROOT/'utils/directml.py']}
 if args.resume:
  assert not (out/'summary.json').exists(),'Completed run; refusing to resume'
  saved_cfg=json.loads((out/'config.json').read_text());assert saved_cfg['source_sha256']==sources
  assert (out/'latest.pt').exists(),'No latest.pt to resume'
 else:out.mkdir(parents=True,exist_ok=False)
 frame=pd.read_csv(ROOT/'dataset/ETTh2.csv',nrows=11520);assert list(frame.columns[1:])==cfg['channels']
 raw=frame.iloc[:,1:].to_numpy(dtype=np.float64)
 scaler=StandardScaler().fit(raw[:8640]);mean=scaler.mean_;scale=scaler.scale_;ws={}
 for name,(s,e) in {'train':(0,8640),'val':(8544,11520)}.items():
  values=((raw[s:e]-mean)/scale).astype(np.float32)
  ws[name]=np.lib.stride_tricks.sliding_window_view(values,192,axis=0).transpose(0,2,1)
 torch.manual_seed(2021);rng=np.random.default_rng(2021);model=make(cfg,True).to(device)
 opt=build_optimizer(model,.001,False,.01,trend_weight_decay=.05,trend_dc_weight_decay=.08,phase2_lr_scale=.5)
 scheduler=build_scheduler(opt,30,warmup_epochs=3,reset_cosine_phase2=True)
 run_cfg=dict(cfg,model_id=MODEL_ID,two_stream_config=dict(cfg['two_stream_config'],linear_full_history=True),
  model_parameters=3193,added_parameters=624,gate=checks,source_sha256=sources,
  initialization='random seed 2021, no C0 weights loaded into training model',
  seed=2021,batch_size=64,epochs=30,patience=10,warmup_epochs=3,phase2_lr_scale=.5,reset_cosine_phase2=True,
  learning_rate=.001,trend_weight_decay=.05,trend_dc_weight_decay=.08,weight_decay=.01,
  residual_ridge=False,checkpoint_selection='minimum Full Val float32 SSE / total elements',validation_only=False,
  test_policy='one evaluation of selected checkpoint after saving a lock; never selects epochs')
 if args.resume:
  latest=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
  model.load_state_dict(latest['model'],strict=True);opt.load_state_dict(latest['optimizer']);scheduler.load_state_dict(latest['scheduler'])
  rng.bit_generator.state=latest['rng'];torch.set_rng_state(latest['torch_rng'])
  hist=latest['history'];best=latest['best'];best_epoch=latest['best_epoch'];start_epoch=latest['epoch']+1
 else:
  writejson(out/'config.json',run_cfg);writejson(out/'preflight.json',checks)
  writejson(out/'scaler.json',dict(mean=mean,scale=scale,channels=cfg['channels'],fit_rows=[0,8640]))
  atomic_torch(out/'random_initial.pth',cpu_state(model))
  initial=evaluate(model,ws['val'],device);best=initial['selection_full_val_mse'];best_epoch=0
  hist=[dict(epoch=0,evaluation=initial)];start_epoch=1
  atomic_torch(out/'checkpoint.pth',cpu_state(model));writejson(out/'history.json',hist)
 for epoch in range(start_epoch,31):
  if epoch-1-best_epoch>=10:print('EARLY STOP',epoch-1,flush=True);break
  model.set_warmup_phase(1 if epoch<=3 else 2);model.train();total=count=0;started=time.time()
  rates=[g['lr'] for g in opt.param_groups]
  for step,(x,y) in enumerate(batches(ws['train'],device,rng),1):
   opt.zero_grad();loss=model.training_loss(x,y)
   if not torch.isfinite(loss).cpu().item():raise FloatingPointError('Nonfinite loss')
   loss.backward();opt.step();total+=loss.detach().cpu().item()*len(x);count+=len(x)
   if step%50==0:print('epoch',epoch,'batch',step,'/133',flush=True)
  val=evaluate(model,ws['val'],device)
  if val['selection_full_val_mse']<best:
   best=val['selection_full_val_mse'];best_epoch=epoch;atomic_torch(out/'checkpoint.pth',cpu_state(model))
  hist.append(dict(epoch=epoch,train_mse=total/count,evaluation=val,learning_rates=rates,seconds=time.time()-started))
  scheduler.step()
  state=opt.state_dict();state['state']={i:{k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in st.items()} for i,st in state['state'].items()}
  atomic_torch(out/'latest.pt',dict(model=cpu_state(model),optimizer=state,scheduler=scheduler.state_dict(),epoch=epoch,
   best=best,best_epoch=best_epoch,history=hist,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state()))
  writejson(out/'history.json',hist)
  print('epoch',epoch,'Train MSE',total/count,'Full Val MSE',val['metrics']['Val']['mse'],'best epoch',best_epoch,flush=True)
 model.load_state_dict(torch.load(out/'checkpoint.pth',map_location='cpu',weights_only=True),strict=True)
 val=evaluate(model,ws['val'],device)
 assert not (out/'locked_before_test.json').exists(),'Test already locked; refusing repeat evaluation'
 writejson(out/'locked_before_test.json',dict(best_epoch=best_epoch,selection_full_val_mse=best,
  checkpoint_sha256=sha(out/'checkpoint.pth'),configuration_sha256=sha(out/'config.json')))
 # First numerical Test read, after checkpoint selection and its lock.
 frame=pd.read_csv(ROOT/'dataset/ETTh2.csv',nrows=14400)
 values=((frame.iloc[11424:14400,1:].to_numpy(dtype=np.float64)-mean)/scale).astype(np.float32)
 windows=np.lib.stride_tricks.sliding_window_view(values,192,axis=0).transpose(0,2,1)
 test=evaluate(model,windows,device)['metrics']['Val']
 assert all(sha(ROOT/p)==h for p,h in sources.items())
 summary=dict(best_epoch=best_epoch,epochs_completed=hist[-1]['epoch'],parameters=3193,added_parameters=624,
  val=val['metrics']['Val'],test=test,adapter=adapter,source_sha256=sources,checks=checks)
 writejson(out/'summary.json',summary)
 text=f"# Full-history linear heads: ETTh2 96 -> 96\n\nBest epoch (Full Val): {best_epoch}. Parameters: 3193 (+624).\n\n"
 text+='| Val MSE | Test MSE | Test MAE |\n|---:|---:|---:|\n'
 text+=f"| {summary['val']['mse']:.9f} | {test['mse']:.9f} | {test['mae']:.9f} |\n"
 (out/'report.md').write_text(text,encoding='utf-8')
 print('FINISHED','Val MSE',summary['val']['mse'],'Test MSE',test['mse'],'Test MAE',test['mae'],flush=True)
 print('OUTPUT',out,flush=True)

if __name__=='__main__':
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=2):main()

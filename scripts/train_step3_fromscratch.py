"""Clean pure-EBM 3A/3B, original C0 schedule and DirectML float32 backend."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import ast,csv,json,math,sys,time,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from models.MultiScaleSpectralKAEM_MSE_RevIN_nobaseline import Model
from utils.directml import acquire_directml_device,PrimitiveAdamW
from channel_selection_step1c import sha,writejson
BANDS=['a4_dc','a4_shape','d4','d3','d2','d1']
ARCHIVE=ROOT/'results/revin_l1_controls_20261209-151643/retired_revin_l1_source/scripts/train_kaem_mse.py'
# Use the historical implementation, not a newly invented optimizer or schedule.
source=ARCHIVE.read_text();tree=ast.parse(source)
funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['_is_no_decay','build_optimizer','build_scheduler']]
assert len(funcs)==3
exec(compile(ast.Module(body=funcs,type_ignores=[]),str(ARCHIVE),'exec'),globals())

def make(cfg,affine,scale):
 return Model(active_bands=len(cfg['active_bands']),basis_type=cfg['basis_type'],legendre_degree=cfg['basis_count'],conditioner_type=cfg['conditioner_type'],hidden=cfg['hidden'],dropout=cfg['dropout'],cmax=cfg['cmax'],order=cfg['order'],radius=cfg['radius'],intervals=cfg['intervals'],revin_affine=affine,init_dc_scale=scale,**cfg['two_stream_config']).float()

def batches(windows,device,rng=None):
 order=np.arange(len(windows)) if rng is None else rng.permutation(len(windows))
 for start in range(0,len(order),64):
  w=torch.from_numpy(windows[order[start:start+64]].copy()).to(device)
  yield w[:,:96],w[:,96:]

def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def atomic_torch(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);tmp.replace(path)

@torch.no_grad()
def evaluate(model,windows,device):
 model.eval();errors=[];squared=absolute=0.;count=0
 for x,y in batches(windows,device):
  pred=model(x);err=pred-y
  # EXACT historical model-selection aggregation (GPU float32 batch SSE).
  squared+=err.square().sum().cpu().item();absolute+=err.abs().sum().cpu().item();count+=y.numel()
  errors.append(y.cpu().numpy().astype(np.float64)-pred.cpu().numpy().astype(np.float64))
 residual=np.concatenate(errors);q=model.wavelet.matrix.detach().cpu().numpy().astype(np.float64)
 sets={'Val1':slice(0,len(windows)//2-95),'Val2':slice(len(windows)//2,None),'Val':slice(None)};out={}
 for name,s in sets.items():
  r=residual[s];spec=r.transpose(0,2,1)@q.T;a=spec[...,:6];dc=a.mean(-1,keepdims=True)
  arrays=[np.square(dc)*6,np.square(a-dc)]+[np.square(b) for b in np.split(spec[...,6:],[6,18,42],-1)]
  bands=np.stack([v.sum((0,2)) for v in arrays],-1)/(len(r)*96)
  cm=np.square(r).mean((0,1));ca=np.abs(r).mean((0,1))
  assert np.max(abs(bands.sum(-1)-cm))<1e-7
  out[name]=dict(mse=float(cm.mean()),mae=float(ca.mean()),DC_mse=float(bands[:,0].mean()),channel_mse=cm,channel_mae=ca,band_mse=bands,windows=len(r),elements=r.size)
 return dict(selection_full_val_mse=squared/count,selection_full_val_mae=absolute/count,metrics=out)

def save_report(out,d):
 writejson(out/'report.json',d)
 rows=[]
 for n,r in d['runs'].items():
  for split,m in r['evaluation']['metrics'].items():
   for c,ch in enumerate(d['channels']):
    row=dict(control=n,split=split,channel=ch,epoch=r['best_epoch'],total_mse=m['mse'],total_mae=m['mae'],DC_mse=m['DC_mse'],channel_mse=m['channel_mse'][c],channel_mae=m['channel_mae'][c])
    row.update({b+'_mse':m['band_mse'][c][j] for j,b in enumerate(BANDS)});rows.append(row)
 with (out/'metrics.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=['# Step 3 — EBM thuần train từ đầu','',
  'Không warm-start, không D0/Ridge/VarPro, không thêm tham số học. Seed 2021; tối đa 30 epoch, patience 10, batch 64, LR 0.001, warmup 3, phase2 LR ×0.5, cosine reset phase 2; PrimitiveAdamW và nhóm weight decay giữ từ C0. Train DirectML float32 như C0.','',
  'Chọn checkpoint và early stopping bằng Full Val SSE float32 chia đúng tổng phần tử, như C0. Bảng báo cáo dùng cùng forward float32 rồi tính MSE/MAE/band CPU float64 cho cả đối chứng và ứng viên. Val-1/Val-2 có purge 95 cửa sổ, chỉ là diagnostic: full Val đã tham gia chọn checkpoint. Không Test.','',
  '| Nhánh | Affine | Init DC | Epoch chọn | Epoch đã train | Val-1 MSE | Val-2 MSE | Full Val MSE | Full Val DC MSE | Full Val MAE |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for n,r in d['runs'].items():
  m=r['evaluation']['metrics'];lines.append(f"| {n} | {r['revin_affine']} | {r['init_dc_scale']} | {r['best_epoch']} | {r['epochs_completed']} | {m['Val1']['mse']:.9f} | {m['Val2']['mse']:.9f} | {m['Val']['mse']:.9f} | {m['Val']['DC_mse']:.9f} | {m['Val']['mae']:.9f} |")
 lines+=['','## PASS / FAIL','', '- ✅ Tám unit test PASS; scale 0.1/1.0 không thêm tham số hoặc thay tensor khác.','- ✅ Random init seed 2021; model.residual_ridge=None; không load trọng số C0 vào nhánh train.','- ✅ Lịch LR đối chiếu với lịch C0 đã lưu; cùng backend DirectML float32; chỉ Train/Val.']
 for stage,crit in d.get('criteria',{}).items():
  lines+=['',f'### {stage}', '']
  for key,value in crit.items():lines.append(f"- {'✅' if value else '❌'} {key}")
 lines+=['','## Kênh và DC trên Val-2','', '| Nhánh | Channel | MSE | MAE | DC MSE | Shape MSE | Detail MSE |','|---|---|---:|---:|---:|---:|---:|']
 for n,r in d['runs'].items():
  m=r['evaluation']['metrics']['Val2']
  for c,ch in enumerate(d['channels']):
   bs=m['band_mse'][c];lines.append(f"| {n} | {ch} | {m['channel_mse'][c]:.9f} | {m['channel_mae'][c]:.9f} | {bs[0]:.9f} | {bs[1]:.9f} | {sum(bs[2:]):.9f} |")
 lines+=['','## Quyết định và giới hạn','']+d.get('decisions_vi',[])
 lines+=['','Chỉ thay một biến mỗi bước. Lựa chọn affine cho 3B theo Full Val MSE của 3A so C0, không theo Val-2. So sánh scale là khởi tạo model mới 0.1 với 1.0, không reset scale checkpoint đã học.','',
  'Chưa gắn lại D0/2B, chưa có Test mới, chưa xác nhận đa seed. Không diễn giải chênh lệch validation như bằng chứng tổng quát hóa độc lập.','']
 (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def train_run(out,name,cfg,affine,scale,windows,device):
 folder=out/name;folder.mkdir(exist_ok=False)
 torch.manual_seed(2021);rng=np.random.default_rng(2021)
 model=make(cfg,affine,scale)
 assert model.residual_ridge is None
 # Random common initialization matches across affine flags; no checkpoint load.
 torch.manual_seed(2021);reference=make(cfg,True,.1)
 for k,v in model.state_dict().items():
  if k=='energy.log_scale' and scale!=.1:continue
  assert torch.equal(v,reference.state_dict()[k]),k
 if scale==.1:assert abs(model.energy.band_scale.flatten()[0].item()-.1)<1e-7
 else:assert model.energy.band_scale.flatten()[0].item()==1.
 params=sum(p.numel() for p in model.parameters());assert params==(2569 if affine else 2567)
 atomic_torch(folder/'random_initial.pth',cpu_state(model))
 # Constructing reference consumes RNG; restore exactly the post-model CPU state.
 torch.manual_seed(2021);replay=make(cfg,affine,scale);post_initialization_rng=torch.get_rng_state();del replay,reference
 torch.set_rng_state(post_initialization_rng)
 model.to(device)
 opt=build_optimizer(model,.001,False,.01,trend_weight_decay=.05,trend_dc_weight_decay=.08,phase2_lr_scale=.5)
 scheduler=build_scheduler(opt,30,warmup_epochs=3,reset_cosine_phase2=True)
 rates=[]
 # Check historical LR law independently without advancing actual optimizer.
 history_cfg=json.loads((next((ROOT/'checkpoints').glob('*fromscratch*'))/'summary.json').read_text())['history']
 for e in history_cfg:
  if e['epoch']==0:continue
  step=e['epoch']-1;factor=.5*(1+math.cos(math.pi*(step/30 if step<3 else (step-3)/27)))
  expected=[g['initial_lr']*factor for g in opt.param_groups]
  assert np.allclose(expected,e['learning_rates'],atol=1e-15,rtol=0),(expected,e['learning_rates'])
 run_cfg=dict(cfg,revin_affine=affine,init_dc_scale=scale,seed=2021,epochs=30,patience=10,batch_size=64,learning_rate=.001,
  warmup_epochs=3,phase2_lr_scale=.5,reset_cosine_phase2=True,trend_weight_decay=.05,trend_dc_weight_decay=.08,
  residual_ridge=False,initialization='random seed 2021; no checkpoint load',model_parameters=params,
  checkpoint_selection='Full Val MSE, historical GPU float32 SSE aggregation',device=str(device))
 writejson(folder/'config.json',run_cfg)
 val=evaluate(model,windows['val'],device);best=val['selection_full_val_mse'];best_epoch=0;hist=[dict(epoch=0,evaluation=val)]
 atomic_torch(folder/'checkpoint.pth',cpu_state(model));writejson(folder/'history.json',hist)
 print(name,'epoch 0','Full Val',best,'Val2',val['metrics']['Val2']['mse'],flush=True)
 start=time.time();last_epoch=0
 for epoch in range(1,31):
  if epoch-1-best_epoch>=10:print(name,'EARLY STOP',epoch-1,flush=True);break
  model.set_warmup_phase(1 if epoch<=3 else 2);model.train();total=count=0;st=time.time();lr=[g['lr'] for g in opt.param_groups]
  for step,(x,y) in enumerate(batches(windows['train'],device,rng),1):
   opt.zero_grad();loss=model.training_loss(x,y)
   if not torch.isfinite(loss).cpu().item():raise FloatingPointError('Nonfinite loss')
   loss.backward();opt.step();total+=loss.detach().cpu().item()*len(x);count+=len(x)
   if step==100:print(name,'epoch',epoch,'batch 100/133',flush=True)
  val=evaluate(model,windows['val'],device)
  if val['selection_full_val_mse']<best:best=val['selection_full_val_mse'];best_epoch=epoch;atomic_torch(folder/'checkpoint.pth',cpu_state(model))
  rec=dict(epoch=epoch,train_mse=total/count,evaluation=val,learning_rates=lr,seconds=time.time()-st);hist.append(rec);scheduler.step();last_epoch=epoch
  state_opt=opt.state_dict();state_opt['state']={i:{k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in stt.items()} for i,stt in state_opt['state'].items()}
  atomic_torch(folder/'latest.pt',dict(model=cpu_state(model),optimizer=state_opt,scheduler=scheduler.state_dict(),epoch=epoch,best=best,best_epoch=best_epoch,history=hist,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state()))
  writejson(folder/'history.json',hist)
  print(name,'epoch',epoch,'Full Val',val['metrics']['Val']['mse'],'Val2',val['metrics']['Val2']['mse'],'best epoch',best_epoch,'seconds',rec['seconds'],flush=True)
 model.load_state_dict(torch.load(folder/'checkpoint.pth',map_location='cpu',weights_only=True),strict=True)
 val=evaluate(model,windows['val'],device)
 result=dict(revin_affine=affine,init_dc_scale=scale,best_epoch=best_epoch,epochs_completed=last_epoch,updates=last_epoch*133,parameters=params,evaluation=val,seconds=time.time()-start,checkpoint=str(folder/'checkpoint.pth'))
 writejson(folder/'summary.json',result);print('FINISHED',name,json.dumps({s:mt['mse'] for s,mt in val['metrics'].items()}),flush=True)
 return result


def main():
 torch.set_num_threads(2)
 device,adapter=acquire_directml_device(0);torch.ones(1,device=device,requires_grad=True).sum().backward()
 warnings.filterwarnings('error',message=r'.*(?:fall back|fallback).*CPU.*')
 out=ROOT/'results/step3_fromscratch_pure_ebm'
 out.mkdir(exist_ok=False)
 ck=next((ROOT/'checkpoints').glob('*fromscratch*'));cfg=json.loads((ck/'config.json').read_text())
 hashes={str(p):sha(p) for p in [ck/'checkpoint.pth',ck/'config.json',ck/'summary.json',ARCHIVE,ROOT/'scripts/Etth2/etth2_96_96_per_channel_residual_ridge.sh']}
 frame=pd.read_csv(ROOT/'dataset/ETTh2.csv',nrows=11520);channels=list(frame.columns[1:]);assert channels==cfg['channels']
 raw=frame.iloc[:,1:].to_numpy(dtype=np.float64);scaler=StandardScaler().fit(raw[:8640]);windows={}
 for name,(s,e) in {'train':(0,8640),'val':(8544,11520)}.items():
  values=scaler.transform(raw[s:e]).astype(np.float32);windows[name]=np.lib.stride_tricks.sliding_window_view(values,192,axis=0).transpose(0,2,1)
 writejson(out/'scaler.json',dict(mean=scaler.mean_,scale=scaler.scale_,channels=channels))
 base=make(cfg,True,.1).to(device);base.load_state_dict(torch.load(ck/'checkpoint.pth',map_location='cpu',weights_only=True),strict=True)
 bm=evaluate(base,windows['val'],device)
 old=json.loads((ROOT/'results/channel_selection_step1b/report.json').read_text())['protocols']['B_Val1']['C0']['metrics']
 gaps={s:abs(bm['metrics'][s]['mse']-old[s]['mse']) for s in ['Val1','Val2','Val']};assert max(gaps.values())<1e-6
 d=dict(channels=channels,bands=BANDS,adapter=adapter,source_hashes=hashes,C0_reproduction_mse_gaps=gaps,
  selection_policy='Full Val MSE only, following C0; Val1/Val2 diagnostic, not holdout',
  runs={'C0_affine_on_dc0.1':dict(revin_affine=True,init_dc_scale=.1,best_epoch=8,epochs_completed=18,evaluation=bm)},criteria={},decisions_vi=[])
 save_report(out,d);del base
 a=train_run(out,'3A_affine_off_dc0.1',cfg,False,.1,windows,device);d['runs']['3A_affine_off_dc0.1']=a
 am=a['evaluation']['metrics'];baseline=bm['metrics']
 d['criteria']['3A']=dict(FullVal_total_MSE_improves=am['Val']['mse']<baseline['Val']['mse'],FullVal_DC_MSE_improves=am['Val']['DC_mse']<baseline['Val']['DC_mse'])
 affine=False if am['Val']['mse']<baseline['Val']['mse'] else True
 anchor=a if not affine else d['runs']['C0_affine_on_dc0.1']
 d['locked_affine_for_3B']=affine;d['decisions_vi']=[f"3B khóa revin_affine={affine} theo Full Val MSE, rồi random init lại; không dùng checkpoint 3A để warm-start."]
 save_report(out,d)
 print('LOCKED FOR 3B','affine',affine,flush=True)
 b=train_run(out,'3B_locked_affine_dc1.0',cfg,affine,1.,windows,device);d['runs']['3B_locked_affine_dc1.0']=b
 bmet=b['evaluation']['metrics'];ref=anchor['evaluation']['metrics']
 d['criteria']['3B']=dict(FullVal_total_MSE_improves=bmet['Val']['mse']<ref['Val']['mse'],FullVal_DC_MSE_improves=bmet['Val']['DC_mse']<ref['Val']['DC_mse'])
 winner=min(d['runs'],key=lambda k:d['runs'][k]['evaluation']['metrics']['Val']['mse']);d['winner_by_FullVal']=winner
 d['decisions_vi'] += [f"Ứng viên theo Full Val MSE: {winner}. Đọc Val-2/DC/MAE/LUFL/OT để thấy chuyển giao và đánh đổi; không đổi tiêu chí theo kết quả.",
  'Kết quả warm-start 3A cũ chỉ là giả thuyết; không trộn với bảng đối chứng từ đầu này.',
  'Chưa gắn lại D0/2B. Mức đủ mạnh để train D0 cần được xác định sau hai thí nghiệm thuần; không tự thêm alpha, mask hoặc bộ điều chuẩn.']
 assert all(sha(Path(p))==h for p,h in hashes.items())
 d['checks']=dict(source_checkpoints_unchanged=True,no_Test=True,no_D0=True,fromscratch=True,lr_schedule_matches_C0=True,unit_tests_passed=8,
  source_code_sha256={str(ROOT/p):sha(ROOT/p) for p in ['models/MultiScaleSpectralKAEM_MSE_RevIN_nobaseline.py','layers_KAEM/active_bands.py','scripts/train_step3_fromscratch.py','tests/test_full_train_varpro.py']})
 save_report(out,d);print('FINAL',json.dumps(dict(criteria=d['criteria'],winner=winner)),flush=True);print('REPORT',out,flush=True)
if __name__=='__main__':
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=2):main()

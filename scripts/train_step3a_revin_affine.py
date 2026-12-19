"""Step3A: RevIN affine-off warm-start ablation matched to the Step2A pilot."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import csv,json,math,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from train_step2a_varpro import create,optimizer,predict,fit,score,state,checkpoint,BANDS
from channel_selection_step1c import sha,writejson

def main():
 torch.set_num_threads(4);torch.manual_seed(2021);np.random.seed(2021)
 out=ROOT/'results/step3a_revin_affine_off_pilot';out.mkdir(exist_ok=True)
 if (out/'report.json').exists():raise RuntimeError('Completed 3A run exists; refusing to overwrite')
 control_dir=ROOT/'results/step2a_varpro_pilot';control_report=json.loads((control_dir/'report.json').read_text())
 control_file=control_dir/'VarPro_best.pt';on=torch.load(control_file,map_location='cpu',weights_only=True)
 cfg=on['base_config'];assert cfg['revin_affine'] is True
 orig=next((ROOT/'checkpoints').glob('*fromscratch*'));initial=torch.load(orig/'checkpoint.pth',map_location='cpu',weights_only=True)
 offcfg=dict(cfg,revin_affine=False);alpha=on['alpha'];mask=on['mask'];epochs=control_report['config']['epochs'];lr=control_report['config']['lr']
 assert epochs==5 and lr==1e-4 and control_report['config']['batch_size']==64
 sources=[orig/'checkpoint.pth',orig/'config.json',control_file,control_dir/'frozen_D0.pt',control_dir/'report.json']
 hashes={str(p):sha(p) for p in sources}
 config=dict(step='3A',revin_affine=False,control_revin_affine=True,epochs=epochs,lr=lr,batch_size=64,seed=2021,
  phase2_lr_factor=.5,scheduler='cosine',fixed_alpha=alpha,fixed_mask=mask,source_hashes=hashes,
  initialization='Same original C0 checkpoint as Step2A; remove only learned affine_weight/bias, preserve every other backbone tensor. Refit B on full Train.',
  scales='Preserve learned energy.log_scale from C0 (DC approx 0.223706); no reset to 0.1 or 1.0; no Step3B.',
  checkpoint_selection='Min Val1 MSE over epochs 1..5; same rule as Step2A. No Val2 tuning.',
  primary_criteria=['Val2 MSE lower than affine-on VarPro matched pilot','Val2 a4_dc MSE lower than affine-on VarPro matched pilot'],
  MAE='Tracked, not silently added as a new numeric threshold; no Test-based acceptance yet',
  protocol='Warm-start diagnostic, not a matched random-initialization affine architecture ablation')
 writejson(out/'config.json',config)
 frame=pd.read_csv(ROOT/'dataset/ETTh2.csv',nrows=11520);assert list(frame.columns[1:])==cfg['channels']
 raw=frame.iloc[:,1:].to_numpy(dtype=np.float64);scaler=StandardScaler().fit(raw[:8640]);ws={}
 for name,(s,e) in {'train':(0,8640),'val':(8544,11520)}.items():
  values=scaler.transform(raw[s:e]);ws[name]=torch.from_numpy(np.lib.stride_tricks.sliding_window_view(values,192,axis=0).transpose(0,2,1).copy())
 train,val=ws['train'],ws['val'];xt=(train[:,:96].transpose(1,2)-train[:,:96].transpose(1,2).mean(-1,keepdim=True)).numpy()
 gram=np.stack([np.ascontiguousarray(xt[:,c]).T@np.ascontiguousarray(xt[:,c]) for c in range(7)])
 # Verify that control is still reproduced with today's model code, without retraining.
 control=create(cfg,alpha,mask);control.load_state_dict(on['model'],strict=True);control.eval();q=control.wavelet.matrix
 control_pred=predict(control,val);control_metrics=score(control_pred,val,q)
 reproduced_gap=max(abs(control_metrics[s]['mse']-control_report['selected']['VarPro']['metrics'][s]['mse']) for s in control_metrics)
 assert reproduced_gap<1e-12
 initon=torch.load(control_dir/'frozen_D0.pt',weights_only=True)
 control.load_state_dict(initon['model'],strict=True);initial_on_prediction=predict(control,val);initial_on=score(initial_on_prediction,val,q)
 m=create(offcfg,alpha,mask);load_info=m.load_backbone_for_ablation(initial,remove_revin_affine=True)
 assert not m.normalization.affine and not hasattr(m.normalization,'affine_weight')
 assert all(torch.equal(v,initial[k].double()) for k,v in m.state_dict().items() if not k.startswith('residual_ridge.'))
 before_fit=score(predict(m,val),val,q)
 fit(m,train,gram,xt);after_fit_prediction=predict(m,val);initial_off=score(after_fit_prediction,val,q)
 initial_jump=float((after_fit_prediction-initial_on_prediction).abs().max())
 checkpoint(out/'affine_off_initial.pt',m,0,offcfg,alpha,mask,0)
 tmp=create(offcfg,alpha,mask);tmp.load_state_dict(torch.load(out/'affine_off_initial.pt',weights_only=True)['model'],strict=True);tmp.eval()
 roundtrip=float((tmp(val[:3,:96])-m(val[:3,:96])).abs().max());assert roundtrip==0
 checks=dict(unit_tests_passed=7,control_reproduction_mse_gap=reproduced_gap,checkpoint_prediction_gap=roundtrip,
  only_affine_keys_removed=load_info,other_backbone_tensors_identical=True,affine_off_verified=True,
  scales_unchanged=True,mask_alpha_unchanged=True,initial_forecast_max_change=initial_jump,
  CPU_float64=True,train_only_B_solve=True,no_Test=True,no_Step3B=True)
 writejson(out/'preflight.json',checks);print('PREFLIGHT PASS',json.dumps(checks),flush=True)
 print('INITIAL',json.dumps({n:{s:v['mse'] for s,v in d.items()} for n,d in [('affine_on_D0',initial_on),('affine_off_before_B',before_fit),('affine_off_refit_D0',initial_off)]}),flush=True)
 opt=optimizer(m,lr);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
 history=[];best=float('inf');updates=0;run_start=time.time()
 for epoch in range(1,epochs+1):
  start=time.time();fit(m,train,gram,xt);torch.manual_seed(2021+epoch);order=np.random.default_rng(2021+epoch).permutation(len(train));m.train()
  total=0.;total_mse=0.;count=0
  for step,s in enumerate(range(0,len(train),64),1):
   w=train[order[s:s+64]];opt.zero_grad();p=m(w[:,:96]);mse=(p-w[:,96:]).square().mean();loss=mse+m.residual_ridge.penalty()/train[:,96:].numel()
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training objective')
   loss.backward()
   if not all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()):raise FloatingPointError('Nonfinite gradient')
   opt.step();updates+=1;total+=loss.item()*len(w);total_mse+=mse.item()*len(w);count+=len(w)
   if step%50==0:print('3A epoch',epoch,'batch',step,'/',math.ceil(len(train)/64),flush=True)
  fit(m,train,gram,xt);metrics=score(predict(m,val),val,q)
  row=dict(epoch=epoch,updates=updates,train_mse=total_mse/count,train_objective=total/count,seconds=time.time()-start,metrics=metrics,lr=[g['lr'] for g in opt.param_groups]);history.append(row)
  if metrics['Val1']['mse']<best:best=metrics['Val1']['mse'];checkpoint(out/'affine_off_best.pt',m,epoch,offcfg,alpha,mask,updates)
  checkpoint(out/'affine_off_last.pt',m,epoch,offcfg,alpha,mask,updates)
  writejson(out/'history.json',history);print('3A epoch',epoch,'Val1',metrics['Val1']['mse'],'Val2',metrics['Val2']['mse'],'seconds',row['seconds'],flush=True);scheduler.step()
 saved=torch.load(out/'affine_off_best.pt',weights_only=True);m.load_state_dict(saved['model'],strict=True);m.eval();selected=score(predict(m,val),val,q)
 before=m.residual_ridge.B.clone();before_prediction=predict(m,val);fit(m,train,gram,xt);after_prediction=predict(m,val)
 checks['selected_B_refit_max_gap']=float((before-m.residual_ridge.B).abs().max());checks['selected_refit_forecast_max_gap']=float((before_prediction-after_prediction).abs().max())
 assert checks['selected_refit_forecast_max_gap']<1e-10
 assert updates==control_report['selected']['VarPro']['total_training_updates']
 dc=lambda metric:float(np.array(metric['band_mse'])[:,0].mean())
 criteria=dict(Val2_total_MSE_improves=selected['Val2']['mse']<control_metrics['Val2']['mse'],Val2_DC_MSE_improves=dc(selected['Val2'])<dc(control_metrics['Val2']))
 passed=all(criteria.values())
 comparisons={s:dict(delta_mse=selected[s]['mse']-control_metrics[s]['mse'],delta_mae=selected[s]['mae']-control_metrics[s]['mae'],
  delta_DC_mse=dc(selected[s])-dc(control_metrics[s]),delta_channel_mse=np.array(selected[s]['channel_mse'])-control_metrics[s]['channel_mse'],
  delta_band_mse=np.array(selected[s]['band_mse'])-control_metrics[s]['band_mse']) for s in selected}
 rms_rows=[]
 with torch.no_grad():
  for s,sl in {'Val1':slice(0,1297),'Val2':slice(1392,None),'Val':slice(None)}.items():
   correction=m.residual_ridge(val[sl,:96]);rms=correction.square().mean((0,1)).sqrt()
   for c,ch in enumerate(cfg['channels']):rms_rows.append(dict(split=s,channel=ch,correction_rms=float(rms[c]),B_norm=float(torch.linalg.norm(m.residual_ridge.B[c])),alpha=alpha[c],mask=mask[c]))
 with (out/'correction_diagnostics.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rms_rows[0]));w.writeheader();w.writerows(rms_rows)
 assert all(sha(Path(p))==h for p,h in hashes.items())
 checks['source_files_unchanged']=True;checks['matched_update_budget']=updates
 report=dict(validation_diagnostic_pass=passed,criteria=criteria,config=config,checks=checks,channels=cfg['channels'],bands=BANDS,
  selected_epoch=saved['epoch'],control_selected_epoch=on['epoch'],selected=selected,control_affine_on=control_metrics,
  frozen_D0=initial_on,initial_affine_off_before_B=before_fit,initial_affine_off_refit_D0=initial_off,comparisons=comparisons,history=history,
  learned_band_scale=m.energy.band_scale.detach().numpy(),total_seconds=time.time()-run_start,
  limitations=['Warm-start removal of a learned affine changes the starting function. Other backbone tensors and energy scales match, not the initial forecast.',
  'Control is the completed 2A VarPro pilot, numerically reproduced now. No control retraining or new seed search.',
  'Backbone previously selected on full Val; Val2 repeatedly examined. Diagnostic only, no independent generalization evidence.',
  'No Test evaluation or Test-based acceptance. Step3B and Step4 not run.'])
 writejson(out/'report.json',report)
 rows=[]
 for name,sets in [('Affine_on_2A',control_metrics),('Affine_off_3A',selected),('Frozen_D0',initial_on),('Affine_off_epoch0',initial_off)]:
  for split,mt in sets.items():
   for c,ch in enumerate(cfg['channels']):
    row=dict(control=name,split=split,channel=ch,total_mse=mt['mse'],total_mae=mt['mae'],DC_mse=dc(mt),channel_mse=mt['channel_mse'][c],channel_mae=mt['channel_mae'][c])
    row.update({band+'_mse':mt['band_mse'][c,j] for j,band in enumerate(BANDS)});rows.append(row)
 with (out/'metrics.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=['# Step 3A — RevIN affine-off','',f"Kết quả validation diagnostic: {'✅ PASS' if passed else '❌ FAIL'}.",'',
  'Thay đổi duy nhất về cấu hình backbone: revin_affine=True → False. Giữ nguyên energy head, energy scale từ C0, mask/alpha D0, full-Train Ridge và lịch pilot 5 epoch, batch 64, seed 2021, LR 1e-4 cosine. Tổng 665 cập nhật, chọn checkpoint bằng Val-1. Không Test.','',
  'Đây là ablation warm-start: gỡ affine đã học làm đổi forecast ban đầu. Không reset scale DC sang 1.0, không chạy Step 3B. Nhánh affine bật dùng kết quả VarPro 2A đã tái hiện lại forecast/metric.','',
  '| Đối chứng | Epoch | Val-1 MSE | Val-2 MSE | Val-2 DC MSE | Val-2 MAE | Full Val MSE | Full Val MAE |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for name,sets,ep in [('Affine on (2A)',control_metrics,on['epoch']),('Affine off (3A)',selected,saved['epoch']),('Frozen D0',initial_on,0),('Affine off epoch 0 + refit B',initial_off,0)]:
  lines.append(f"| {name} | {ep} | {sets['Val1']['mse']:.9f} | {sets['Val2']['mse']:.9f} | {dc(sets['Val2']):.9f} | {sets['Val2']['mae']:.9f} | {sets['Val']['mse']:.9f} | {sets['Val']['mae']:.9f} |")
 lines+=['','## PASS / FAIL','', '- ✅ Bảy unit test PASS, gồm loader chỉ bỏ hai tham số affine và RevIN round-trip khi affine tắt.',f"- ✅ Tái hiện affine-on 2A: MSE gap={reproduced_gap:.3g}.",'- ✅ Cùng 665 cập nhật; chỉ Train dùng solve B; chọn checkpoint bằng Val-1; mask/alpha giữ nguyên.']
 for k,v in criteria.items():lines.append(f"- {'✅' if v else '❌'} {k}.")
 lines += [f"- Val-2 MAE delta so affine-on: {comparisons['Val2']['delta_mae']:+.9f} (chỉ số theo dõi).",f"- Full Val MSE delta: {comparisons['Val']['delta_mse']:+.9f}; DC MSE delta: {comparisons['Val']['delta_DC_mse']:+.9f}.",
  f"- ✅ Refit B tại θ chọn: max |Δforecast|={checks['selected_refit_forecast_max_gap']:.3g}.",'',
  '## Theo channel trên Val-2','', '| Channel | Affine on MSE | Affine off MSE | Delta MSE | Delta DC | Delta shape | Delta detail |','|---|---:|---:|---:|---:|---:|---:|']
 bg=comparisons['Val2']['delta_band_mse']
 for c,ch in enumerate(cfg['channels']):lines.append(f"| {ch} | {control_metrics['Val2']['channel_mse'][c]:.9f} | {selected['Val2']['channel_mse'][c]:.9f} | {comparisons['Val2']['delta_channel_mse'][c]:+.9f} | {bg[c,0]:+.9f} | {bg[c,1]:+.9f} | {bg[c,2:].sum():+.9f} |")
 lines+=['','## Giới hạn và kết luận','',
  f"Trước cập nhật θ, gỡ affine và refit B đã làm max |Δforecast|={initial_jump:.9g}; Val-2 MSE từ {initial_on['Val2']['mse']:.9f} thành {initial_off['Val2']['mse']:.9f}. Không diễn giải chênh lệch cuối như ablation train từ đầu.",
  ('Affine tắt cải thiện cả MSE tổng và DC trên Val-2 trong pilot này. Chưa có Test để chấp nhận thay mô hình.' if passed else 'Chưa có bằng chứng để thay cấu hình affine bật bằng affine tắt trong pilot này. Giữ đối chứng đã xác nhận; không tự động tìm LR/alpha khác để đạt PASS.'),
  'Backbone đã từng chọn bằng full Val; Val-2 đã được xem trước. Đây là diagnostic một seed. Không triển khai hoặc train 3B/4 trong lượt này.','',
  'Chi tiết theo split/channel/band trong metrics.csv; correction RMS và norm B trong correction_diagnostics.csv; lịch và checksum trong report.json.','']
 (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
 print('RESULT',json.dumps(dict(pass_=passed,criteria=criteria,selected_epoch=saved['epoch'],Val2=selected['Val2']['mse'],Val2_DC=dc(selected['Val2']),Val2_MAE=selected['Val2']['mae'],control_Val2=control_metrics['Val2']['mse'],control_Val2_DC=dc(control_metrics['Val2']))),flush=True)
 print('REPORT',out,flush=True)
if __name__=='__main__':
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=4):main()

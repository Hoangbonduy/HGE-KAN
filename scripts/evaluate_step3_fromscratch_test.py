"""Evaluate Test once, only after 3A/3B are complete and choices locked on Val."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import sys,json,csv
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from train_step3_fromscratch import make,batches,cpu_state,save_report,BANDS
from utils.directml import acquire_directml_device
from channel_selection_step1c import sha,writejson

def main():
 torch.set_num_threads(2);device,adapter=acquire_directml_device(0);torch.ones(1,device=device,requires_grad=True).sum().backward()
 out=ROOT/'results/step3_fromscratch_pure_ebm';path=out/'report.json';d=json.loads(path.read_text())
 if d.get('test'):raise RuntimeError('Test already evaluated; refusing repeated evaluation')
 assert 'winner_by_FullVal' in d and '3B_locked_affine_dc1.0' in d['runs']
 ck=next((ROOT/'checkpoints').glob('*fromscratch*'));cfg=json.loads((ck/'config.json').read_text())
 mapping={k:Path(r.get('checkpoint',str(ck/'checkpoint.pth'))) for k,r in d['runs'].items()}
 locks={k:dict(checkpoint=str(v),sha256=sha(v),best_epoch=d['runs'][k]['best_epoch'],revin_affine=d['runs'][k]['revin_affine'],init_dc_scale=d['runs'][k]['init_dc_scale']) for k,v in mapping.items()}
 manifest=dict(winner_by_FullVal=d['winner_by_FullVal'],locked_affine_for_3B=d['locked_affine_for_3B'],checkpoints=locks,
  selection='All epochs, affine and DC scale chosen using Full Val only, before Test numeric read.',authorization='User explicitly requested Test MSE/MAE for from-scratch training.')
 writejson(out/'locked_before_test.json',manifest)
 # First numerical Test access in this clean 3A/3B experiment.
 frame=pd.read_csv(ROOT/'dataset/ETTh2.csv',nrows=14400);raw=frame.iloc[:,1:].to_numpy(dtype=np.float64)
 scaler=json.loads((out/'scaler.json').read_text());values=((raw[11424:14400]-np.array(scaler['mean']))/np.array(scaler['scale'])).astype(np.float32)
 windows=np.lib.stride_tricks.sliding_window_view(values,192,axis=0).transpose(0,2,1);assert len(windows)==2785
 scores={};summary=[];detail=[]
 for name,lock in locks.items():
  m=make(cfg,lock['revin_affine'],lock['init_dc_scale']);m.load_state_dict(torch.load(mapping[name],map_location='cpu',weights_only=True),strict=True);m.to(device).eval()
  assert m.residual_ridge is None
  residual=[];gpu_squared=gpu_abs=0.;n=0
  with torch.no_grad():
   for x,y in batches(windows,device):
    pred=m(x);err=pred-y;gpu_squared+=err.square().sum().cpu().item();gpu_abs+=err.abs().sum().cpu().item();n+=y.numel()
    residual.append(y.cpu().numpy().astype(np.float64)-pred.cpu().numpy().astype(np.float64))
  r=np.concatenate(residual);q=m.wavelet.matrix.cpu().numpy().astype(np.float64);spec=r.transpose(0,2,1)@q.T;a=spec[...,:6];dc=a.mean(-1,keepdims=True)
  arrays=[np.square(dc)*6,np.square(a-dc)]+[np.square(b) for b in np.split(spec[...,6:],[6,18,42],-1)]
  band=np.stack([v.sum((0,2)) for v in arrays],-1)/(len(r)*96);cm=np.square(r).mean((0,1));ca=np.abs(r).mean((0,1));assert np.max(abs(band.sum(-1)-cm))<1e-7
  score=dict(mse=float(cm.mean()),mae=float(ca.mean()),DC_mse=float(band[:,0].mean()),channel_mse=cm,channel_mae=ca,band_mse=band,windows=len(r),elements=r.size,historical_float32_mse=gpu_squared/n,historical_float32_mae=gpu_abs/n)
  scores[name]=score;summary.append(dict(control=name,epoch=lock['best_epoch'],mse=score['mse'],mae=score['mae'],DC_mse=score['DC_mse']))
  for c,ch in enumerate(d['channels']):
   row=dict(control=name,split='Test',channel=ch,epoch=lock['best_epoch'],total_mse=score['mse'],total_mae=score['mae'],DC_mse=score['DC_mse'],channel_mse=cm[c],channel_mae=ca[c]);row.update({b+'_mse':band[c,j] for j,b in enumerate(BANDS)});detail.append(row)
  print('TEST',name,json.dumps({k:score[k] for k in ['mse','mae','DC_mse']}),flush=True)
 assert all(sha(mapping[k])==v['sha256'] for k,v in locks.items())
 d['test']=scores;d['locked_before_test']=manifest
 base=scores['C0_affine_on_dc0.1'];a=scores['3A_affine_off_dc0.1'];b=scores['3B_locked_affine_dc1.0'];anchor=a if not d['locked_affine_for_3B'] else base
 d['test_acceptance']=dict(Step3A=dict(Test_MSE_improves=a['mse']<base['mse'],Test_MAE_not_worse=a['mae']<=base['mae']),Step3B=dict(Test_MSE_improves=b['mse']<anchor['mse'],Test_MAE_not_worse=b['mae']<=anchor['mae']))
 d['checks']['no_Test_during_training_or_selection']=True;d['checks']['no_Test']=False;d['checks']['Test_authorized_after_lock']=True
 d['checks']['test_evaluator_sha256']=sha(Path(__file__))
 save_report(out,d)
 with (out/'metrics.csv').open('a',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(detail[0]));w.writerows(detail)
 with (out/'test_metrics.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 md=(out/'report.md').read_text(encoding='utf-8').replace('Không Test.','Test chỉ được mở sau khi khóa các lựa chọn bằng validation.').replace('Chưa gắn lại D0/2B, chưa có Test mới, chưa xác nhận đa seed.','Chưa gắn lại D0/2B; Test được chấm sau khi khóa; chưa xác nhận đa seed.')
 md+='\n## Test sau khi khóa cấu hình\n\n| Nhánh | Epoch chọn bằng Val | Test MSE | Test MAE | Test DC MSE |\n|---|---:|---:|---:|---:|\n'
 for v in summary:md+=f"| {v['control']} | {v['epoch']} | {v['mse']:.9f} | {v['mae']:.9f} | {v['DC_mse']:.9f} |\n"
 md+='\nWinner và affine được khóa trong locked_before_test.json trước khi đọc Test. Không chọn lại bằng kết quả bảng này.\n\n'
 for step,criteria in d['test_acceptance'].items():
  for key,value in criteria.items():md+=f"- {'✅' if value else '❌'} {step}: {key}.\n"
 (out/'report.md').write_text(md,encoding='utf-8');print('REPORT',out,flush=True)
if __name__=='__main__':
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=2):main()

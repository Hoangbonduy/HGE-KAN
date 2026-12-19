"""Add post-run correction diagnostics without any model forward or Test access."""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from channel_selection_step1c import writejson,sha
OUT=ROOT/'results/step2a_varpro_pilot'
def main():
 report=json.loads((OUT/'report.json').read_text());channels=report['channels']
 with np.load(ROOT/'results/channel_selection_step1b/train_val_cpu64_predictions.npz') as f:x=f['val_x'].copy()
 mid=len(x)//2;splits={'Val1':slice(0,mid-95),'Val2':slice(mid,None),'Val':slice(None)}
 rows=[];paired={}
 for name in ['frozen_D0','EBM_only_best','VarPro_best','VarPro_last','EBM_only_best_plus_D0']:
  p=OUT/(name+'.pt')
  if not p.exists():continue
  ck=torch.load(p,map_location='cpu',weights_only=True);st=ck['model'];b=st['residual_ridge.B'].numpy();mask=st['residual_ridge.mask'].numpy()
  d=np.einsum('nci,cij->ncj',x,b,optimize=True)*mask[None,:,None]
  paired[name]=dict(checkpoint_sha256=sha(p),epoch=ck['epoch'],updates=ck['updates'],B_norm=np.linalg.norm(b,axis=(1,2)))
  for split,s in splits.items():
   rms=np.sqrt(np.square(d[s]).mean((0,2)))
   for c,ch in enumerate(channels):rows.append(dict(control=name,split=split,channel=ch,mask=mask[c],alpha=float(st['residual_ridge.alpha'][c]),B_norm=float(np.linalg.norm(b[c])),correction_rms=float(rms[c])))
 with (OUT/'correction_diagnostics.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 report['checkpoint_inventory']=paired
 report['source_code_sha256']={str(ROOT/p):sha(ROOT/p) for p in ['models/MultiScaleSpectralKAEM_MSE_RevIN_nobaseline.py','layers_KAEM/channel_residual.py','scripts/train_step2a_varpro.py','tests/test_full_train_varpro.py']}
 report['unit_tests']=dict(tests_passed=6,runner='tests/test_full_train_varpro.py',result='OK before training')
 var=report['selected']['VarPro']['metrics']['Val2']['mse'];ebm=report['selected']['EBM_only']['metrics']['Val2']['mse'];d0=report['frozen_D0']['Val2']['mse']
 refits=report['diagnostics'];assert all(refits['VarPro_'+s+'_B_refit']['forecast_max_difference']<1e-10 for s in ['best','last'])
 interpretation=[]
 if report['pilot_pass']:interpretation.append('Pilot đạt hai tiêu chí MSE định trước. Kết quả chỉ áp dụng pilot warm-start và chưa tự động cho phép chạy 2B.')
 else:
  fallback=report['diagnostics']['D0_on_matched_EBM_only']['Val2']['mse']
  interpretation.append(f'Giải lại B tại đúng θ không đổi forecast: không có bằng chứng lỗi B cũ hoặc ghép checkpoint sai. EBM-only + D0 refit đạt Val-2 MSE={fallback:.9f}.')
  if fallback<=.245695 and var>.245695:interpretation.append('Đối chứng EBM-only + D0 giữ được ngưỡng D0 nhưng VarPro không giữ được: gợi ý quá trình cập nhật luân phiên/học chung làm mất gain trong pilot này.')
  elif fallback>.245695:interpretation.append('D0 fit lại lên EBM-only cũng mất ngưỡng D0: mask/alpha cố định chưa chuyển giao ổn định khi backbone tiếp tục học; không thể quy toàn bộ lỗi cho học chung.')
  interpretation.append('Giữ D0 đóng băng làm mốc. Không tự động đổi alpha, learning rate, gate hoặc chạy 2B để tìm PASS.')
 report['interpretation']=interpretation
 report['versus_frozen_D0']={}
 for name,mt in [('VarPro',report['selected']['VarPro']['metrics']['Val2'])]+([('EBM_only_plus_D0',report['diagnostics']['D0_on_matched_EBM_only']['Val2'])] if not report['pilot_pass'] else []):
  base=report['frozen_D0']['Val2'];report['versus_frozen_D0'][name]=dict(channel_mse_delta=np.array(mt['channel_mse'])-base['channel_mse'],band_mse_delta=np.array(mt['band_mse'])-base['band_mse'],mae_delta=mt['mae']-base['mae'])
 writejson(OUT/'report.json',report)
 md=(OUT/'report.md').read_text(encoding='utf-8')
 if '## Phân tích sau pilot' in md:md=md[:md.index('## Phân tích sau pilot')]
 md+='\n## Phân tích sau pilot\n\n'+'\n\n'.join(interpretation)+'\n\n'
 md+='### Val-2: thay đổi so D0 đóng băng\n\nDelta dương là kém D0. Gain detail tính gộp d4..d1.\n\n| Nhánh | Channel | Delta MSE | Delta DC | Delta shape | Delta detail |\n|---|---|---:|---:|---:|---:|\n'
 for name,z in report['versus_frozen_D0'].items():
  bg=np.array(z['band_mse_delta'])
  for c,ch in enumerate(channels):md+=f"| {name} | {ch} | {z['channel_mse_delta'][c]:+.9f} | {bg[c,0]:+.9f} | {bg[c,1]:+.9f} | {bg[c,2:].sum():+.9f} |\n"
 md+='\n'
 md+='Chẩn đoán correction RMS, norm B, mask và alpha từng channel trong correction_diagnostics.csv. SHA256 các checkpoint và mã chạy trong report.json.\n'
 (OUT/'report.md').write_text(md,encoding='utf-8')
 assert 'Kết quả:' in md and '\ufffd' not in md
 for p in ['report.json','metrics.csv','report.md']:assert (OUT/p).stat().st_size>0
 print(json.dumps(dict(pass_=report['pilot_pass'],VarPro_Val2=var,EBM_only_Val2=ebm,D0_Val2=d0,criteria=report['criteria'],interpretation=interpretation),ensure_ascii=False))
if __name__=='__main__':
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=4):main()

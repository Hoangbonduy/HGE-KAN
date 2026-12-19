"""Audit saved from-scratch runs and summarize locked Test results; no forward."""
import json,csv,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from channel_selection_step1c import writejson,sha

def main():
 out=ROOT/'results/step3_fromscratch_pure_ebm';f=out/'report.json';d=json.loads(f.read_text())
 a=out/'3A_affine_off_dc0.1';b=out/'3B_locked_affine_dc1.0'
 init_a=torch.load(a/'random_initial.pth',map_location='cpu',weights_only=True);init_b=torch.load(b/'random_initial.pth',map_location='cpu',weights_only=True)
 assert not any(k.startswith('residual_ridge.') for k in init_a)
 assert all(torch.equal(v,init_b[k]) for k,v in init_a.items() if k!='energy.log_scale')
 assert torch.equal(init_a['energy.log_scale'][...,1:],init_b['energy.log_scale'][...,1:])
 hist_a=json.loads((a/'history.json').read_text());hist_b=json.loads((b/'history.json').read_text())
 warmup_gap=max(abs(hist_a[i]['evaluation']['metrics']['Val']['mse']-hist_b[i]['evaluation']['metrics']['Val']['mse']) for i in [1,2,3]);assert warmup_gap<1e-7
 for name in ['3A_affine_off_dc0.1','3B_locked_affine_dc1.0']:
  p=out/name/'config.json';cfg=json.loads(p.read_text());cfg['reference_C0_initial_scale_label']=cfg['initial_scale'];cfg['initial_scale']=f"shared_band_1_residual_{cfg['init_dc_scale']:g}"
  cfg['initial_band_scale']=torch.load(out/name/'random_initial.pth',map_location='cpu',weights_only=True)['energy.log_scale'].exp().tolist();writejson(p,cfg)
 manifest=d['locked_before_test']['checkpoints'];assert all(sha(Path(v['checkpoint']))==v['sha256'] for v in manifest.values())
 with (out/'metrics.csv').open(encoding='utf-8',newline='') as g:rows=list(csv.DictReader(g))
 assert len(rows)==84
 for row in rows:assert abs(sum(float(row[k+'_mse']) for k in d['bands'])-float(row['channel_mse']))<1e-7
 d['checks']['3A_3B_initial_state_diff_only_DC_scale']=True;d['checks']['warmup_FullVal_MSE_max_gap']=warmup_gap;d['checks']['metrics_csv_rows_checked']=len(rows)
 d['checks']['Test_C0_reproduction_mse_gap']=abs(d['test']['C0_affine_on_dc0.1']['mse']-.285378091)
 assert d['checks']['Test_C0_reproduction_mse_gap']<1e-6
 d['interpretation_vi']=[
 '3A thuần từ đầu chỉ giảm nhẹ Full Val MSE và DC MSE; không tái hiện độ lớn gain warm-start.',
 '3A: Test MSE, Test MAE và Test DC MSE đều kém C0 trong seed 2021 này. Chưa chấp nhận affine-off thay C0; chưa xác nhận giả thuyết affine dùng chung gây hại mạnh cho DC ngoài validation.',
 '3B: scale 1.0 kém scale 0.1 trên Full Val và DC. Test MSE thấp hơn 3A nhưng MAE không giảm, đồng thời cả MSE/MAE vẫn kém C0. Không đổi winner dựa trên Test.',
 'Giữ C0 affine bật, scale DC khởi tạo 0.1 làm mốc EBM chất lượng đã xác nhận. Nhánh được chọn bằng validation vẫn ghi là 3A trong manifest; không viết lại lịch sử lựa chọn sau Test.',
 'Kết quả một seed; Test chỉ được mở sau khi khóa 3A/3B. Chưa gắn D0/2B, chưa thêm alpha, mask, regularizer hoặc lịch train mới.']
 writejson(f,d)
 text=(out/'report.md').read_text(encoding='utf-8').replace('cùng backend DirectML float32; chỉ Train/Val.','cùng backend DirectML float32; chỉ Train/Val trong train và chọn checkpoint.')
 text+='\n## Kết luận sau Test\n\n'+'\n\n'.join(d['interpretation_vi'])+'\n'
 (out/'report.md').write_text(text,encoding='utf-8');assert '\ufffd' not in text and '✅' in text and '❌' in text
 print('AUDIT PASS',json.dumps(dict(warmup_gap=warmup_gap,csv_rows=len(rows),test_acceptance=d['test_acceptance'])),flush=True)
 print('TEST CHANNELS',json.dumps({k:{ch:v['channel_mse'][i] for i,ch in enumerate(d['channels']) if ch in ['LUFL','OT']} for k,v in d['test'].items()}),flush=True)
if __name__=='__main__':main()

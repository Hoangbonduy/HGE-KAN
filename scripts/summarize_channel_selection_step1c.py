"""Add independent six-band closure, conclusions and Step2A proposal; no forward."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import csv,json,sys,runpy
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from channel_selection_step1c import transform,gated,components,sha,writejson,load
from layers_KAEM.wavelet import OrthonormalDWT
OUT=ROOT/'results/channel_selection_step1c';SRC=ROOT/'results/channel_selection_step1b'
BANDS=['a4_dc','a4_shape','d4','d3','d2','d1']
def energy6(s):
 a=s[...,:6];dc=a.mean(-1,keepdims=True)
 return np.stack([(np.square(dc)*6).sum((0,2)),np.square(a-dc).sum((0,2))]+[np.square(v).sum((0,2)) for v in np.split(s[...,6:],[6,18,42],axis=-1)],-1)/(len(s)*96)
def main():
 d=load(OUT/'report.json');old=load(SRC/'report.json');C=d['controls'];ch=d['channels'];rows=[]
 with np.load(SRC/'train_val_cpu64_predictions.npz') as f:x=f['val_x'].copy();r=f['val_r'].copy()
 with np.load(OUT/'fixed_selection_weights.npz') as f:b=f['B'].copy()
 ck=Path(next(k for k in old['source_hashes'] if k.endswith('checkpoint.pth')))
 state=torch.load(ck,map_location='cpu',weights_only=True);q=state['wavelet.matrix'].double().numpy();del state
 correction=np.einsum('nci,cij->ncj',x,b,optimize=True);ds=transform(correction,q)
 splits={'Val1':slice(0,len(x)//2-95),'Val2':slice(len(x)//2,None),'Val':slice(None)}
 maxclosure=0.
 for n,v in C.items():
  g=np.array(v['gate'])
  for split,s in splits.items():
   corr=correction[s]*g[None,:,0,None] if n in ('D0','D1') else gated(ds[s],g)@q
   before=energy6(transform(r[s],q));after=energy6(transform(r[s]-corr,q));gain=before-after
   v['metrics'][split]['six_band_gain']=gain
   maxclosure=max(maxclosure,float(np.max(abs(gain.sum(-1)-v['metrics'][split]['channel_gain']))))
   for c,xch in enumerate(ch):
    for j,band in enumerate(BANDS):rows.append(dict(control=n,split=split,channel=xch,band=band,mse_before=before[c,j],mse_after=after[c,j],gain=gain[c,j],contribution_overall=gain[c,j]/7))
 assert maxclosure<1e-7
 with np.load(SRC/'B_Val1_C8_weights.npz') as f:b8=f['B'].copy();g8=f['gate'].copy()
 corr8=np.einsum('nci,cij->ncj',x,b8,optimize=True)*g8[None,:,None]
 for split,sl in splits.items():
  before=energy6(transform(r[sl],q));after=energy6(transform(r[sl]-corr8[sl],q));gain=before-after
  d['band_verification']['C8'][split]['six_band_gain']=gain
  d['band_verification']['C8'][split]['positive_detail_channels_by_band']={band:int(np.sum(gain[g8>0,j]>0)) for j,band in enumerate(BANDS) if j>=2}
  d['band_verification']['Mask4_Alpha3'][split]['six_band_gain']=C['D0']['metrics'][split]['six_band_gain']
  for c,xch in enumerate(ch):
   for j,band in enumerate(BANDS):rows.append(dict(control='C8_B_reference',split=split,channel=xch,band=band,mse_before=before[c,j],mse_after=after[c,j],gain=gain[c,j],contribution_overall=gain[c,j]/7))
 with (OUT/'band_metrics.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 d['checks']['six_band_gain_closure_max_error']=maxclosure
 # Algebraic contribution of hybrid interventions on each split, recorded for all channels.
 d['hybrid_explanation']={}
 for split in splits:
  m=np.array(C['D0']['metrics'][split]['channel_mse'])
  d['hybrid_explanation'][split]={f'D0_vs_{n}':np.array(old['protocols']['B_Val1'][n]['metrics'][split]['channel_mse'])-m for n in ['C0','C3','C4','C8']}
  gains=np.array(C['D0']['metrics'][split]['channel_gain'])
  d['hybrid_explanation'][split]['LUFL_fraction_total_gain']=float(gains[4]/gains.sum())
  d['hybrid_explanation'][split]['OT_fraction_total_gain']=float(gains[6]/gains.sum())
 # Per-group temporal gate variation, local oracle strictly descriptive.
 rows=[];variation={}
 for n,blocks in d['stability'].items():
  local=np.array([v['local_oracle_gate_diagnostic_only'] for v in blocks]);fixed=np.array(C[n]['gate'])
  variation[n]=dict(local_gate_range=local.max(0)-local.min(0),local_gate_std=local.std(0),local_minus_fixed_rms=np.sqrt(np.square(local-fixed).mean(0)))
  for k,v in enumerate(blocks):
   for c,xch in enumerate(ch):
    for j,group in enumerate(d['groups']):rows.append(dict(control=n,segment=k+1,channel=xch,group=group,start=v['start'],end=v['end'],fixed_gate=fixed[c,j],local_oracle_gate_diagnostic_only=local[k,c,j],fixed_gain=v['metrics']['group_gain'][c][j]))
 d['gate_temporal_variation']=variation
 with (OUT/'gate_stability.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 # Conclusions avoid post-hoc pruning: keep D0 as pre-existing diagnostic anchor.
 v2=lambda n:C[n]['metrics']['Val2']['mse'];roll=lambda n:d['rolling_origin'][n]['pooled_val2_mse']
 z=d['C4_drift']
 if 'quantized_history_explained_fraction' in z:z['quantized_history_drift_response_ratio']=z.pop('quantized_history_explained_fraction')
 z['rounding_control_caveat']='NumPy float32 centering is a sensitivity perturbation, not an exact replay of historical torch.mean reduction or old backbone residuals. A drift response above 100% is overshoot, not an explained causal fraction.'
 bestsolver=max(abs(v['svd_mse']-v['eigh_mse']) for v in z['solvers'])
 details=[]
 for n in C:
  gains=np.array(C[n]['metrics']['Val2']['channel_gain']);details.append((n,gains.tolist(),roll(n)))
 print('CHANNELS/ROLLING',json.dumps(details),flush=True)
 print('BAND VERIFICATION',json.dumps(d['band_verification'],default=lambda x:x.tolist()),flush=True)
 print('DRIFT SUMMARY',json.dumps({k:v for k,v in z.items() if k!='solvers'}),flush=True)
 print('D0 STABILITY',json.dumps([b['metrics']['channel_gain'] for b in d['stability']['D0']]),flush=True)
 d['conclusion_markdown']=[
  '- Xác minh C8 trên Val-2: tổng detail d4..d1 dương 5/5 channel bật (không phải mọi band riêng đều dương: LUFL d3 gain = −0,000018231), shape âm 4/5, HULL bị hại chủ yếu ở DC và HUFL ở shape. Trên full Val, shape chỉ âm 3/5; trên Val-1 chỉ âm 2/5. D0 Val-2 có detail dương 5/5 nhưng shape chỉ âm ở MULL (1/5), nên không có cơ sở loại shape đồng loạt.',
  '- D0: OT dương cả bốn đoạn; LUFL đổi dấu (Q1 âm), MULL/LULL đổi dấu; MUFL âm cả bốn đoạn. Gate D2 thay đổi mạnh theo đoạn ở DC/shape của MULL/LULL; không xem các local gate này là dự báo triển khai.',
  f"- D0 là phát hiện đáng giữ: Val-2 MSE={v2('D0'):.9f}, cải thiện so C0 là {C['D0']['metrics']['Val2']['gain']:.9f}. Lợi ích đến từ kết hợp mask loại HUFL/HULL với alpha Val-1, không phải thêm tìm kiếm alpha OOF.",
  f"- LUFL đóng góp {d['hybrid_explanation']['Val2']['LUFL_fraction_total_gain']:.2%} gain tổng D0 trên Val-2; OT đóng góp {d['hybrid_explanation']['Val2']['OT_fraction_total_gain']:.2%}. Phải đọc cùng can thiệp loại LUFL/OT và dấu gain bốn đoạn; không gọi gain LUFL là ổn định chỉ vì lớn.",
  f"- D1 giảm Val-2 MSE thêm {v2('D0')-v2('D1'):.9f} so D0. D2/D3 lần lượt giảm {v2('D0')-v2('D2'):.9f} / {v2('D0')-v2('D3'):.9f}. D2 tốt hơn trên selector Val-1 nhưng không hơn D1 trên Val-2. Chưa có bằng chứng đủ mạnh để dùng band-wise gate thay D0 làm đối chứng chính.",
  f"- Rolling-origin pooled Val-2: D0={roll('D0'):.9f}, D1={roll('D1'):.9f}, D2={roll('D2'):.9f}, D3={roll('D3'):.9f}. Đây là phép thử gate thích nghi dùng quá khứ, không phải kết quả của gate cố định Val-1.",
  '- D4 và D5 đều kém D0: chỉ giữ detail hoặc chỉ giữ DC bỏ mất phần correction có ích. Detail dương không có nghĩa nên loại toàn bộ coarse correction.',
  f"- C4: chênh lệch lớn nhất giữa SVD và eigensolver trên MSE channel là {bestsolver:.3g}. Đọc bảng precision để phân biệt nhạy đầu vào do alpha nhỏ với lỗi eigensolver; phần prediction float32 cũ không thể kiểm chứng hoàn toàn từ cache hiện có.",
  '- Đề xuất Step 2A: dùng D0 làm anchor Full-Train Variable Projection, fixed mask=[0,0,1,1,1,1,1], fixed alpha=[3162.277660,10000,1000000,10000,1000,100000,0.316227766]. Gate=1 cho channel bật; chưa đưa band-wise gate vào production. D1 với gate cố định Val-1 có thể làm đối chứng phụ, không chọn lại bằng Val-2.',
  '- Step 2A phải fit B*(θ) trên toàn bộ Train cho residual Y−fθ(X), không thay bằng Ridge từng minibatch. Giữ Train StandardScaler, X centered theo history, không intercept, không nhân RevIN scale lần hai. Với SSE không chuẩn hóa, B*=solve(XᵀX+αI,XᵀR); nếu loss chia N×H phải chia hệ số penalty tương ứng để giữ cùng alpha.',
  '- Khởi tạo từ checkpoint hiện có để có đối chứng kiểm soát; chạy EBM-only cùng khởi tạo và ngân sách cập nhật khi Step 2A được cho phép. Chọn checkpoint bằng Val-1 với quy tắc định trước; xem Val-2 một lần sau khi khóa cấu hình và vẫn ghi rõ validation đã tham gia chọn backbone.',
  '- Chỉ đủ bằng chứng để đề xuất một thí nghiệm Step 2A chẩn đoán; chưa đủ bằng chứng để khẳng định lợi ích holdout hoặc thay kiến trúc production. Chưa triển khai và chưa train Step 2A.'
 ]
 proposal=dict(status='PROPOSED_ONLY_NOT_IMPLEMENTED_OR_TRAINED',anchor='D0',initialization='Existing frozen-backbone checkpoint as initialization; matched EBM-only control',
  fixed_mask=d['selection']['mask'],fixed_alpha=d['selection']['alpha_finite'],fixed_channel_gate=[1.]*7,
  features='Train StandardScaler; history-centered X; no intercept; correction in standardized units; no second RevIN scale',
  full_train_variable_projection='B_c(theta)=solve(X_c.T X_c+alpha_c I, X_c.T (Y_c-f_theta(X)_c)) for every enabled channel using ALL Train windows',
  objective='sum_enabled ||R_c-X_c B_c||^2 + alpha_c ||B_c||^2, plus ||R_c||^2 for disabled channels; divide entire objective by N*H*C if normalized',
  alpha_normalization='alpha matches unnormalized Ridge SSE. Normalize penalty by same N*H*C as residual SSE, never change alpha with minibatch size',
  gradients='Differentiate the exact full-Train projected objective; do not detach or substitute per-minibatch Ridge without an explicit mathematical justification',
  checkpoint_selection='Predetermined Val1 criterion; Val2 diagnostic only after config frozen; no Test',
  optional_control='D1 frozen gate from Val1; if using projected objective with g<1, derive matching inner optimum before implementation; do not silently reuse ordinary Ridge as exact minimizer',
  architecture_changes=False,training_started=False)
 # Important: continuous gates require matching inner objective; D0 unambiguous exact projection.
 writejson(OUT/'step2a_proposal.json',proposal)
 d['step2a_proposal']=proposal
 d['checks']['input_hashes_unchanged']=all(sha(Path(p))==h for p,h in d['source_hashes'].items())
 assert d['checks']['input_hashes_unchanged']
 writejson(OUT/'report.json',d)
 runpy.run_path(str(ROOT/'scripts/render_channel_selection_step1c.py'),run_name='__main__')
 # Validate the final artifact, not only intermediate calculations.
 text=(OUT/'report.md').read_text(encoding='utf-8');assert 'Bước 1C' in text and '\ufffd' not in text and '✅' in text
 with (OUT/'metrics.csv').open(encoding='utf-8',newline='') as f:metrics=list(csv.DictReader(f))
 assert len(metrics)==126
 for row in metrics:assert abs(float(row['baseline_mse'])-float(row['mse'])-float(row['gain']))<1e-12
 assert all(np.all((np.array(v['gate'])>=0)&(np.array(v['gate'])<=1)) for v in C.values())
 assert v2('D1')<=v2('D0') # measured regression, not a universal guarantee
 print('FINAL CHECKS PASS',len(metrics),len(rows),maxclosure,flush=True)
if __name__=='__main__':
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=4):main()

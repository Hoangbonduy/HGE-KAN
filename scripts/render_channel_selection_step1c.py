"""Render Step 1C Vietnamese report from measured JSON, UTF-8."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/channel_selection_step1c'
def main():
 d=json.loads((OUT/'report.json').read_text(encoding='utf-8'));C=d['controls'];ch=d['channels'];groups=d['groups']
 lines=['# Bước 1C — Hybrid selection và band-wise gating','',
 'Chỉ dùng cache Train/Val hiện có, CPU float64 cho Ridge, gate và metric. Không forward hoặc train backbone; không mở dữ liệu Test; không sửa kiến trúc production.',
 '', '## Phạm vi và giao thức', '',
 '- B giữ nguyên mask C4 từ Train-OOF và alpha hữu hạn riêng từng channel của C3 được chọn trên Val-1. B được fit bằng toàn bộ Train.',
 '- Val-1: 1.297 cửa sổ; bỏ 95 cửa sổ giao target; Val-2: 1.393 cửa sổ. Gate D1–D3 chỉ fit trên Val-1; eta=0,1 được định trước.',
 '- D0–D5 giữ cùng B, mask, alpha. D1 có một gate/channel; D2 có ba gate/channel; D3 như D2 với regularization; D4 chỉ detail; D5 chỉ DC.',
 '- D3 dùng lambda_b = 0,1 × trung bình năng lượng correction CHƯA nhân mask trên cả 7 channel, riêng từng nhóm DC/shape/detail. Gate cuối nhân mask D0. Mẫu số bằng 0 trả gate 0.',
 '- Backbone từng được chọn trên full Val; Val-2 đã được xem nhiều lần. Giả thuyết band xuất phát từ Step 1B có xem Val-2. Đây là diagnostic có tái sử dụng validation, chưa phải kết quả holdout độc lập.',
 '- Không chọn eta bằng Val-2; không tìm thêm alpha OOF. Local oracle gate chỉ dùng mô tả ổn định; không dùng làm dự báo trong bảng kết quả.',
 '', '## Kiểm chứng D0 = Mask4_Alpha3', '',
 '| Channel | Mask Train-OOF | Alpha hữu hạn Val-1 |', '|---|---:|---:|']
 for c,x in enumerate(ch):lines.append(f"| {x} | {d['selection']['mask'][c]:.0f} | {d['selection']['alpha_finite'][c]:.9g} |")
 lines+=['', 'Đã đọc toàn bộ report.json và metrics.csv Step 1B, đối chiếu tất cả hàng CSV với JSON; tính lại argmin alpha hữu hạn trên Val-1 và nghiệm B từ cache. D0 dùng alpha hữu hạn tốt nhất ngay cả khi C3 tắt channel đó: MUFL vẫn bật theo mask C4 nhưng dùng alpha=1e6. Không dùng Val-2 để tính mask hoặc alpha; lựa chọn thử đối chứng này sau khi quan sát Val-2 vẫn là quyết định thiết kế thích nghi.',
 '', '## Kết quả D0–D5', '', '| Đối chứng | Val-1 MSE | Val-2 MSE | Full Val MSE | Gain Val-2 so C0 |', '|---|---:|---:|---:|---:|']
 for n,c in C.items():
  m=c['metrics'];lines.append(f"| {n} | {m['Val1']['mse']:.9f} | {m['Val2']['mse']:.9f} | {m['Val']['mse']:.9f} | {m['Val2']['gain']:+.9f} |")
 lines+=['', 'Full Val bao gồm cả vùng purge; không suy ra bằng trung bình riêng Val-1/Val-2.',
 '', '## D0 tốt hơn C3 và C4 ở đâu?', '',
 'So với C3 B, D0 tắt HUFL/HULL nhưng bật MUFL với alpha bảo thủ 1e6. So với C4, D0 giữ nguyên mask và thay alpha bằng nghiệm hữu hạn tốt nhất trên Val-1. Bảng dưới tách contribution trên Val-2; số dương là D0 tốt hơn đối chứng. Contribution overall = chênh lệch MSE channel / 7.',
 '', '| Channel | D0 gain vs C0 | Contribution overall | D0 hơn C3 (overall) | D0 hơn C4 (overall) |', '|---|---:|---:|---:|---:|']
 for c,x in enumerate(ch):
  z=d['hybrid_explanation']['Val2'];lines.append(f"| {x} | {C['D0']['metrics']['Val2']['channel_gain'][c]:+.9f} | {C['D0']['metrics']['Val2']['channel_gain'][c]/7:+.9f} | {z['D0_vs_C3'][c]/7:+.9f} | {z['D0_vs_C4'][c]/7:+.9f} |")
 lines+=['', '## Xác minh quan sát theo band', '',
 'Gain là MSE trước correction trừ MSE sau correction, trong đơn vị StandardScaler của Train. Các gain nhóm cộng về gain channel theo Parseval trong sai số lượng tử hóa của ma trận checkpoint.',
 '', '| Đối chứng / split | Detail dương / đang bật | Shape gây hại / đang bật | HUFL: nhóm gain thấp nhất | HULL: nhóm gain thấp nhất |', '|---|---:|---:|---|---|']
 for n,ss in d['band_verification'].items():
  for split,z in ss.items():lines.append(f"| {n} / {split} | {z['detail_positive_active']}/{z['active_count']} | {z['shape_negative_active']}/{z['active_count']} | {z['HUFL_largest_harm']} | {z['HULL_largest_harm']} |")
 lines+=['', 'HUFL/HULL bị tắt trong D0 nên gain bằng 0; nhãn nhóm hại nhất của hai channel này trong D0 không có ý nghĩa. Các quan sát phải gắn với split: không tự động suy rộng từ full Val sang Val-2.',
 '', '## Gain Val-2 theo channel và nhóm band', '', '| Control | Channel | DC gain | Shape gain | Detail gain | Tổng gain channel |', '|---|---|---:|---:|---:|---:|']
 for n,v in C.items():
  m=v['metrics']['Val2']
  for c,x in enumerate(ch):lines.append(f"| {n} | {x} | "+' | '.join(f'{z:+.9f}' for z in m['group_gain'][c])+f" | {m['channel_gain'][c]:+.9f} |")
 lines+=['', '### Sáu band trên Val-2 (tính độc lập từ cache)', '', '| Control | Channel | '+ ' | '.join(['a4_dc','a4_shape','d4','d3','d2','d1'])+' |', '|---|---|'+'---:|'*6]
 for n in ['C8','Mask4_Alpha3']:
  vals=d['band_verification'][n]['Val2']['six_band_gain']
  for c,x in enumerate(ch):lines.append('| '+n+' | '+x+' | '+' | '.join(f'{v:+.9f}' for v in vals[c])+' |')
 lines+=['', 'Tổng detail d4..d1 dương 5/5 không có nghĩa từng band đều dương: riêng LUFL d3 của C8 Val-2 có gain −0,000018231. Nếu mọi gain đều dương, nhóm thấp nhất vẫn có ích; với channel tắt, nhóm thấp nhất không có ý nghĩa.', '', '## Ma trận gate 7×3', '', 'DC = a4_dc; shape = a4_shape; detail = d4+d3+d2+d1. Ma trận đã nhân mask. D0, D4, D5 là các gate cố định 0/1.', '']
 for n,v in C.items():
  lines += [f'### {n}', '', '| Channel | DC | Shape | Detail |', '|---|---:|---:|---:|']
  for c,x in enumerate(ch):lines.append('| '+x+' | '+' | '.join(f'{z:.6f}' for z in v['gate'][c])+' |')
  lines.append('')
 lines+=['## Tắt từng correction: độ nhạy LUFL và OT', '',
 'Delta MSE dương nghĩa là tắt channel làm xấu đi. Can thiệp chỉ tắt correction, không fit lại B, alpha hay gate.',
 '', '| Control | Bỏ channel | Val-1 MSE | Val-2 MSE | Full Val MSE | Delta Val-2 |', '|---|---|---:|---:|---:|---:|']
 for n,abl in d['ablations'].items():
  for removed in ch+['LUFL+OT']:
   z=abl[removed]
   lines.append(f"| {n} | {removed} | {z['Val1']['mse']:.9f} | {z['Val2']['mse']:.9f} | {z['Val']['mse']:.9f} | {z['Val2']['mse_delta_from_intact']:+.9f} |")
 lines+=['', '## Ổn định theo bốn đoạn thời gian', '',
 'Dùng gate cố định đã fit Val-1, không thay bằng gate oracle cục bộ. Mỗi biên bỏ 95 cửa sổ để target giữa các đoạn không giao nhau. Q1/Q2 nằm trong vùng selector nên chỉ có tính mô tả.',
 '', '| Control | Channel | Q1 gain | Q2 gain | Q3 gain | Q4 gain | Dấu gain |', '|---|---|---:|---:|---:|---:|---|']
 for n,blocks in d['stability'].items():
  for c,x in enumerate(ch):
   vals=[z['metrics']['channel_gain'][c] for z in blocks]
   status='đổi dấu' if min(vals)<-1e-10 and max(vals)>1e-10 else ('dương cả 4' if min(vals)>1e-10 else ('tắt / có số 0' if max(abs(v) for v in vals)<1e-10 else 'khác'))
   lines.append('| '+n+' | '+x+' | '+' | '.join(f'{v:+.8f}' for v in vals)+' | '+status+' |')
 lines+=['', '### Biên độ biến thiên gate cục bộ (chỉ chẩn đoán)', '', '| Control | Channel | DC range | Shape range | Detail range |', '|---|---|---:|---:|---:|']
 for n in ['D2','D3']:
  for c,x in enumerate(ch):lines.append('| '+n+' | '+x+' | '+' | '.join(f'{z:.5f}' for z in d['gate_temporal_variation'][n]['local_gate_range'][c])+' |')
 lines+=['', 'Gate oracle cục bộ 7×3 của từng đoạn và độ biến thiên được lưu riêng trong JSON/ gate_stability.csv, chỉ dùng chẩn đoán.',
 '', '## Rolling-origin trong Val-2', '',
 'Ba origin liên tiếp trong Val-2. Gate fit lại trên phần Val trước origin với purge 95 cửa sổ; chỉ dùng quá khứ của origin. B, mask, alpha vẫn cố định. Đây là kiểm tra gate theo thời gian, không phải Train-OOF selector mới.',
 '', '| Control | Pooled Val-2 MSE | Origin 1 | Origin 2 | Origin 3 |', '|---|---:|---:|---:|---:|']
 for n,z in d['rolling_origin'].items():lines.append(f"| {n} | {z['pooled_val2_mse']:.9f} | "+' | '.join(f"{v['metrics']['mse']:.9f}" for v in z['blocks'])+' |')
 lines+=['', '## Drift C4: precision, solver và cache', '']
 z=d['C4_drift']
 lines += [f"- MSE C4 cũ: {z['old_mse']:.12f}; CPU64: {z['cpu64_mse']:.12f}; drift={z['total_drift']:+.12g}.",
 f"- Phát lại B cũ trên cache hiện tại: {z['saved_old_B_on_current_cache_mse']:.12f}. Phần do thay B trên cùng cache: {z['coefficient_effect_on_current_cache']:+.12g}; phần còn lại do dữ liệu/precision prediction và feature: {z['remaining_cache_prediction_feature_effect']:+.12g}.",
 f"- Lượng tử hóa history theo đường lưu trữ float32 cũ, sau đó solve/evaluate float64: MSE={z['quantized_history_B_current_cache_mse']:.12f}; độ phản ứng so tổng drift={z['quantized_history_drift_response_ratio']:.2%}. Phép làm tròn này vượt quá drift cũ, chỉ chứng minh độ nhạy, không phải tỷ lệ nguyên nhân được giải thích. Mean NumPy không tái hiện chính xác reduction torch cũ; không forward backbone float32.",
 f"- Drift tập trung ở MUFL (alpha=1e-6): chênh MSE channel={(z['cpu64_channel_mse'][2]-z['old_channel_mse'][2]):+.12g}; contribution vào drift overall={(z['cpu64_channel_mse'][2]-z['old_channel_mse'][2])/7:+.12g}.",
 '- Cache key khớp provenance Step 1B; D0, baseline và B được kiểm chứng lại. Không có dấu hiệu cache khác checkpoint. Không còn prediction float32 cũ nên không khẳng định đã phân rã chính xác toàn bộ sai số backbone.',
 '', '| Channel | Alpha C4 | Cond(G+αI) | Eigh MSE | Direct solve MSE | SVD MSE | Norm mode hằng B cũ | Norm mode hằng B mới |', '|---|---:|---:|---:|---:|---:|---:|---:|']
 for a in z['solvers']:lines.append(f"| {a['channel']} | {a['alpha']:.6g} | {a['gram_condition_regularized']:.4g} | {a['eigh_mse']:.12f} | {a['direct_mse']:.12f} | {a['svd_mse']:.12f} | {a['legacy_constant_input_mode_norm']:.6g} | {a['current_constant_input_mode_norm']:.6g} |")
 lines += ['', 'Feature được center theo history nên Gram có mode gần suy biến. Alpha nhỏ làm nghiệm nhạy với phần dư làm tròn theo mode này. Đối chiếu solver trực tiếp và SVD trên augmented design giúp phân biệt lỗi solver với thay đổi precision đầu vào; không đổi alpha nhằm chữa drift.',
 '', '## Parseval và reconstruction', '']
 k=d['checks']
 for key in ['DWT_orthogonality_max_error','all_gates_one_reconstruction_max_error','all_gates_one_reconstruction_relative_error','parseval_relative_error']:
  lines.append(f"- {key}: {k[key]:.9g}.")
 lines += ['- Dùng chính OrthonormalDWT và buffer checkpoint. Buffer vốn lưu float32 rồi được promote float64; vì vậy Parseval và reconstruction không chính xác đến machine epsilon. Ngưỡng kiểm tra tương đối 1e-6, không âm thầm thay bằng ma trận wavelet mới.',
 '', '## Kết luận và đề xuất Step 2A', '']
 lines+=d['conclusion_markdown']
 lines += ['', '## PASS / FAIL', '',
 '- ✅ Tái hiện D0 và alpha hữu hạn Val-1; mask khớp C4 Train-OOF.',
 '- ✅ Gate D1–D3 chỉ fit Val-1, eta=0,1 định trước; không dùng gate oracle làm dự báo.',
 '- ✅ CPU float64 cho solver/metric; chỉ cache Train/Val; không backbone forward, không train, không Test.',
 '- ✅ Đã kiểm tra Parseval/reconstruction với sai số lượng tử hóa checkpoint được công bố.',
 '- ✅ Đã phân tích drift bằng B cũ, precision feature, eigensolver, direct solve và SVD.',
 '- ❌ Chưa có holdout độc lập để kết luận band-wise gate tốt hơn hoặc cấu hình One-stage đủ ổn định.',
 '- ✅ Chỉ đề xuất Step 2A; chưa triển khai hoặc tự động huấn luyện.',
 '', '## Tệp đầu ra', '',
 '- report.json: kết quả, nguồn dữ liệu, can thiệp, rolling-origin, drift và checks đầy đủ.',
 '- metrics.csv: D0–D5 theo split/channel, MSE, contribution, gate và gain nhóm band.',
 '- band_metrics.csv: gain sáu band của D0–D5 theo split/channel.',
 '- gate_stability.csv: fixed gate, local oracle gate và gain theo bốn đoạn.',
 '- fixed_selection_weights.npz: B, alpha, mask và gate cố định để tái hiện.',
 '- step2a_proposal.json: cấu hình chẩn đoán được đề xuất, chưa chạy.', '']
 (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
 print(OUT/'report.md')
if __name__=='__main__':main()

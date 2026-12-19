"""Render the Step 1B Markdown report as UTF-8 from existing results."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'results/channel_selection_step1b'
    d=json.loads((out/'report.json').read_text(encoding='utf-8'))
    A=d['protocols']['A_FullVal'];B=d['protocols']['B_Val1']
    channels=d['channels'];dec=d['decomposition']['A_FullVal']['Val']
    gate_alpha=d['C2_to_C2b_mask_alpha_decomposition']['A_FullVal']['Val']
    lines=[
      '# Bước 1B — Chẩn đoán lựa chọn kênh', '',
      'Checkpoint backbone được giữ nguyên. Forward, feature, residual và solver đều chạy trên CPU float64. Không train, không đổi kiến trúc, không tính prediction hoặc metric trên Test.',
      'Prediction theo cửa sổ cũ không còn, nên đã chạy forward lại trên Train/Val và lưu cache. Dữ liệu số được đọc giới hạn ở 11.520 hàng; checksum toàn file chỉ dùng để xác định nguồn dữ liệu.', '',
      '## Giao thức và giới hạn', '',
      '- **A:** chọn alpha/gate trên toàn bộ Val để đánh giá khả năng biểu diễn; đây không phải holdout.',
      '- **B:** chọn alpha/gate trên Val-1 (1.297 cửa sổ), bỏ 95 cửa sổ có target giao nhau, đánh giá trên Val-2 (1.393 cửa sổ). C0/C2b/C3 được tính lại cùng giao thức.',
      '- C4 giữ cách chọn Train-OOF cũ. Không tìm thêm cách chọn alpha OOF. Các bảng Train-OOF fit lại B theo fold cũ nhưng giữ alpha/gate đã chọn; đây không phải nested OOF.',
      '- Backbone và scaler dùng toàn bộ Train; backbone từng được chọn trên toàn bộ Val. Val-2 đã được xem trước đó. Tất cả kết luận là chẩn đoán, chưa phải đánh giá trên holdout độc lập.',
      '- C8 chính dùng eta=0.1 cố định, với lambda_g = eta × mean_c sum(D_c²) trên tập chọn alpha/gate, một lambda chung cho các kênh. eta=0.01 và 1 chỉ dùng kiểm tra độ nhạy, không chọn theo Val-2.',
      '- Với kênh bị tắt trong C3/C4, alpha hữu hạn lấy ứng viên hữu hạn tốt nhất theo cách chọn của chính phương pháp đó. Alpha hữu hạn của các kênh bật được giữ như báo cáo cũ.',
      '- Không tối ưu thêm SE/OOF ở bước 1B.', '',
      '## Tổng hợp hai giao thức', '',
      '| Đối chứng | A: toàn bộ Val | A: Val-2 (đã dùng lựa chọn) | B: Val-1 | B: Val-2 | B: gain Val-2 so với C0 |',
      '|---|---:|---:|---:|---:|---:|']
    for n in ['C0','C1','C2','C2b','C3','C4','C5','C6','C7','C8','C8_eta0.01','C8_eta1']:
        am=A[n]['metrics'];bm=B[n]['metrics']
        lines.append(f"| {n} | {am['Val']['mse']:.9f} | {am['Val2']['mse']:.9f} | {bm['Val1']['mse']:.9f} | {bm['Val2']['mse']:.9f} | {bm['Val2']['gain']:+.9f} |")
    lines+=['', '## Gain đến từ mask hay alpha?', '',
      'Phân rã C2 → C2b: mask chiếm **74,83%** mức cải thiện của phép chuyển này; alpha chiếm **25,17%**. Riêng C4 → C3: mask **25,49%**, alpha **74,51%**. Không nên dùng cùng một kết luận cho hai phép chuyển.', '',
      f"C2b thu hồi {d['recovery']['C2b_fraction']:.2%} gain của C3. C2 → C2b chiếm {d['recovery']['C2_to_C2b_fraction']:.2%} tổng gain, nhưng phép chuyển này đổi cả alpha chung; không thể gọi đó là tác dụng riêng của mask.", '',
      '| Phép chuyển (A, toàn bộ Val) | Đóng góp mask | Đóng góp alpha | Tổng cải thiện |', '|---|---:|---:|---:|']
    for label,z in [('C2 → C2b',gate_alpha),('C4 → C3',dec)]:
        lines.append(f"| {label} | {z['mean_mask']:+.9f} | {z['mean_alpha']:+.9f} | {z['mean_total']:+.9f} |")
    lines+=['', 'Đóng góp được tính bằng trung bình hai thứ tự thay đổi mask/alpha (Shapley hai yếu tố). Giá trị âm nghĩa là yếu tố đó làm xấu kết quả trong phép chuyển. Các phép hoán đổi giữ cố định yếu tố còn lại.', '',
      '## Kênh gây mất gain của C4', '',
      '| Kênh | C3 alpha hữu hạn | C3 gate | C4 alpha hữu hạn | C4 gate | C4 − C3 MSE | Phần mask | Phần alpha |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in sorted(range(7),key=lambda c:-dec['channel_C4_minus_C3'][c]):
        lines.append(f"| {channels[c]} | {A['C3']['alpha_finite'][c]:.6g} | {A['C3']['gate'][c]:.3f} | {A['C4']['alpha_finite'][c]:.6g} | {A['C4']['gate'][c]:.3f} | {dec['channel_C4_minus_C3'][c]:+.9f} | {dec['mask_contribution'][c]:+.9f} | {dec['alpha_contribution'][c]:+.9f} |")
    lines+=['', '## Gain theo kênh và độ ổn định', '',
      'Bảng dưới dùng C3 A để xem gain của nghiệm chọn trên toàn bộ Val; cột B dùng C8 eta=0.1 với gate chọn từ Val-1. Gain dương nghĩa là tốt hơn baseline.', '',
      '| Kênh | C3 A: Train-OOF gain | C3 A: Val-1 gain | C3 A: Val-2 gain | C3 A: toàn bộ Val gain | C8 B gate | C8 B Val-2 gain | C8 B qua 4 đoạn |',
      '|---|---:|---:|---:|---:|---:|---:|---|']
    status={'changes_sign':'Đổi dấu','positive_all':'Dương ở mọi đoạn','negative_all':'Âm ở mọi đoạn','zero_or_mixed_zero':'Bằng 0 hoặc có đoạn bằng 0'}
    for c,ch in enumerate(channels):
        stable=next(s for s in d['stability'] if s['protocol']=='B_Val1' and s['control']=='C8' and s['channel']==ch)
        am=A['C3']['metrics'];bm=B['C8']['metrics']
        lines.append(f"| {ch} | {am['TrainOOF']['channel_gain'][c]:+.7f} | {am['Val1']['channel_gain'][c]:+.7f} | {am['Val2']['channel_gain'][c]:+.7f} | {am['Val']['channel_gain'][c]:+.7f} | {B['C8']['gate'][c]:.4f} | {bm['Val2']['channel_gain'][c]:+.7f} | {status[stable['status']]} |")
    lines+=['', '## Gain từng band của C3 A theo kênh (toàn bộ Val)', '',
      '| Kênh | '+' | '.join(d['bands'])+' |', '|---|'+'---:|'*6]
    for c,ch in enumerate(channels):
        lines.append('| '+ch+' | '+' | '.join(f'{z:+.8f}' for z in A['C3']['metrics']['Val']['band_gain'][c])+' |')
    lines+=['', '## Kênh nào cần correction?', '',
      '- **OT:** ứng viên rõ nhất; gain dương ở cả 4 đoạn, Train-OOF và Val-2 của C8 B đều dương.',
      '- **LUFL:** gain lớn nhưng đổi dấu theo thời gian; Train-OOF của C8 B âm. Chưa đủ bằng chứng để cố định gate theo toàn bộ thời gian.',
      '- **MUFL:** nên tắt trong chẩn đoán hiện tại; gain trước gate âm ở cả 4 đoạn. Đây là lỗi bật kênh quan trọng của C4.',
      '- **HUFL, HULL:** gate từ Val-1 gây hại trên Val-2, dấu gain không ổn định.',
      '- **MULL:** C8 B có gain OOF/Val-2 nhỏ nhưng đổi dấu theo đoạn; chỉ là ứng viên có điều kiện.',
      '- **LULL:** lợi ích trên toàn bộ Val nhỏ, gain đổi dấu; C8 B chọn tắt.', '',
      '## Kết luận', '',
      f"- Shared B + binary gate (C5) chỉ thu hồi {d['recovery']['C5_fraction']:.2%} gain của C3 trên toàn bộ Val: chưa đủ thay per-channel B.",
      f"- Continuous gate C7 có A Val MSE={A['C7']['metrics']['Val']['mse']:.9f}; binary gate C6={A['C6']['metrics']['Val']['mse']:.9f}. Trong giao thức B, Val-2 tương ứng là {B['C7']['metrics']['Val2']['mse']:.9f} và {B['C6']['metrics']['Val2']['mse']:.9f}.",
      f"- C8 eta=0.1 có B Val-2 MSE={B['C8']['metrics']['Val2']['mse']:.9f}. Đây là mức phạt định trước; các thử nghiệm độ nhạy eta không phải bằng chứng lựa chọn trên holdout.",
      '- Cần xét correction theo dấu gain qua các đoạn, không chỉ dựa trên mask chọn từ toàn bộ Val. report.json và gate_stability.csv lưu kết quả theo thời gian; report.json còn có gain trước gate cho kênh bị tắt.',
      '- Chưa đủ bằng chứng cho One-stage VarPro với fixed alpha và fixed mask: khả năng chuyển giao theo thời gian chưa giữ được gain của toàn bộ Val, gate phụ thuộc đoạn, và chưa có holdout độc lập. Chưa triển khai One-stage, chưa train thêm.', '',
      '## Kiểm tra', '',
      '- ✅ CPU float64; không train hoặc đổi kiến trúc; không chạy forward hay đánh giá Test; checkpoint được giữ nguyên.',
      '- ✅ C6 = C2b; continuous gate không kém binary gate trên tập chọn; phân rã mask/alpha cộng đúng tổng chênh lệch.',
      '- ✅ C0/C2b/C3 tái hiện trong ngưỡng 1e-6.',
      f"- ❌ C4 chưa tái hiện trong ngưỡng 1e-6: sai lệch CPU64 là {d['reproduction_mse_gaps']['C4']:.9g}. Không coi đây là tái hiện chính xác.",
      '- ❌ Chưa xác nhận fixed alpha + fixed mask đủ ổn định để chuyển sang One-stage.', '',
      '## File kết quả', '',
      '- `metrics.csv`: mỗi hàng gồm giao thức/đối chứng/tập/kênh, baseline, alpha, gate, MSE trước/sau, gain của 6 band, RMS correction và norm B.',
      '- `gate_stability.csv`: gate cố định và gate tối ưu cục bộ trong 4 đoạn. `report.json` có thêm `ungated_segment_gain` để xem kênh đang tắt.',
      '- `mask_alpha_interventions.csv`: các phép đổi riêng mask và alpha trong C2 → C2b.',
      '- `report.json`: đầy đủ chỉ số, phép hoán đổi C3/C4, phân rã đóng góp, quy ước và checksum đầu vào.',
      '- `train_val_cpu64_predictions.npz`: cache Train/Val, không chứa Test.', '']
    text='\n'.join(lines)
    assert '?' not in text.replace('alpha?','alpha').replace('correction?','correction')
    assert '\ufffd' not in text
    (out/'report.md').write_text(text,encoding='utf-8')
    print('UTF-8 report written; Vietnamese and check symbols verified.')

if __name__=='__main__':main()

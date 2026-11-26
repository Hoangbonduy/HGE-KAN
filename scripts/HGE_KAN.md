# HGE_KAN trên ETT

Chạy một script từ WSL để dùng HGE_KAN ba khối trên DirectML.

```bash
bash scripts/Etth1/etth1_96.sh
bash scripts/Etth2/etth2_96.sh
bash scripts/Ettm1/ettm1_96.sh
bash scripts/Ettm2/ettm2_96.sh
```

Mỗi thư mục có các script cho horizon 96, 192, 336 và 720 bước dự báo, với 512 bước đầu vào.
Mô hình chính `models/HGE_KAN.py` ghép backbone hai băng, cổng 1D Spline-KAN với
`tau=0,05` và đầu chiếu tuyến tính trực tiếp từ `layers/`. Mỗi horizon có bốn khung.
Khi suy luận, cổng dùng dấu của Spline-KAN.

ETTh1 512→96, ETTh1 512→336 và ETTh2 512→96 dùng checkpoint đã khóa trong
`configs/hge_kan_brent.lock.json`. Với cấu hình mới, lượt đầu huấn luyện backbone bằng
MSE sau inverse RevIN, tạo nhãn blocked 5-fold với purge gap bằng horizon, tối ưu
`log(alpha)` bằng Brent trong cơ sở SVD và huấn luyện nhánh có giám sát Δ cho ba seed.
Các lượt tiếp theo dùng lại checkpoint cùng thông tin chọn alpha.

MSE và MAE theo seed cùng giá trị trung bình được ghi vào
`results/hge_kan_<dataset>_512_<horizon>_directml_brent/summary.json`.
Báo cáo ghi alpha, MSE backbone, số cổng low/high, độ lớn hiệu chỉnh và MSE theo bốn khung.
Tệp `configs/hge_kan_3block_etth1_512_96.lock.json` lưu tham chiếu của phiên bản trước.

Thêm `--evaluate-only` vào lệnh bash để chấm lại các checkpoint đã lưu.
Thêm `--backbone-only` để huấn luyện và chấm riêng backbone trong thư mục
có hậu tố `_backbone_inverse_revin`.

Launcher tự tìm Python DirectML trên Windows. Nếu máy có nhiều môi trường, đặt `DML_PYTHON`
thành đường dẫn WSL tới `python.exe` cần dùng.

## Đối chiếu nhánh chéo sau inverse RevIN

```bash
bash scripts/compare_hge_kan_aligned.sh
```

Lệnh dùng ba backbone đã lưu cho ETTh1 512→96, ETTh1 512→336 và ETTh2 512→96.
Điểm train của nhánh chéo, nhãn Ridge và các điểm validation, test dùng cùng không gian
StandardScaler sau inverse RevIN. Bước Ridge nhân đặc trưng nguồn với sigma của đích,
dùng blocked 5-fold có purge gap bằng horizon. Cả Ridge trong các fold và bước chọn alpha
chung dùng Brent có chặn trên log(alpha) trong cơ sở SVD. Cận alpha là
`[1e-3 × mean(s²), 1e5 × mean(s²)]` của đặc trưng fit.
Đối chứng bỏ nhãn Δ và mặt nạ 5-fold, với lượt tối ưu alpha riêng.

Kết quả Brent và các checkpoint được lưu trong thư mục có hậu tố `_continuous_comparison`.
Trường `grid_comparison` đối chiếu với bản lưới ban đầu trong thư mục `_aligned_comparison`.

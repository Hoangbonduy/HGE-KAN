# RESEARCH HANDOFF — HGE-KAN / TwoStream EBM (ETTh2 96 → 96)

> **Trạng thái:** Chưa sửa kiến trúc, chưa train thêm. Số liệu/công thức đã kiểm chứng trên mã nguồn, checkpoint và log.
> **Giao thức chuẩn:** `ETTh2.csv` (7 kênh: `HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`), `L=96 → H=96`, `features=M`, `StandardScaler` fit trên `8,640` dòng Train đầu (`train=8449, val=2785, test=2785`), đánh giá qua `scripts/train_kaem_mse.py` (`drop_last=False`, mẫu số `N×96`), chọn mô hình thuần theo **Val MSE** (`seed=2021`).
> **Mục tiêu tiếp theo:** Xây dựng **EBM One-stage** hấp thụ lợi ích Per-channel Residual Ridge (`0.285378 → 0.281746`), giữ bản chất **energy-based** (thế năng khả vi, co rút bất định qua kỳ vọng), hướng tới **Test MSE < 0.280** đa seed.

---

## 1. Kiến trúc EBM TwoStream hiện tại và các công thức

Mô hình: `MultiScaleSpectralKAEM_MSE_RevIN_nobaseline` (`conditioner_type='two_stream'`, **CI thuần**: `trend_lora_rank=0`, `trend_dc_lora_rank=0`, `day_lora_rank=0`, `use_softs_coarse=False`), `revin_affine=True`, `active_bands=5`, `basis_type='legendre'`, `legendre_degree=2`, `core_quad=0.5`, `trend_split_dc=True`, `use_a4_dc_energy_res=True`, `energy_head='ebm'`. Tổng **2,569** tham số (**680** Phase 1 + **1,889** Phase 2).

### 1.1. Causal RevIN & Orthonormal DWT (`db2`, $J=4$)
Với $X\in\mathbb{R}^{B\times 96\times 7}$, chuyển vị $X^\top\in\mathbb{R}^{B\times 7\times 96}$ (`normalization.py`, `num_features=1`, $\varepsilon=10^{-5}$):
$$\mu_x = \overline{X^\top}.\text{detach}(), \quad \sigma_x = \sqrt{\overline{(X^\top-\mu_x)^2}+\varepsilon}.\text{detach}(), \quad \tilde{x} = w\,\frac{X^\top-\mu_x}{\sigma_x} + b$$
DWT trực chuẩn tuần hoàn `db2` 4 mức (`wavelet.py`, `max|W^T W-I|=8.88e-16`, không `BandNorm`):
$$u_{\text{hist}} = \tilde{x}W^\top = [u_{a4}(6),\; u_{d4}(6),\; u_{d3}(12),\; u_{d2}(24),\; u_{d1}(48)], \qquad a4_{\text{dc}} = 4\,\overline{\tilde{x}}$$

### 1.2. CoarseStream & Luồng 1 — Unbounded `TrendStream` ($a4$)
Giữ 100% băng thô + 24h cuối (`two_stream_conditioner.py`, `stage3_conditioner.py`):
$$x_c = [u_{a4}(6),\; u_{d4}(6),\; u_{d3}(12),\; \tilde{x}_{72:96}(24)] \in \mathbb{R}^{48}, \quad h_c = \operatorname{Drop}_{0.1}\!\Big(\operatorname{GELU}\big(W_e\operatorname{DLN}(x_c)+b_e\big)\Big) \in \mathbb{R}^{16}$$
Đặt $e_b=\overline{u_b^2}$ ($b\in\{a4,d4,d3\}$), $r = e/(\sum_b e_b + 10^{-6})\in\mathbb{R}^3$, $f_{c2} = [h_c, r]\in\mathbb{R}^{19}$.
**Luồng 1 (`TrendStream`, `split_dc=True`, unbounded):**
$$u_{a4,\text{dc}}^{\text{trend}} = W_{\text{dc}}x_c + b_{\text{dc}} \in \mathbb{R}^1, \quad u_{a4,\text{shape}} = W_t x_c - \overline{W_t x_c} \in \mathbb{R}^6, \quad u_{a4}^{\text{trend}} = u_{a4,\text{dc}}^{\text{trend}}\mathbf{1}_6 + u_{a4,\text{shape}}$$

### 1.3. Luồng 2 — `EnergyStream` (91 tọa độ: `a4_dc_res(1), d4(6), d3(12), d2(24), d1(48)`)
- **$\text{raw}_{c_1}$:** $\text{raw}_{c_1,a4\_dc} = \operatorname{Lin}_{19\to 1}(f_{c2})$; $\text{raw}_{c_1,d4} = W_{d4}x_c + \operatorname{Lin}_{16\to 6}(h_c)$. Với $b\in\{d3,d2,d1\}$, `PeriodicFoldingStream` gấp 24h thành $U_{2D}^{(b)}\in\mathbb{R}^{4\times P_b}$ ($P_b\in\{3,6,12\}$):
  $$Y_{2D}^{(b)} = W_{\text{day}}^{(b)} U_{2D}^{(b)}\;(W_{\text{day}}^{(b)}\in\mathbb{R}^{4\times 4}), \quad f_b = \operatorname{vec}\!\big(Y_{2D}^{(b)} + \operatorname{Conv1d}_{1\to 1,k=3}^{\text{circ}}(Y_{2D}^{(b)})\big)$$
  cộng thêm `d3_coarse_res(h_c)` và `d2_coarse_res(h_c)`.
- **$\text{raw}_{c_2}$:** Nhánh coarse (`[a4_dc_res,d4]`): $\operatorname{MLP}_{19\to 8\to 7}(f_{c2})+[0,\phi_c(6)]$. Nhánh periodic: $s_b=[|\overline{U}_{2D}|, \sqrt{\operatorname{var}_{\text{day}}+10^{-6}}]$, $\hat{s}_b=s_b/\sqrt{\|s_b\|_2^2+10^{-6}}$, qua $\operatorname{MLP}_{2\to 8\to 1}(\hat{s}_b)+\phi_p(4)$, với $\phi(d)=\operatorname{sp}(\alpha_0)[0,\operatorname{cumsum}(\operatorname{sp}(\theta))]\ge 0$.
- **Chặn biên (`center_basis=False`):** $c_k = c_{\max}\tanh(\text{raw}_{c_k})$, $c_{\max}=4.0$, $k\in\{1,2\}$.

### 1.4. Thế năng Legendre, Cầu phương 128 nút & Tái tạo (`energy.py`, `active_bands.py`, `reconstruction.py`)
Trên $[-R,R]$ ($R=4.0$, $8\times 16=128$ nút Gauss-Legendre $(z_j,w_j)$, $\kappa=0.5$, $\tau=0.25$):
$$E(z;c_1,c_2) = \frac{1}{2}\kappa z^2 + c_1 P_1\!\left(\frac{z}{R}\right) + c_2 P_2\!\left(\frac{z}{R}\right), \quad P_1(t)=t,\; P_2(t)=\frac{3t^2-1}{2}$$
$$Z = \sum_{j=1}^{128} w_j e^{-E(z_j)} + Z_{\text{tail}}\;(Z_{\text{tail}}=\tau\sqrt{2\pi}e^{-\frac{1}{2}\kappa R^2}\approx 0.011478), \quad \mathbb{E}[z] = \frac{1}{Z}\sum_{j=1}^{128} w_j z_j e^{-E(z_j)}$$
Biên cực đại $|\mathbb{E}[z]|_{\max}=3.39275$ tại $(-4,-4)$; độ cong hiệu dụng $\kappa_{\text{eff}}=0.5+3c_2/16$ (hai giếng khi $c_2<-2.667$). `SharedBandEnergy` học 5 biên độ $s_b=\exp(\operatorname{clamp}(\log s_b,\max=8))$ khởi tạo $s^{(0)}=[0.1,1,1,1,1]$:
$$u_{\text{energy}} = s_b\odot\mathbb{E}[z], \quad u_{a4}=u_{a4}^{\text{trend}}+u_{a4,\text{dc}}^{\text{res}}\mathbf{1}_6\;(\text{mask}=0\text{ ở Phase 1}), \quad \hat{x}_{\text{norm}}=[u_{a4},u_{\text{energy}}[1:]]W, \quad \hat{y}=\frac{\hat{x}_{\text{norm}}-b}{w+\varepsilon^2}\sigma_x+\mu_x$$
**Huấn luyện:** Pure MSE, `PrimitiveAdamW` (`bs=64, epochs=30, patience=10`, cosine reset Phase 2), `wu=3`: Phase 1 (`lr=1e-3`) mở `trend_stream, w_d4_shared, w_day, log_scale, normalization.*`; Phase 2 dùng `lr=5e-4` cho nhánh Phase 2. `trend_wd=0.05`, `wd=0.01`, `wd=0` cho `bias, bias_dc, log_scale, normalization.*` (`--trend_dc_weight_decay 0.08` là no-op ở CI).

---

## 2. Kết quả thực nghiệm và các ablation đã thực hiện

| Mô hình / Ablation / Probe (`ETTh2 96→96`, `seed=2021`) | Val MSE | Test MSE | Test MAE | `a4_dc` | `a4_shape` | `d4..d1` | Ghi chú |
|---|---:|---:|---:|---:|---:|---:|---|
| SOTA `L=96` (tài liệu) | — | `0.281–0.302` | — | — | — | — | DLinear `0.333`, PatchTST `0.302`, iTrans `0.297`, RLinear `0.288`, SimpleTM `0.281–0.288` |
| Full `96→96` CI Ridge (StandardScaler) | — | `0.28801` | — | `0.13399` | `0.07750` | `0.07652` | Trần tuyến tính (`5-band Ridge = 0.28855`) |
| Legacy non-CI (`splitdc_a4dcres`, Ep 8) | — | `0.287366` | `0.338708` | `0.133546` | `0.077282` | `0.076539` | Có C-LoRA; overfit hơn CI |
| **EBM TwoStream CI (`ci_rawbands`, Ep 8)** | **`0.208249`** | **`0.285378`** | **`0.336950`** | **`0.130926`** | **`0.077176`** | **`0.077277`** | **Baseline One-stage hiện tại** |
| EBM TwoStream CI — Ep 18 (early-stop) | `0.210081` | — | — | `0.13483` | — | `0.07673` | `a4_dc` overfit sau Ep 8 (`frozen_reg1` `0.07618`) |
| `closed_form_shrinkage` / `direct_tanh` | — | `0.28427` / `0.28813` | — | — | ~`0.0772` | `0.07720–0.07735` | Tắt `a4_dc_res` → cả 3 head `a4_dc ≈ 0.1345` |
| `coarse_d2d1` (`coarse_include_d2_d1=True`) | — | `0.28688` | — | — | — | — | Tệ hơn `+0.00150` |
| `run1_singlephase_only` (`wu=0`, 30/10) | `0.209135` | `0.287034` | `0.335870` | `a4=0.20974` | — | `0.07729` | Best Ep 3 (`+0.001656` vs baseline) |
| `run2_clean_a4_only` (`wu=0`, 100/5) | `0.208531` | `0.288379` | `0.336914` | `a4=0.21154` | — | `0.07684` | Best Ep 18; mất `split_dc + a4_dc_res` |
| `run3_revin_l1` (Legendre detrend L1) | `0.208608` | `0.288906` | `0.337483` | `a4=0.21169` | — | `0.07721` | Best Ep 20 (`+0.000528` vs `run2`) |
| Probe `DFT(24,12,8,6h)` (CI / Per-ch) | — | `0.28478` / `0.28390` | — | — | — | — | `-0.00059` / `-0.00148`; calendar `+0.00027` (`0.28565`) |
| Probe `CI_shared + [mu, sd, log_sd]` | — | `0.28400` | — | `-0.00116` Δ | — | — | `mu_X` không chặn biên phá Test `0.30260` |
| **EBM + Residual Ridge [2-stage]** | **`0.205284`** | **`0.281746`** | **`0.333457`** | **`0.128520`** | **`0.076547`** | **`0.076680`** | Khớp probe PDF (`0.28171`, `+0.000036`) |

---

## 3. Các kết luận đã được kiểm chứng của vòng multi-agent trước

1. **Phép đo & toán học:** `train_kaem_mse.py` chia đúng `count=y.numel()` (tránh bug batch-avg `-0.00176..-0.00197` ở `exp_long_term_forecasting.py`). Với `N=96=3·2^5`, sin `12h,24h,48h,96h` bất biến pha (`24h`: `a4 13.00%, d4 70.22%, d3 15.41%, d2 1.28%, d1 0.09%`, `std=0%`) và rò `0.00%` vào `a4_dc`.
2. **Nguồn gốc gain TwoStream:** Trần tuyến tính chuẩn là `0.28801` (sửa lỗi `0.2952` ở RevIN không trọng số). `ci_rawbands` **kém Ridge ở `d4..d1` (`0.07728` vs `0.07652`)**, **chỉ thắng nhờ phi tuyến `a4_dc_res` (`0.13093` vs `0.13399`)**.
3. **Gauge Collapse `revin_w` & Early-Stopping:** `a4_dc_res` bị kìm sau `band_scale[0]=0.1`, `wu3`, `0.5·lr` và trần `3.39275` (46.6% mẫu vượt biên). Vì `DynamicLayerNorm` bất biến theo `revin_w`, bộ tối ưu làm sụp `revin_w` (`wd=0`): **`1.0 → 0.4035 (Ep 8) → 0.2560 (Ep 18)`** (`0.3435 → 0.0995` ở `direct_tanh`) để lấy `1/revin_w` miễn phí weight decay, và ép `c2[a4_dc_res] → -2.61` (min `-3.58`, $\kappa_{\text{eff}}<0$). Hệ quả: `a4_dc` overfit sau Ep 8, ép dừng sớm khi `d4..d1` chưa hội tụ (mất `~0.0015–0.0025`).
4. **Shift & dị biệt kênh:** **`MULL` (`0.71270`, mean `0.00 → -0.77 → -2.89σ`) + `HUFL` (`0.44897`)** chiếm **58.2% Test MSE** và **88.5% gap Val→Test (`+0.07713`)**. CI cứng bỏ lỡ thích nghi giữa `LULL (sd=0.13)` và `MULL (sd=0.85)`, nhưng thích nghi thiếu shrinkage theo kênh (non-CI `0.28737`) lại overfit `MULL/HULL`.
5. **Trần `L=96` & Val–Test (`r=-0.16`):** Số `~0.274` thuộc `L∈{336,512,720}`; SOTA `L=96` ở `0.281–0.302`. Top-10 TwoStream theo Val (`0.20760–0.20872`) có tương quan Val–Test sụp đổ (`r=-0.16, ρ=+0.28`).

---

## 4. Những giả thuyết đã bị bác bỏ hoặc hạ mức ưu tiên

- **BÁC BỎ — "Periodicity bottleneck / `a4` gánh 24h":** `w_d4_shared` biểu diễn 0 sai số mọi sin 24h; mọi hài `24h+12h+8h+6h` chỉ còn `0.02276` (`8.0%` Test MSE), còn `DC (45.9%) + trôi chậm 96h/48h/32h (29.8%)` chiếm **`75.7%`**. `a4_shape` (`0.07718`) thấp hơn Oracle `y_dc+y_24h` (`0.07763`); `97.28%` phương sai `a4_dc` là trôi chậm `>24h`; DFT probe giảm `-0.00059` (CI) / `-0.00148` (per-ch); calendar làm xấu `+0.00027`.
- **BÁC BỎ — "EBM bão hòa cản `d4..d1`":** `|raw_c1|>1.5` trên `d4..d1` là `0.0%`; 4 head đồng nhất ở `d4..d1` (`0.07720–0.07735`).
- **BÁC BỎ — Trộn kênh (CD), `mu_X` không chặn biên, `coarse_d2d1`, RevIN L1:** CD hỏng nặng (`+0.034` ở `a4_dc`, `0.320` standalone, `-0.00004` residual); `mu_X` phá Test (`0.30260`); `coarse_d2d1` (`0.28688`) và `revin_l1` (`0.28891`) đều xấu hơn.
- **HẠ ƯU TIÊN — Sửa `PeriodicFolding` (`24/16=1.5`), wrap biên DWT & EBM bậc cao (`leg3/4`):** Hiệu ứng `< 0.001` (`≤ 0.0009`).
- **ĐÍNH CHÍNH:** `cq0.5` là `--core_quad 0.5`, không phải `coarse_keep_ratio`.

---

## 5. Chi tiết implementation của Per-channel Residual Ridge

Từ `scripts/reproduce_etth2_per_channel_residual_ridge.py` và `scripts/Etth2/etth2_96_96_per_channel_residual_ridge.sh`:
- **Normalization & bất biến:** `StandardScaler` fit trên `8,640` dòng Train đầu (`scaler.json`). Backbone đóng băng (`requires_grad_(False)`, `@torch.no_grad()`), xác minh bất biến từng tensor `state_dict` và SHA-256 checkpoint/dataset.
- **Features ($96$ chiều/kênh, không intercept, không trộn kênh):** $X_{n,c}^{\text{ctr}} = Z_{n,c}\sigma_{n,c} = X_{n,c} - \overline{X_{n,c}}\mathbf{1}_{96} \in \mathbb{R}^{96}$ (khử $\sigma_{n,c}$ tránh chia `0` ở cửa sổ phẳng và bỏ $\mu_{n,c}$).
- **Target:** Phần dư $R_{n,c} = Y_{n,c} - \hat{Y}_{n,c}^{\text{EBM}}(X_n) \in \mathbb{R}^{96}$ (đơn vị StandardScaler).
- **Objective & Regularization:** Cho từng kênh $c\in\{0,\dots,6\}$ ($B_c\in\mathbb{R}^{96\times 96}$, 1 $\alpha_c$ chung 96 bước; tối đa `64,512` tham số, `46,080` hoạt động trên 5 kênh):
  $$\min_{B_c\in\mathbb{R}^{96\times 96}} \|X_{c,\text{tr}}^{\text{ctr}} B_c - R_{c,\text{tr}}\|_F^2 + \alpha_c \|B_c\|_F^2$$
- **Solver:** CPU `float64` `numpy.linalg.eigh` trên Gram $G_c = (X_{c,\text{tr}}^{\text{ctr}})^\top X_{c,\text{tr}}^{\text{ctr}} = Q_c\operatorname{diag}(\lambda_c)Q_c^\top$, $P_c = Q_c^\top (X_{c,\text{tr}}^{\text{ctr}})^\top R_{c,\text{tr}}$:
  $$B_c(\alpha) = Q_c \operatorname{diag}\!\left(\frac{1}{\max(\lambda_c,0)+\alpha}\right)P_c \qquad (\text{max error vs } \texttt{np.linalg.solve} = 2.20\times 10^{-13})$$
- **Alpha selection:** Lưới 25 điểm `np.logspace(-6, 6, 25)` ($10^{-6}\dots 10^6$) **+ `alpha=None` ($B_c\equiv 0$)** khai báo trước khi đọc Test; chọn $\alpha_c^*$ min Val MSE (`2,785` cửa sổ) từng kênh, lưu/băm `ridge_weights.npz` rồi đo Test (`2,785` cửa sổ) đúng 1 lần (**không refit** Train+Val).
- **Công thức dự báo cuối:** $\hat{Y}_{n,c}^{\text{2-stage}} = \hat{Y}_{n,c}^{\text{EBM}}(X_n) + (X_{n,c} - \overline{X_{n,c}}\mathbf{1}_{96})B_c(\alpha_c^*)$.

---

## 6. Kết quả mới nhất

- **EBM One-stage (`ci_rawbands`, Ep 8):** Val MSE **`0.208249112`** (MAE `0.309739409`), Test MSE **`0.285378`** (`0.285378091`), Test MAE **`0.336950466`**.
- **EBM + Residual Ridge Two-stage (from-scratch):** Train MSE `0.400017336` (MAE `0.349257691`, Δ `-0.006208`), **Val MSE `0.205283834`** (MAE `0.307006156`, Δ `-0.002965`), **Test MSE `0.281746441`** (Δ **`-0.003632`**), **Test MAE `0.333457484`** (Δ **`-0.003493`**).

| Parseval Test | 1-stage | 2-stage | Δ MSE | Kênh Test | 1-stage | 2-stage | Δ MSE | $\alpha_c^*$ | $\|B_c\|_F$ |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `a4_dc` | `0.130926` | `0.128520` | **`-0.002406`** (66.2%) | `HUFL` | `0.448968` | `0.447226` | `-0.001741` | `1e5` | `0.178` |
| `a4_shape` | `0.077176` | `0.076547` | `-0.000629` (17.3%) | `HULL` | `0.291167` | `0.291167` | `0.000000` | `None` | `0.000` |
| `d4` | `0.023696` | `0.023371` | `-0.000326` (9.0%) | `MUFL` | `0.144081` | `0.144081` | `0.000000` | `None` | `0.000` |
| `d3` | `0.018165` | `0.018061` | `-0.000104` | `MULL` | `0.712701` | `0.707266` | `-0.005435` | `1e5` | `0.147` |
| `d2` | `0.016241` | `0.016180` | `-0.000061` | `LUFL` | `0.256647` | `0.244010` | **`-0.012638`** | `316.23` | `1.542` |
| `d1` | `0.019175` | `0.019068` | `-0.000107` | `LULL` | `0.009906` | `0.009822` | `-0.000084` | `1e5` | `0.150` |
| **Tổng** | **`0.285378`** | **`0.281746`** | **`-0.003632`** | `OT` | `0.134177` | `0.128654` | **`-0.005523`** | `3.16e-4` | `6.787` |

*(Sai số đóng Parseval `≤ 1.31e-9` trên mọi split.)*

---

## 7. Đường dẫn mã nguồn, checkpoint, config, dataset và script liên quan

- **Model & EBM:** [MultiScaleSpectralKAEM_MSE_RevIN_nobaseline.py](file:///home/hoang/experiments/HGE-KAN/models/MultiScaleSpectralKAEM_MSE_RevIN_nobaseline.py), [layers_KAEM/](file:///home/hoang/experiments/HGE-KAN/layers_KAEM) (`two_stream_conditioner.py`, `stage3_conditioner.py`, `energy.py`, `active_bands.py`, `normalization.py`, `wavelet.py`, `reconstruction.py`), [directml.py](file:///home/hoang/experiments/HGE-KAN/utils/directml.py), [run.py](file:///home/hoang/experiments/HGE-KAN/run.py).
- **Checkpoint & config mới nhất:** [from-scratch checkpoint dir](file:///home/hoang/experiments/HGE-KAN/checkpoints/long_term_forecast_ETTh2_96_96_twostream_ci_rawbands_per_channel_residual_ridge_fromscratch_cq0.5_wu3_lr0.001_MultiScaleSpectralKAEM_MSE_RevIN_nobaseline_ETTh2_ftM_sl96_ll0_pl96_Exp_0) (`checkpoint.pth`, `latest.pt`, `config.json`, `summary.json`, `history.json`, `scaler.json`, `band_scale_initial.json`, `gate.json`) + `residual_ridge/` (`report.json`, `ridge_weights.npz`, `selection.json`, `per_channel.csv`, `summary.md`).
- **Kết quả & tài liệu:** [per_channel_residual_ridge_20261213/report.json](file:///home/hoang/experiments/HGE-KAN/results/per_channel_residual_ridge_20261213/report.json) (`verification.json, per_channel.csv, selection.json, summary.md`), [parseval comparison](file:///home/hoang/experiments/HGE-KAN/results/parseval_twostream_ci_vs_step2/comparison.json), [revin_l1 comparison](file:///home/hoang/experiments/HGE-KAN/results/revin_l1_controls_20261209-151643/comparison.json), [hge_kan_etth2_diagnosis_full.md](file:///home/hoang/experiments/HGE-KAN/docs/hge_kan_etth2_diagnosis_full.md), [KAEM_MSE.md](file:///home/hoang/experiments/HGE-KAN/scripts/KAEM_MSE.md), [fromscratch.log](file:///home/hoang/experiments/HGE-KAN/logs/etth2_per_channel_residual_ridge_fromscratch.log).
- **Dataset:** [ETTh2.csv](file:///home/hoang/experiments/HGE-KAN/dataset/ETTh2.csv) (SHA-256 `a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b`).
- **Training & reproduction:** [train_kaem_mse.py](file:///home/hoang/experiments/HGE-KAN/scripts/train_kaem_mse.py), [run_hge_kan_directml.sh](file:///home/hoang/experiments/HGE-KAN/scripts/run_hge_kan_directml.sh), [etth2_96_96_per_channel_residual_ridge.sh](file:///home/hoang/experiments/HGE-KAN/scripts/Etth2/etth2_96_96_per_channel_residual_ridge.sh), [reproduce_etth2_per_channel_residual_ridge.py](file:///home/hoang/experiments/HGE-KAN/scripts/reproduce_etth2_per_channel_residual_ridge.py), [twostream.sh](file:///home/hoang/experiments/HGE-KAN/scripts/Etth2/etth2_96_96_kaem_mse_revin_nobaseline_twostream.sh) (`*_coarse_d2d1.sh, *_run1_singlephase_only.sh, *_run2_clean_a4_only.sh`).
- **Diagnostic & test:** [compare_twostream_parseval.py](file:///home/hoang/experiments/HGE-KAN/scripts/compare_twostream_parseval.py), [visualize_twostream_checkpoint.py](file:///home/hoang/experiments/HGE-KAN/scripts/visualize_twostream_checkpoint.py), [diagnose_a4_dc_shape.py](file:///home/hoang/experiments/HGE-KAN/scripts/diagnose_a4_dc_shape.py) (`diagnose_kaem_checkpoint.py, diagnose_stage3_checkpoint.py`), [test_two_stream_architecture.py](file:///home/hoang/experiments/HGE-KAN/tests/test_two_stream_architecture.py).

---

## 8. Những vấn đề chưa được giải quyết

1. **Hấp thụ Residual Ridge vào EBM One-stage:** Ridge giảm `-0.00363` nhờ **(a)** `Z*sd` giữ biên độ thô $\sigma_x$ (66.2% ở `a4_dc`) và **(b)** co rút $\alpha_c^*$ biến thiên 9 bậc độ lớn theo kênh (`3.16e-4` ở `OT`, `316` ở `LUFL`, `1e5` ở `HUFL/MULL/LULL`, `None` ở `HULL/MUFL`). Câu hỏi mở: Làm sao biểu diễn độ chính xác/co rút ưu tiên $\kappa_c$ theo kênh (empirical Bayes / ARD / co rút năng lượng) + đặc trưng `Z*sd` trong thế năng $E_c(z\mid x)$ mà không bị AdamW overfit `MULL/HULL` ở 1-stage?
2. **Chưa chạy 3 Ablation sửa Gauge Collapse & hội tụ:** Tắt `revin_affine` + `band_scale[0]=1.0` + đối chứng `DirectLinear/ClosedForm/EBM`; tách early-stopping `a4` vs `d4..d1`; thêm bounded context `[log(sd), tanh(mu)]`. Chưa rõ gain `~0.0015–0.0025` có cộng dồn với `Z*sd` per-channel hay trùng lặp.
3. **Khai thác Bounded RevIN Context an toàn:** Probe `[mu, sd, log_sd]` giảm `-0.00138` (`0.28400`), còn `mu_X` không chặn biên phá Test (`0.30260`). Cần kiểm tra tính cộng gộp trong thế năng EBM 1-stage.
4. **Rủi ro 1-seed (`2021`) & sụp đổ Val–Test (`r=-0.16`):** Mọi kiến trúc mới bắt buộc kiểm định **≥ 5 seed** (`2021–2025`), chọn thuần trên Val.
5. **Trần thông tin `L=96 → 96`:** Khoảng cách tới `< 0.280` còn `0.00175` nhưng nằm dưới đáy SOTA `L=96` (`0.281–0.288`). Cần kiểm chứng tổ hợp sửa Gauge Collapse + tách `d4..d1` + per-channel `Z*sd` energy shrinkage + bounded context có xuyên `< 0.280` bền vững hay không.

# HGE-KAN

## 1. Tạo môi trường Conda

```bash
conda create -n hge-kan python=3.12 -y
conda activate hge-kan
```

## 2. Cài đặt thư viện

Chạy lệnh trong thư mục gốc của dự án:

```bash
pip install -r requirements.txt
```

## 3. Chạy script

Ví dụ chạy thí nghiệm ETTh1 với độ dài dự báo 96:

```bash
bash scripts/Etth1/etth1_96.sh
```

Script này cần file dữ liệu `dataset/ETTh1.csv` và mặc định chạy trên CPU.

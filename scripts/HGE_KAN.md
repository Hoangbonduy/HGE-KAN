# HGE_KAN blocks 1-2

`models/HGE_KAN.py` is discovered automatically by `Exp_Basic` and selected with
`--model HGE_KAN`. It reuses affine `layers.StandardNorm.Normalize` (RevIN).
Statistics are computed per sample/channel over time, and each forecast is
inverted immediately using its own input window statistics.

Architecture: RevIN -> shared Conv1d(1,8,5,stride=4,padding=2) -> GELU ->
AdaptiveAvgPool1d(16) -> Flatten -> Linear(128,16) -> shared Linear(16,pred_len)
-> transpose -> RevIN inverse. No channel mixing or later HGE/KAN blocks.
`enc_in` and `pred_len` come from config. For 7 channels / 96 steps:
14 RevIN + 48 convolution + 2064 encoder projection + 1632 head = 3758 parameters.

Run from the repository root in conda environment `cawkan2`:

```bash
conda activate cawkan2
python -m unittest discover -s tests -p test_hge_kan.py -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run.py \
  --task_name long_term_forecast --is_training 1 \
  --model_id HGE_KAN_CPU_smoke --model HGE_KAN \
  --data ETTh1 --root_path ./dataset --data_path ETTh1.csv --features M \
  --seq_len 512 --label_len 48 --pred_len 96 --enc_in 7 \
  --batch_size 4 --num_workers 0 --train_epochs 1 --itr 1 --no_use_gpu
```

The real-data test requires `dataset/ETTh1.csv`, uses the repo data provider,
optimizer, criterion and validation method, and reports a blocked skip if the CSV
is missing. All tests run on CPU. The final smoke loop trains for at least 10 s.
The CLI command runs one full epoch, followed by validation and test evaluation.
Benchmark utilities are optional for ordinary forecasting; existing benchmark
hooks remain active when their modules are installed.

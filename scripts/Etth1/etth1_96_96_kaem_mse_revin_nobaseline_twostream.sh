#!/usr/bin/env bash
set -euo pipefail
# Channel-independent: raw RevIN bands, shared affine/scales, no C-LoRA.
model_name=MultiScaleSpectralKAEM_MSE_RevIN_nobaseline
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../run_hge_kan_directml.sh" --runner run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_96_RevIN_affine_nobaseline_twostream_ci_rawbands_splitdc_a4dcres_cq0.5_wu3_reset_lr0.001 \
  --model "$model_name" \
  --data ETTh1 \
  --seed 2021 \
  --normalization RevIN \
  --revin_affine \
  --active_bands 5 \
  --basis_type legendre \
  --legendre_degree 2 \
  --conditioner_type two_stream \
  --core_quad 0.5 \
  --trend_lora_rank 0 \
  --trend_split_dc \
  --trend_dc_lora_rank 0 \
  --use_a4_dc_energy_res \
  --day_lora_rank 0 \
  --trend_weight_decay 0.05 \
  --trend_dc_weight_decay 0.08 \
  --warmup_epochs 3 \
  --phase2_lr_scale 0.5 \
  --reset_cosine_phase2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des Exp \
  --itr 1 \
  --train_epochs 30 \
  --patience 10 \
  --batch_size 64 \
  --learning_rate 0.001 \
  --weight_decay 0.01 \
  --lradj cosine \
  --gpu_type directml \
  --use_gpu 1 \
  --gpu 0 "$@"

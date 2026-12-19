#!/usr/bin/env bash
set -euo pipefail
# Train a fresh CI TwoStream backbone, then fit per-channel residual Ridge.
model_name=MultiScaleSpectralKAEM_MSE_RevIN_nobaseline
model_id=ETTh2_96_96_twostream_ci_rawbands_per_channel_residual_ridge_fromscratch_cq0.5_wu3_lr0.001
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$repo_root"
output="./checkpoints/long_term_forecast_${model_id}_${model_name}_ETTh2_ftM_sl96_ll0_pl96_Exp_0"
ridge_only=0
if [[ ${1:-} == --ridge-only ]]; then
  ridge_only=1
  shift
fi
if (( ! ridge_only )); then
  if [[ -e "$output" ]]; then
    printf 'Output already exists: %s. Choose a new model_id for a fresh run.\n' "$output" >&2
    exit 1
  fi
  printf 'Stage 1/2: training backbone from scratch\n'
  bash "$(dirname -- "${BASH_SOURCE[0]}")/../run_hge_kan_directml.sh" --runner run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path ETTh2.csv \
    --model_id "$model_id" \
    --model "$model_name" \
    --data ETTh2 \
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
    --output "$output" \
    --validation_only \
    --gpu 0 "$@"

  # A preflight check must not trigger residual fitting.
  for arg in "$@"; do
    if [[ "$arg" == --check-only ]]; then exit 0; fi
  done
else
  if (( $# )); then
    printf 'Use --ridge-only without training arguments.\n' >&2
    exit 1
  fi
fi
printf 'Stage 2/2: fitting per-channel residual Ridge\n' 
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../run_hge_kan_directml.sh" --runner scripts/reproduce_etth2_per_channel_residual_ridge.py \
  --checkpoint "$output" \
  --output "$output/residual_ridge" \
  --batch-size 64 \
  --device directml \
  --gpu 0

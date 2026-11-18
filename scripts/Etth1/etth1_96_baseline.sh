# Lấy đường dẫn gốc
model_name=HGE_KAN_2


# Tạo thư mục logs nếu chưa có
if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --no_use_gpu \
  --model_id HGE_KAN_2_ETTh1_512_96 \
  --model $model_name \
  --data ETTh1 \
  --root_path ./dataset/ \
  --data_path ETTh1.csv \
  --features M \
  --target OT \
  --freq h \
  --seq_len 512 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 16 \
  --n_heads 4 \
  --e_layers 3 \
  --d_layers 1 \
  --d_ff 32 \
  --factor 1 \
  --dropout 0.1 \
  --channel_independence 1 \
  --batch_size 32 \
  --num_workers 0 \
  --learning_rate 0.001 \
  --train_epochs 100 \
  --patience 10 \
  --lradj 'cosine' \
  --pct_start 0.2 \
  --des Exp_HGE_KAN_2

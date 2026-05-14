export CUDA_VISIBLE_DEVICES=2

seq_len=24
label_len=12
model_name=MSGNet

for pred_len in 2 4 6
do
python -u main_zero_vae.py \
    --root_path "/root/gnss_precipitation_dataset/final_data/North_America" \
    --data_path "P095_final.csv" \
    --model $model_name \
    --data Rain_P095 \
    --features MS \
    --individual "else" \
    --freq h \
    --target 'tp' \
    --in_len $seq_len \
    --label_len $label_len \
    --out_len $pred_len \
    --e_layers 2 \
    --d_layers 1 \
    --factor 3 \
    --d_model 64 \
    --d_ff 128 \
    --top_k 5 \
    --conv_channel 32 \
    --skip_channel 32 \
    --batch_size 32 \
    --itr 1 \
    --train_epochs 20 \
    --decomp 1 \
    --patience 20 \

done
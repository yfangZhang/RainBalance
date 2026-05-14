export CUDA_VISIBLE_DEVICES=0

for pred_len in 4 6 8 10 12
do
python main_zero_vae.py \
--model 'TimeKAN' \
--data Rain_B28 \
--in_len 24 \
--label_len 12 \
--out_len $pred_len \
--learning_rate 0.001 \
--batch_size 32 \
--individual "else" \
--root_path "/root/gnss_precipitation_dataset/final_data/North_America" \
--data_path "P095_final.csv" \
--target 'tp' \
--features 'MS' \
--beta 0.1 \
--latent_dim 8 \
--inverse True \
--is_decomp 1 \
--train_epochs 20 \
--down_sampling_window 2 \
--e_layers 3 \
--d_model 16 \
--embed 'timeF' \
--freq 'h' \
--dropout 0.1 \
--use_norm 1 \
--down_sampling_layers 3 \
--begin_order 1
done
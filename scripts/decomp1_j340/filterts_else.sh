export CUDA_VISIBLE_DEVICES=5

for pred_len in 2 4 6
do
python main_zero_vae.py \
--model FilterTS \
--data Rain_P095 \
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
--e_layers 3 \
--d_model 128 \
--quantile 0.9 \
--bandwidth 1 \
--top_K_static_freqs 10 \
--filter_type all \
--factor 5 \
--is_decomp 1 \
--train_epochs 20
done
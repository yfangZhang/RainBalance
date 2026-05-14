export CUDA_VISIBLE_DEVICES=6
# 4 6 8 10 
for pred_len in 12
do
python main_zero_vae.py \
--model TimeMixer \
--data Rain \
--in_len 24 \
--label_len 12 \
--out_len $pred_len \
--learning_rate 0.001 \
--batch_size 32 \
--individual "c" \
--root_path "./datasets/rain" \
--data_path "JFNG_data_15min.csv" \
--target 'tp' \
--features 'MS' \
--beta 0.1 \
--latent_dim 8 \
--inverse True \
--num_kernels 6 \
--top_k 5 \
--is_decomp 0 \
--down_sampling_method avg \
--train_epochs 50 \
--channel_independence 0
done
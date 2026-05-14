export CUDA_VISIBLE_DEVICES=6

for pred_len in 4 6 8 10 12
do
python main_zero_vae.py \
--model Informer \
--data Rain \
--in_len 24 \
--label_len 12 \
--out_len $pred_len \
--learning_rate 0.001 \
--batch_size 32 \
--individual "else" \
--root_path "./datasets/rain" \
--data_path "JFNG_data_15min.csv" \
--target 'tp' \
--features 'MS' \
--beta 0.1 \
--latent_dim 8 \
--inverse True \
--num_blocks 2 \
--num_heads 4 \
--e_layers 3 \
--d_layers 3 \
--factor 5 \
--is_decomp 0 \
--train_epochs 20
done
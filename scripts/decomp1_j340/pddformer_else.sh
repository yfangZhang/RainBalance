export CUDA_VISIBLE_DEVICES=1

for pred_len in 4 6 8 10 12
do
python main_zero_vae.py \
--model PPDformer \
--data Rain_B28 \
--in_len 24 \
--label_len 12 \
--factor 5 \
--out_len $pred_len \
--learning_rate 0.001 \
--batch_size 32 \
--individual "else" \
--root_path "./datasets/wuhan_station" \
--data_path "B28.csv" \
--target 'tp' \
--features 'MS' \
--beta 0.1 \
--latent_dim 8 \
--inverse True \
--patchW 2 \
--strideH 1 \
--strideW 2 \
--patchH 2 \
--attention 1 \
--is_decomp 1 \
--train_epochs 20
done
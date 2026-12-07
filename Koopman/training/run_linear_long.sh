#!/bin/bash
# Koopman/training:  bash run_linear_long.sh
# create 2 linear models with long horizon and compared to bilinear
set -e
cd "$(dirname "$0")"

# (a) train linear  (zero-control:  2000)
(cd linear_authors && python3 training.py --data ../../data/short_horizon/Fx_31_2000_123_zero_control.npy \
    --rows 31 --batch_size 128 --out_dir linear_out_31)

# (b) linear training same curriculum as bilinear where you learn B_g from data
python3 cck_linear.py --norm norm.npz --data ../data/Fx_31_50001_0_file0.npy --bg_mode free --epochs 150 --tag cck_free

python3 compare_models.py --norm norm.npz --data ../data/Fx_31_50001_0_file0.npy \
  bilinear=model_150.pt \
  linear_2step=linear_authors/linear_out/model.pt,raw \
  linear_authors_31=linear_authors/linear_out_31/model.pt,raw \
  cck_free=cck_free.pt | tee compare_long.txt

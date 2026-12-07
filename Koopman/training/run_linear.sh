#!/bin/bash
# Koopman/training :  bash run_linear.sh
# 1) train linear model  2) bilinear comparison

set -e
cd "$(dirname "$0")"

(cd linear_authors && python3 training.py --data ../../data/short_horizon/Fx_31_2000_123_zero_control.npy)

python3 compare_models.py --norm norm.npz --data ../data/Fx_31_50001_0_file0.npy \
  bilinear=model_150.pt \
  linear=linear_authors/linear_out/model.pt,raw \
  linear_analytic=linear_authors/linear_out/model.pt,raw,analytic | tee compare_result.txt

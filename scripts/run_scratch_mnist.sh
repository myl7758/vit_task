#!/usr/bin/env bash
set -e
python train_scratch.py --config configs/scratch_mnist.yaml
python analyze_curves.py --root results/scratch_mnist --out_dir reports/generated_curve_analysis/scratch_mnist

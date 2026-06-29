#!/usr/bin/env bash
set -e
python train_scratch.py --config configs/scratch_cifar10.yaml
python analyze_curves.py --root results/scratch_cifar10 --out_dir reports/generated_curve_analysis/scratch_cifar10

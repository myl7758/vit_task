#!/usr/bin/env bash
set -e
python finetune_timm.py --config configs/finetune_cifar10.yaml
python analyze_curves.py --root results/finetune_timm --out_dir reports/generated_curve_analysis/finetune_timm

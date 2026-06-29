#!/usr/bin/env bash
set -e
python ablate_pos_encoding.py --config configs/ablation_pos_encoding.yaml
python analyze_curves.py --root results/ablation_pos_encoding --out_dir reports/generated_curve_analysis/pos_ablation

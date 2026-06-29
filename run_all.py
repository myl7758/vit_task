"""Convenience runner for the full assignment.

Typical usage:
  python run_all.py --mode scratch
  python run_all.py --mode ablation
  python run_all.py --mode finetune
  python run_all.py --mode all
"""
from __future__ import annotations

import argparse

from ablate_pos_encoding import run as run_ablation
from analyze_curves import analyze
from finetune_timm import run as run_finetune
from train_scratch import run as run_scratch


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["scratch", "finetune", "ablation", "analyze", "all"], default="all")
    args = parser.parse_args()

    if args.mode in ["scratch", "all"]:
        run_scratch("configs/scratch_cifar10.yaml")
    if args.mode in ["finetune", "all"]:
        run_finetune("configs/finetune_cifar10.yaml")
    if args.mode in ["ablation", "all"]:
        run_ablation("configs/ablation_pos_encoding.yaml")
    if args.mode in ["analyze", "all"]:
        analyze("results", "reports/generated_curve_analysis")

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

from train_scratch import run as train_scratch_run
from vit_course.utils import ensure_dir, save_json


def run(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_out = Path(cfg.get("out_dir", "results/ablation_pos_encoding"))
    ensure_dir(base_out)
    summaries = []
    for use_pos in [True, False]:
        trial = copy.deepcopy(cfg)
        trial["model"]["use_pos_embed"] = use_pos
        trial["out_dir"] = str(base_out / ("with_pos_encoding" if use_pos else "without_pos_encoding"))
        tmp_cfg = base_out / ("tmp_with_pos.yaml" if use_pos else "tmp_without_pos.yaml")
        with tmp_cfg.open("w", encoding="utf-8") as f:
            yaml.safe_dump(trial, f, allow_unicode=True, sort_keys=False)
        summary = train_scratch_run(str(tmp_cfg))
        summary["use_pos_embed"] = use_pos
        summaries.append(summary)
    save_json({"experiments": summaries}, base_out / "comparison_summary.json")
    print("positional encoding ablation:", summaries)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Controlled ablation: with vs without positional encoding.")
    parser.add_argument("--config", type=str, default="configs/ablation_pos_encoding.yaml")
    args = parser.parse_args()
    run(args.config)

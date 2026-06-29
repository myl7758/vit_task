from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd


def _read_csvs(root: Path) -> Dict[str, pd.DataFrame]:
    items = {}
    for csv_path in root.rglob("metrics.csv"):
        name = str(csv_path.parent.relative_to(root))
        df = pd.read_csv(csv_path)
        if not df.empty:
            items[name] = df
    return items


def _plot_metric(items: Dict[str, pd.DataFrame], metric: str, out_path: Path, title: str) -> None:
    plt.figure(figsize=(8, 5))
    for name, df in items.items():
        if metric in df.columns:
            plt.plot(df["epoch"], df[metric], label=name)
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def _describe_curve(df: pd.DataFrame) -> str:
    best_val_acc = float(df["val_acc"].max()) if "val_acc" in df else float("nan")
    best_epoch = int(df.loc[df["val_acc"].idxmax(), "epoch"]) if "val_acc" in df else -1
    final_train_acc = float(df["train_acc"].iloc[-1])
    final_val_acc = float(df["val_acc"].iloc[-1])
    final_train_loss = float(df["train_loss"].iloc[-1])
    final_val_loss = float(df["val_loss"].iloc[-1])
    gap = final_train_acc - final_val_acc
    if gap > 0.08 and final_val_loss > float(df["val_loss"].min()) * 1.05:
        state = "后期出现过拟合迹象：训练准确率继续提升，但验证准确率增长放缓或验证损失回升。"
    elif final_val_acc >= best_val_acc - 0.01:
        state = "曲线整体较稳定：训练/验证准确率同步上升，末期接近最佳验证结果。"
    else:
        state = "末期存在轻微波动：最佳验证结果出现在中间轮次，建议使用 best checkpoint。"
    return (
        f"最佳验证准确率 {best_val_acc:.4f} 出现在第 {best_epoch} 轮；"
        f"最终 train/val acc = {final_train_acc:.4f}/{final_val_acc:.4f}，"
        f"最终 train/val loss = {final_train_loss:.4f}/{final_val_loss:.4f}。{state}"
    )


def analyze(root: str, out_dir: str) -> Path:
    root = Path(root)
    out_dir = Path(out_dir)
    items = _read_csvs(root)
    if not items:
        raise FileNotFoundError(f"No metrics.csv found under {root}")
    _plot_metric(items, "train_loss", out_dir / "train_loss.png", "Training Loss")
    _plot_metric(items, "val_loss", out_dir / "val_loss.png", "Validation Loss")
    _plot_metric(items, "train_acc", out_dir / "train_acc.png", "Training Accuracy")
    _plot_metric(items, "val_acc", out_dir / "val_acc.png", "Validation Accuracy")

    rows = []
    lines = ["# 训练曲线自动分析\n"]
    for name, df in items.items():
        desc = _describe_curve(df)
        rows.append({
            "experiment": name,
            "best_val_acc": float(df["val_acc"].max()),
            "best_epoch": int(df.loc[df["val_acc"].idxmax(), "epoch"]),
            "final_train_acc": float(df["train_acc"].iloc[-1]),
            "final_val_acc": float(df["val_acc"].iloc[-1]),
            "final_train_loss": float(df["train_loss"].iloc[-1]),
            "final_val_loss": float(df["val_loss"].iloc[-1]),
        })
        lines.append(f"## {name}\n\n{desc}\n")
    summary_df = pd.DataFrame(rows).sort_values("best_val_acc", ascending=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "curve_summary.csv", index=False)
    report_path = out_dir / "curve_analysis.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot and analyze Loss/Acc curves from metrics.csv files.")
    parser.add_argument("--root", type=str, default="results")
    parser.add_argument("--out_dir", type=str, default="reports/generated_curve_analysis")
    args = parser.parse_args()
    report = analyze(args.root, args.out_dir)
    print(f"analysis report saved to {report}")

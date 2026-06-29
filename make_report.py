from __future__ import annotations

import json
from pathlib import Path


def load_json(path: str | Path):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_summary(summary):
    if not summary:
        return "未运行"
    return (
        f"best_epoch={summary.get('best_epoch')}, "
        f"best_val_acc={summary.get('best_val_acc', 0):.4f}, "
        f"test_acc={summary.get('test_acc', 0):.4f}, "
        f"test_loss={summary.get('test_loss', 0):.4f}"
    )


def main():
    scratch = load_json("results/scratch_cifar10/summary.json") or load_json("results/scratch_mnist/summary.json")
    finetune = load_json("results/finetune_timm/comparison_summary.json")
    ablation = load_json("results/ablation_pos_encoding/comparison_summary.json")

    lines = []
    lines.append("# Vision Transformer 课程作业报告\n")
    lines.append("## 1. 从零复现与训练\n")
    lines.append("本项目从零实现了一个简化版 Vision Transformer，包括 Patch Embedding、Class Token、多头自注意力、MLP、残差连接、LayerNorm 和可选位置编码。训练脚本为 `train_scratch.py`，默认数据集为 CIFAR-10；也提供 MNIST 配置。\n")
    lines.append(f"实验结果：{fmt_summary(scratch)}\n")
    lines.append("训练过程会记录 `train_loss`、`train_acc`、`val_loss`、`val_acc` 到 `metrics.csv`。运行 `analyze_curves.py` 后会生成训练/验证 Loss 与 Acc 曲线图，以及自动曲线分析报告。\n")

    lines.append("## 2. 预训练模型微调\n")
    lines.append("使用 `timm.create_model(..., pretrained=True)` 加载预训练 ViT/DeiT 权重，并替换分类头到下游数据集类别数。默认下游任务为 CIFAR-10，也提供 CIFAR-100 配置。控制变量包括数据划分、训练轮数、优化器和输入尺寸；变化项为模型/预训练权重。\n")
    if finetune and finetune.get("experiments"):
        lines.append("| 模型 | pretrained | best_epoch | best_val_acc | test_acc |\n|---|---:|---:|---:|---:|\n")
        for e in finetune["experiments"]:
            lines.append(f"| {e['model_name']} | {e['pretrained']} | {e['best_epoch']} | {e['best_val_acc']:.4f} | {e['test_acc']:.4f} |\n")
    else:
        lines.append("实验结果：未运行。运行 `python finetune_timm.py --config configs/finetune_cifar10.yaml` 后自动生成对比表。\n")
    lines.append("预期现象：预训练模型通常比随机初始化收敛更快、验证准确率更高；DeiT 类权重经过蒸馏训练，常在小数据集微调中表现更稳。最终差异仍受训练轮数、输入分辨率、数据增强和学习率影响。\n")

    lines.append("## 3. 位置编码的作用\n")
    lines.append("消融脚本为 `ablate_pos_encoding.py`。实验仅改变 `use_pos_embed`，保持数据集、随机种子、网络规模、训练轮数、优化器、batch size 和增强方式完全一致。\n")
    if ablation and ablation.get("experiments"):
        lines.append("| use_pos_embed | best_epoch | best_val_acc | test_acc |\n|---:|---:|---:|---:|\n")
        for e in ablation["experiments"]:
            lines.append(f"| {e['use_pos_embed']} | {e['best_epoch']} | {e['best_val_acc']:.4f} | {e['test_acc']:.4f} |\n")
    else:
        lines.append("实验结果：未运行。运行 `python ablate_pos_encoding.py --config configs/ablation_pos_encoding.yaml` 后自动生成对比表。\n")
    lines.append("理论解释：没有位置编码时，Transformer 编码器对 patch token 的排列具有置换等变性；Class Token 聚合到的是近似“patch 集合/袋”的信息，而不是带有空间坐标的结构信息。PatchEmbedding 仍保留每个 patch 内部的局部像素结构，因此模型仍可能学习颜色、纹理或局部形状统计，在 MNIST/CIFAR-10 上可以正常训练，但难以区分依赖全局空间布局的类别，通常表现为验证准确率下降、收敛速度变慢或泛化差距扩大。\n")

    lines.append("## 4. Loss/Acc 曲线分析要点\n")
    lines.append("曲线分析关注三点：第一，训练 Loss 是否持续下降，判断优化是否有效；第二，训练 Acc 与验证 Acc 是否同步上升，判断是否收敛；第三，训练/验证曲线是否分叉，判断是否过拟合。若训练 Acc 继续上升但验证 Acc 停滞甚至下降，同时验证 Loss 回升，则应采用 best checkpoint、增强正则化或减少训练轮数。\n")
    lines.append("## 5. 复现实验命令\n")
    lines.append("```bash\nconda env create -f environment.yml\nconda activate vit-course\n# 或：pip install -r requirements.txt\npython smoke_test.py\npython train_scratch.py --config configs/scratch_cifar10.yaml\npython finetune_timm.py --config configs/finetune_cifar10.yaml\npython ablate_pos_encoding.py --config configs/ablation_pos_encoding.yaml\npython analyze_curves.py --root results --out_dir reports/generated_curve_analysis\npython make_report.py\n```\n")

    out = Path("reports/final_report.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(lines), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()

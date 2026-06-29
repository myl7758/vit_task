# ViT 课程作业项目

本项目覆盖课程作业三部分：

1. 从零实现简单 Vision Transformer，并在 MNIST / CIFAR-10 上端到端训练。
2. 使用 `timm` 加载预训练 ViT/DeiT 权重，在 CIFAR-10 / CIFAR-100 下游任务上微调，并对比不同预训练权重或随机初始化的差异。
3. 设计位置编码消融实验，验证完全去掉 Positional Encoding 后模型是否还能正常工作，并给出理论解释。

> 说明：本压缩包不包含 MNIST/CIFAR 数据集和 timm 预训练权重。首次运行时，脚本会通过 torchvision/timm 自动下载。若服务器不能联网，请提前手动放置数据集或预训练权重缓存。

## 1. 环境配置

### 方式 A：conda

```bash
conda env create -f environment.yml
conda activate vit-course
```

### 方式 B：pip

```bash
python -m venv .venv
# Linux/Mac
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

建议使用 GPU。CPU 也能运行，但训练时间会明显增加。

## 2. 项目结构

```text
vit_course_project/
├── configs/                         # 实验配置
│   ├── scratch_mnist.yaml
│   ├── scratch_cifar10.yaml
│   ├── finetune_cifar10.yaml
│   ├── finetune_cifar100.yaml
│   └── ablation_pos_encoding.yaml
├── vit_course/
│   ├── data.py                       # MNIST/CIFAR 数据加载与增强
│   ├── utils.py                      # 日志、指标、随机种子、checkpoint
│   └── models/vit_scratch.py         # 从零实现的 SimpleViT
├── train_scratch.py                  # 从零训练 ViT
├── finetune_timm.py                  # timm 预训练模型微调
├── ablate_pos_encoding.py            # 位置编码消融实验
├── analyze_curves.py                 # Loss/Acc 曲线绘图与自动分析
├── make_report.py                    # 汇总结果并生成最终报告
├── run_all.py                        # 一键运行入口
├── smoke_test.py                     # 离线形状测试
├── reports/课程报告_说明版.md
├── requirements.txt
└── environment.yml
```

## 3. 快速检查

```bash
python smoke_test.py
```

输出 `smoke test passed` 表示从零 ViT 的前向传播正常。

## 4. 实验一：从零复现与训练

### CIFAR-10 默认实验

```bash
python train_scratch.py --config configs/scratch_cifar10.yaml
```

### MNIST 实验

```bash
python train_scratch.py --config configs/scratch_mnist.yaml
```

训练结果保存在：

```text
results/scratch_cifar10/
├── metrics.csv       # 每轮 train/val loss 和 acc
├── best.pt           # 验证集最佳模型
├── run_meta.json
└── summary.json      # best epoch、best val acc、test acc
```

## 5. 实验二：timm 预训练模型微调

默认在 CIFAR-10 上对比：

- `vit_tiny_patch16_224` + 预训练
- `deit_tiny_patch16_224` + 预训练
- `vit_tiny_patch16_224` + 随机初始化

运行：

```bash
python finetune_timm.py --config configs/finetune_cifar10.yaml
```

CIFAR-100：

```bash
python finetune_timm.py --config configs/finetune_cifar100.yaml
```

若某个 timm 模型名不可用，可查看当前版本支持的模型：

```bash
python -c "import timm; print(timm.list_models('*vit*tiny*'))"
```

## 6. 实验三：位置编码消融

```bash
python ablate_pos_encoding.py --config configs/ablation_pos_encoding.yaml
```

该脚本会自动运行两组实验：

- `use_pos_embed=True`
- `use_pos_embed=False`

除位置编码外，其余超参数保持一致。

## 7. 绘制并分析 Loss/Acc 曲线

对全部结果统一分析：

```bash
python analyze_curves.py --root results --out_dir reports/generated_curve_analysis
```

会生成：

```text
reports/generated_curve_analysis/
├── train_loss.png
├── val_loss.png
├── train_acc.png
├── val_acc.png
├── curve_summary.csv
└── curve_analysis.md
```

也可以只分析某个实验目录：

```bash
python analyze_curves.py --root results/ablation_pos_encoding --out_dir reports/generated_curve_analysis/pos_ablation
```

## 8. 生成最终报告

```bash
python make_report.py
```

输出：

```text
reports/final_report.md
```

该报告会自动读取 `summary.json` 和 `comparison_summary.json`，填入训练结果表；若尚未运行实验，则对应位置显示“未运行”。

## 9. 一键运行

```bash
python run_all.py --mode all
```

也可以分阶段运行：

```bash
python run_all.py --mode scratch
python run_all.py --mode finetune
python run_all.py --mode ablation
python run_all.py --mode analyze
```

## 10. 作业结论写作要点

- 从零 ViT 可以在 MNIST/CIFAR-10 上收敛，但相比 CNN 更依赖数据量、增强和正则化。
- 预训练 ViT 微调通常比随机初始化更快收敛，最终验证准确率也更高。
- 完全去掉位置编码后，模型仍可训练，但会退化为近似“bag of patches”的分类器；它能利用局部 patch 内容统计，但难以建模全局空间布局，因此通常准确率下降。

# 训练曲线自动分析

## scratch_cifar10

最佳验证准确率 0.8076 出现在第 65 轮；最终 train/val acc = 0.8690/0.8028，最终 train/val loss = 0.3702/0.6379。曲线整体较稳定：训练/验证准确率同步上升，末期接近最佳验证结果。

## scratch_mnist

最佳验证准确率 0.9703 出现在第 26 轮；最终 train/val acc = 0.9570/0.9685，最终 train/val loss = 0.1370/0.1000。曲线整体较稳定：训练/验证准确率同步上升，末期接近最佳验证结果。

## finetune_timm_local_weights/vit_tiny_patch16_224_local_pretrained

最佳验证准确率 0.9756 出现在第 8 轮；最终 train/val acc = 0.9984/0.9724，最终 train/val loss = 0.5073/0.5689。曲线整体较稳定：训练/验证准确率同步上升，末期接近最佳验证结果。

## finetune_timm_local_weights/deit_tiny_patch16_224_local_pretrained

最佳验证准确率 0.9654 出现在第 9 轮；最终 train/val acc = 0.9969/0.9648，最终 train/val loss = 0.5102/0.5874。曲线整体较稳定：训练/验证准确率同步上升，末期接近最佳验证结果。

## finetune_timm_local_weights/vit_tiny_patch16_224_scratch

最佳验证准确率 0.6516 出现在第 10 轮；最终 train/val acc = 0.6760/0.6516，最终 train/val loss = 1.2120/1.2616。曲线整体较稳定：训练/验证准确率同步上升，末期接近最佳验证结果。

## ablation_pos_encoding/with_pos_encoding

最佳验证准确率 0.8076 出现在第 65 轮；最终 train/val acc = 0.8690/0.8028，最终 train/val loss = 0.3702/0.6379。曲线整体较稳定：训练/验证准确率同步上升，末期接近最佳验证结果。

## ablation_pos_encoding/without_pos_encoding

最佳验证准确率 0.7400 出现在第 79 轮；最终 train/val acc = 0.7986/0.7372，最终 train/val loss = 0.5664/0.7997。曲线整体较稳定：训练/验证准确率同步上升，末期接近最佳验证结果。

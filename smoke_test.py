"""Fast offline smoke test for model shapes. It does not train on MNIST/CIFAR."""
import torch
from vit_course.models.vit_scratch import SimpleViT, ViTConfig


def main():
    model = SimpleViT(ViTConfig(img_size=32, patch_size=4, in_chans=3, num_classes=10, embed_dim=64, depth=2, num_heads=4))
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    assert y.shape == (2, 10), y.shape
    model_no_pos = SimpleViT(ViTConfig(img_size=32, patch_size=4, in_chans=3, num_classes=10, embed_dim=64, depth=2, num_heads=4, use_pos_embed=False))
    y2 = model_no_pos(x)
    assert y2.shape == (2, 10), y2.shape
    print("smoke test passed")


if __name__ == "__main__":
    main()

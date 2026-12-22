import torch
import torch.nn as nn
import torch.fft as fft
from einops import repeat, rearrange

from SF2Net.vit import ViT


class FFTLowPassViTRebuild(nn.Module):
    """
    全局分支：FFT可学习低通滤波 + ViT全局建模，重建回图像
    Input:  (B, 1, 128, 128)  单通道掌纹图像
    Output: (B, 1, 128, 128)  经过频域低通+ViT处理后的图像
    """
    def __init__(
        self,
        image_size=128,
        patch_size=16,
        channels=1,
        depth=2,
        heads=16,
        dim=128,
        dim_for_head=64,
        dim_for_mlp=256,
        dropout=0.1,
        emb_dropout=0.1,
        pool="cls"
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.channels = channels

        assert image_size % patch_size == 0, "image_size must divisible by patch_size"
        self.num_patches = (image_size // patch_size) ** 2

        # -------- 可学习FFT低通掩码 --------
        # 2D‑FFT输出尺寸 (H,W) = (128,128)，复数掩码，sigmoid约束0~1
        self.lowpass_mask = nn.Parameter(torch.randn(1, 1, image_size, image_size))

        # -------- 实例化你原始的ViT，num_classes无实际使用，传占位值 --------
        self.vit = ViT(
            image_size=image_size,
            patch_size=patch_size,
            channels=channels,
            num_classes=1,  # 占位，本模块不分类
            depth=depth,
            heads=heads,
            dim=dim,
            dim_for_head=dim_for_head,
            dim_for_mlp=dim_for_mlp,
            pool=pool,
            dropout=dropout,
            emb_dropout=emb_dropout
        )

        # -------- ViT输出序列重建回图像空间 --------
        # patch维度：dim → patch_size*patch_size*channels，用于还原像素
        self.patch_rebuild = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, patch_size * patch_size * channels)
        )

    def forward(self, x):
        """
        x: torch.Tensor [B, 1, 128, 128]
        return: torch.Tensor [B, 1, 128, 128]
        """
        B, C, H, W = x.shape
        assert H == self.image_size and W == self.image_size

        # ========== Step1: 2D‑FFT + 可学习低通掩码 ==========
        x_fft = fft.fftshift(fft.fft2(x))
        mask = torch.sigmoid(self.lowpass_mask)   # 约束 [0,1]
        x_fft_low = x_fft * mask
        x_low = fft.ifft2(fft.ifftshift(x_fft_low)).real  # 取实部回到空间域

        # ========== Step2: 送入ViT，得到序列输出 [B, num_patches+1, dim] ==========
        vit_out = self.vit(x_low)   # [B, 1+num_patches, dim]

        # 丢弃cls token，只取patch tokens: [B, num_patches, dim]
        patch_tokens = vit_out[:, 1:, :]

        # ========== Step3: 将patch token序列重建为图像 ==========
        # [B, num_patches, dim] -> [B, num_patches, p1*p2*c]
        patches_pixel = self.patch_rebuild(patch_tokens)

        # reshape回图像：einops等价：b (h w) (p1 p2 c) -> b c (h p1) (w p2)
        out = rearrange(
            patches_pixel,
            "b (h w) (p1 p2 c) -> b c (h p1) (w p2)",
            h=self.image_size // self.patch_size,
            w=self.image_size // self.patch_size,
            p1=self.patch_size,
            p2=self.patch_size,
            c=self.channels
        )
        return out

def main():
    """
    测试主函数：验证FFTLowPassViTRebuild模块
    1. 校验输入输出尺寸
    2. 测试前向传播
    3. 测试反向传播梯度可计算
    """
    import torch
    import torch.nn as nn
    from einops import repeat, rearrange
    from SF2Net.vit import ViT

    # 实例化模块
    model = FFTLowPassViTRebuild(
        image_size=128,
        patch_size=16,
        channels=1,
        depth=2,
        heads=16,
        dim=128,
        dim_for_head=64,
        dim_for_mlp=256,
        dropout=0.1,
        emb_dropout=0.1,
        pool="cls"
    )

    # 构造模拟掌纹输入 batch_size=2, [B, C, H, W] = [2,1,128,128]
    batch_size = 2
    x = torch.randn(batch_size, 1, 128, 128)

    # 前向传播
    y = model(x)
    print(f"输入shape: {x.shape}")
    print(f"输出shape: {y.shape}")

    # 校验维度
    assert y.shape == torch.Size([batch_size, 1, 128, 128]), f"输出维度错误，得到{y.shape}"
    print("✅ 维度校验通过")

    # 测试反向传播（梯度可回传）
    loss = y.sum()
    loss.backward()

    # 判断参数是否存在梯度
    grad_ok = True
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is None:
            print(f"⚠️ 参数 {name} 梯度为None")
            grad_ok = False
    if grad_ok:
        print("✅ 反向传播梯度校验通过")

    print("\n全部测试完成，模块运行正常。")


if __name__ == "__main__":
    main()

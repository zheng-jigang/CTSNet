import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torchvision import models

# --- ArcFace 头：统一使用 model/heads.py 的唯一实现（s=30, m=0.5, easy_margin=False）
try:
    from .heads import ArcMarginProduct, make_arcface
except ImportError:                                   # 以顶层模块方式导入时
    from heads import ArcMarginProduct, make_arcface   # noqa: F401


class ResNet18(nn.Module):
    def __init__(self, num_classes=600):
        super().__init__()
        backbone = models.resnet18(weights=None)
        feat_dim = 512
        # 修改第一层卷积适配单通道1×128×128
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # 替换fc层输出feat_dim
        backbone.fc = nn.Linear(512, feat_dim)
        self.backbone = backbone
        self.arclayer = make_arcface(feat_dim, num_classes)

    def forward(self, x, labels=None):
        feat = self.backbone(x)
        logits = self.arclayer(feat, labels)
        return logits, feat

    def get_embedding(self, x):
        """评估用，输出L2归一化特征向量"""
        with torch.no_grad():
            feat = self.backbone(x)
            feat = F.normalize(feat, p=2, dim=1)
        return feat


class VGG16(nn.Module):
    def __init__(self,  num_classes=600):
        super().__init__()
        backbone = models.vgg16(weights=None)
        feat_dim = 512
        # 修改vgg第一层，3通道→单通道
        backbone.features[0] = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1)
        # 替换vgg分类头，输出feat_dim
        backbone.classifier[6] = nn.Linear(4096, feat_dim)
        self.backbone = backbone
        self.arclayer = make_arcface(feat_dim, num_classes)

    def forward(self, x, labels=None):
        feat = self.backbone(x)
        logits = self.arclayer(feat, labels)
        return logits, feat

    def get_embedding(self, x):
        """评估用，输出L2归一化特征向量"""
        with torch.no_grad():
            feat = self.backbone(x)
            feat = F.normalize(feat, p=2, dim=1)
        return feat


if __name__ == "__main__":
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("==== Test ResNet18 ====")
    resnet_model = ResNet18(feat_dim=512, num_classes=600).to(DEVICE)
    resnet_model.eval()
    dummy = torch.randn(4, 1, 128, 128).to(DEVICE)
    with torch.no_grad():
        logits, feat = resnet_model(dummy)
        emb = resnet_model.get_embedding(dummy)
    print(f"logits shape: {logits.shape}")
    print(f"fc raw feat shape: {feat.shape}")
    print(f"normalized embedding shape: {emb.shape}\n")

    print("==== Test VGG16 ====")
    vgg_model = VGG16(feat_dim=512, num_classes=600).to(DEVICE)
    vgg_model.eval()
    with torch.no_grad():
        logits, feat = vgg_model(dummy)
        emb = vgg_model.get_embedding(dummy)
    print(f"logits shape: {logits.shape}")
    print(f"fc raw feat shape: {feat.shape}")
    print(f"normalized embedding shape: {emb.shape}")
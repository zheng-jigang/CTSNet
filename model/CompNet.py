import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter

# --- ArcFace 头：统一使用 model/heads.py 的唯一实现（s=30, m=0.5, easy_margin=False）
try:
    from .heads import ArcMarginProduct, make_arcface
except ImportError:                                   # 以顶层模块方式导入时
    from heads import ArcMarginProduct, make_arcface   # noqa: F401


class GaborConv2d(nn.Module):
    '''
    Learnable Gabor Convolution (LGC) layer
    channel_in must be 1
    '''
    def __init__(self, channel_in, channel_out, kernel_size, stride=1, padding=0, init_ratio=1):
        super(GaborConv2d, self).__init__()
        assert channel_in == 1
        self.channel_in = channel_in
        self.channel_out = channel_out
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.init_ratio = init_ratio if init_ratio > 0 else 1.0

        self._SIGMA = 9.2 * self.init_ratio
        self._FREQ = 0.057 / self.init_ratio
        self._GAMMA = 2.0

        self.gamma = nn.Parameter(torch.FloatTensor([self._GAMMA]), requires_grad=True)
        self.sigma = nn.Parameter(torch.FloatTensor([self._SIGMA]), requires_grad=True)
        self.theta = nn.Parameter(torch.FloatTensor(torch.arange(0, channel_out).float()) * math.pi / channel_out, requires_grad=False)
        self.f = nn.Parameter(torch.FloatTensor([self._FREQ]), requires_grad=True)
        self.psi = nn.Parameter(torch.FloatTensor([0]), requires_grad=False)
        self.kernel = 0

    def genGaborBank(self, kernel_size, channel_in, channel_out, sigma, gamma, theta, f, psi):
        xmax = kernel_size // 2
        ymax = kernel_size // 2
        xmin = -xmax
        ymin = -ymax
        ksize = xmax - xmin + 1
        y_0 = torch.arange(ymin, ymax + 1).float()
        x_0 = torch.arange(xmin, xmax + 1).float()

        y = y_0.view(1, -1).repeat(channel_out, channel_in, ksize, 1)
        x = x_0.view(-1, 1).repeat(channel_out, channel_in, 1, ksize)
        x = x.float().to(sigma.device)
        y = y.float().to(sigma.device)

        x_theta = x * torch.cos(theta.view(-1, 1, 1, 1)) + y * torch.sin(theta.view(-1, 1, 1, 1))
        y_theta = -x * torch.sin(theta.view(-1, 1, 1, 1)) + y * torch.cos(theta.view(-1, 1, 1, 1))

        gb = -torch.exp(
            -0.5 * ((gamma * x_theta) ** 2 + y_theta ** 2) / (8 * sigma.view(-1, 1, 1, 1) ** 2)) \
            * torch.cos(2 * math.pi * f.view(-1, 1, 1, 1) * x_theta + psi.view(-1, 1, 1, 1))
        gb = gb - gb.mean(dim=[2, 3], keepdim=True)
        return gb

    def forward(self, x):
        kernel = self.genGaborBank(self.kernel_size, self.channel_in, self.channel_out,
                                   self.sigma, self.gamma, self.theta, self.f, self.psi)
        self.kernel = kernel
        out = F.conv2d(x, kernel, stride=self.stride, padding=self.padding)
        return out


class CompetitiveBlock(nn.Module):
    '''
    CB = LGC + soft-argmax + PPU
    '''
    def __init__(self, channel_in, n_competitor, ksize, stride, padding, init_ratio=1, o1=32, o2=12):
        super(CompetitiveBlock, self).__init__()
        assert channel_in == 1
        self.channel_in = 1
        self.n_competitor = n_competitor
        self.init_ratio = init_ratio

        self.gabor_conv2d = GaborConv2d(channel_in=1, channel_out=n_competitor,
                                        kernel_size=ksize, stride=stride, padding=padding, init_ratio=init_ratio)
        self.a = nn.Parameter(torch.FloatTensor([1]))
        self.b = nn.Parameter(torch.FloatTensor([0]))
        self.argmax = nn.Softmax(dim=1)

        self.conv1 = nn.Conv2d(n_competitor, o1, 5, 1, 0)
        self.maxpool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(o1, o2, 1, 1, 0)

    def forward(self, x):
        x = self.gabor_conv2d(x)
        x = (x - self.b) * self.a
        x = self.argmax(x)
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        return x


class CompNet(nn.Module):
    '''
    原版CompNet: CB1//CB2//CB3 + FC + Dropout + ArcMargin
    对应论文 https://ieeexplore.ieee.org/document/9512475
    '''
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

        self.cb1 = CompetitiveBlock(channel_in=1, n_competitor=9, ksize=35, stride=3, padding=0, init_ratio=1)
        self.cb2 = CompetitiveBlock(channel_in=1, n_competitor=9, ksize=17, stride=3, padding=0, init_ratio=0.5)
        self.cb3 = CompetitiveBlock(channel_in=1, n_competitor=9, ksize=7, stride=3, padding=0, init_ratio=0.25)

        self.fc = nn.Linear(9708, 512)
        self.drop = nn.Dropout(p=0.25)
        self.arclayer = make_arcface(512, num_classes)

    def forward(self, x, labels=None):
        x1 = self.cb1(x)
        x2 = self.cb2(x)
        x3 = self.cb3(x)

        x1 = x1.view(x1.shape[0], -1)
        x2 = x2.view(x2.shape[0], -1)
        x3 = x3.view(x3.shape[0], -1)
        feat_concat = torch.cat((x1, x2, x3), dim=1)

        x = self.fc(feat_concat)
        x = self.drop(x)
        logits = self.arclayer(x, labels)
        return logits, x

    def get_embedding(self, x):
        """评估脚本调用，输出L2归一化512维特征（等价原getFeatureCode）"""
        with torch.no_grad():
            x1 = self.cb1(x)
            x2 = self.cb2(x)
            x3 = self.cb3(x)

            x1 = x1.view(x1.shape[0], -1)
            x2 = x2.view(x2.shape[0], -1)
            x3 = x3.view(x3.shape[0], -1)
            feat_concat = torch.cat((x1, x2, x3), dim=1)

            x = self.fc(feat_concat)
            x = F.normalize(x, p=2, dim=1)
        return x


if __name__ == "__main__":
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = CompNet(num_classes=600).to(DEVICE)
    model.eval()

    dummy = torch.randn(4, 1, 128, 128).to(DEVICE)
    with torch.no_grad():
        logits, feat = model(dummy)
        emb = model.get_embedding(dummy)
    print(f"logits shape: {logits.shape}")
    print(f"fc raw feat shape: {feat.shape}")
    print(f"normalized embedding shape: {emb.shape}")
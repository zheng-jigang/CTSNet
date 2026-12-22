# -*- coding: utf-8 -*-
"""co3net —— 外部比较基线，与 CompNet / CCNet / SF2Net 同一层级（model/ 根下）

结构：三支 CompetitiveBlock（k=35/17/7, stride=3）→ concat 17328 维
      → fc(17328→4096) → fc1(4096→2048) → 分类头。

两点与其他模型对齐的处理
------------------------
1. **分类头统一**：官方代码里 `self.arclayer = ArcMarginProduct(2048, ...)` 是在
   compnet_official.py 内自己 new 的。这里把它换成 model/heads.py 的
   make_arcface()，s / m / easy_margin 与 CTSNet 及全部消融方案共用同一份配置
   （s=30, m=0.5, easy_margin=False），embedding 维度 2048 保持官方结构不变。
   除这一处替换外，backbone 结构、宽度、激活、dropout 均与官方一致。
2. **接口统一**：forward(x, y) -> (logits, feat)、get_embedding(x) -> 归一化特征，
   与 CTSVariant 一致，train.py / test/evaluate.py 不用分支处理。
   官方只有 getFeatureCode(x)，这里补了 get_embedding 供 Rank-1 / EER 使用。

加载方式：官方实现放在同目录 compnet_official.py，按文件路径加载成独立模块，
不占用 sys.modules 里的常规名字，也不会被 sys.path 上的同名包抢走。
"""
import importlib.util
import sys
from pathlib import Path

import torch.nn as nn

try:                                        # 作为 model.co3net.model 导入
    from ..heads import make_arcface
except ImportError:                          # 兜底：按文件路径/顶层包导入
    from heads import make_arcface           # noqa: F401

_HERE = Path(__file__).resolve().parent
_OFFICIAL = _HERE / "compnet_official.py"

HEAD_IN_FEATURES = 2048      # 官方 fc1 输出维度，头接在它后面


def _load_official():
    name = "co3net_official_compnet"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _OFFICIAL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class CO3Net(nn.Module):
    """官方 backbone + 统一 ArcFace 头，接口与 CTSVariant 对齐。"""

    def __init__(self, num_classes: int):
        super().__init__()
        self.net = _load_official().co3net(num_classes)
        # 唯一的改动：把官方自带的 ArcFace 换成全局统一配置的那一份
        self.net.arclayer = make_arcface(HEAD_IN_FEATURES, num_classes)

    def forward(self, x, y=None):
        return self.net(x, y)

    def get_embedding(self, x):
        return self.net.getFeatureCode(x)

    # 故意不实现 branch_weights：三支 concat 进 FC，没有可解释的融合权重，
    # test/evaluate.py 用 hasattr 探测，没有就不会导出 branch_weights_*.csv。


def build(num_classes=100, **_):
    return CO3Net(num_classes)
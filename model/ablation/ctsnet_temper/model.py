# -*- coding: utf-8 -*-
"""ctsnet_temper 的训练包装

模型实体在 `model/ctsnet_temper.py`（ctsnetold.py + 封装 ACA + 可学习温度 τ），
这里只做两件事：
  1. 按文件路径加载那份实现，避免 `model.ctsnet_temper` 与本包同名互相覆盖；
  2. 把 ArcFace 头换成全局统一实现（model/heads.py，s=30/m=0.5/easy_margin=False）——
     与 ctsnet_orig 的做法一致，state_dict 键名与形状不变，只换一份代码。

生成内容与 ctsnet_orig 的差别只有融合模块里的一个标量 `fusion.log_tau`。
"""

import importlib.util
import sys
from pathlib import Path

try:                                     # 作为 model.ablation.ctsnet_temper 导入
    from ...heads import make_arcface
except ImportError:                      # 兜底：顶层 heads
    from heads import make_arcface


def _load_impl():
    """按路径加载 model/ctsnet_temper.py，只执行一次。"""
    key = "ctsnet_temper_impl"
    if key in sys.modules:
        return sys.modules[key]
    path = next(p for p in Path(__file__).resolve().parents
                if (p / "ctsnet_temper.py").exists()) / "ctsnet_temper.py"
    spec = importlib.util.spec_from_file_location(key, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def build(num_classes, init_tau=1.0):
    net = _load_impl().CTSNet(num_classes, init_tau=init_tau)
    net.arclayer = make_arcface(net.arclayer.in_features, num_classes)
    return net
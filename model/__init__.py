# -*- coding: utf-8 -*-
"""
模型目录

两套东西并存，互不影响：

1. 老工程的基线模型（原样保留）：CCNet / CompNet / sf2net / cnn 等，
   `from model import ccnet, CompNet, SF2Net` 仍可用。

2. 本文消融方案，统一收在 model/ablation/ 下，每个方案一个文件夹：
       model/ablation/<方案名>/model.py                 模型定义，统一暴露 build(num_classes)
       model/ablation/<方案名>/weights/<数据集>_weights/  该方案在该数据集上的权重与日志

   尺度-阶次网格（9 个，含原始；参数量统一对齐到 46.50M）
       ctsnet_orig        L1 M2 S2 + ViT（原生 CTSNet，已有权重，作为基准）
       ctsnet_l1m1s1      全一阶
       ctsnet_l1m1s2      仅小核二阶
       ctsnet_l1m2s1      仅中核二阶
       ctsnet_l2m1s1      仅大核二阶
       ctsnet_l2m1s2      大核 + 小核二阶
       ctsnet_l2m2s1      大核 + 中核二阶
       ctsnet_l2m2s2      全二阶
       ctsnet_novit       L1 M2 S2 去掉 Transformer
    投影宽度由 base.PARAM_TARGET 闭式反推，各变体 /-1% 内对齐（见 README 表）
   融合机制（6 个，结构不变只换融合）
       fusion_equal / fusion_fixed / fusion_chanattn / fusion_mlp / fusion_normmag

   外部比较基线（与 CompNet / CCNet / SF2Net 平级，都在 model/ 根下）
       co3net/    model/co3net/model.py + compnet_official.py（官方 backbone + 统一头）
       CompNet.py / CCNet.py / sf2net.py / cnn.py（resnet18、vgg16）
       权重：model/<基线名>/weights/<数据集>_weights/<基线名>_s<seed>/

3. 分类头唯一：所有方案的 ArcFace 都来自 model/heads.py（s=30, m=0.5, easy_margin=False），
   只有 embedding 维度随架构不同。自检：python test/check_heads.py

用法：
    from model import get_model, list_models, weights_dir
    net = get_model("ctsnet_l1m1s1", num_classes=600)
"""
import importlib
import importlib.util
import json
import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent

# 老工程的 sf2net.py 里有 `from SF2Net.vit import ViT`，
# 需要把 model/ 自己放进 sys.path 才能找到同级的 SF2Net/ 包
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

# 老工程的 sf2net.py 里有 `from SF2Net.vit import ViT`。
# 真正的包在 D:\PythonProject3\ctsnet\model\SF2Net；而 01_code\model\sf2net\
# 只是同名（仅小写）的权重目录，Windows 大小写不敏感会把它当成 SF2Net，
# 导致 `No module named 'SF2Net.vit'`。这里显式把真包注册进 sys.modules。
def _register_sf2net_package():
    if "SF2Net" in sys.modules:
        return
    for cand in (Path(r"D:\PythonProject3\ctsnet\model\SF2Net"),
                 Path(r"D:\PythonProject3\SF2Net\model\SF2Net")):
        if (cand / "vit.py").exists():
            import types
            pkg = types.ModuleType("SF2Net")
            pkg.__path__ = [str(cand)]
            pkg.__package__ = "SF2Net"
            sys.modules["SF2Net"] = pkg
            return


_register_sf2net_package()

# 消融方案的 model.py 习惯写 `from base import ...`（顶层名），而包内是 model.base。
# 若两份各自导入，heads 会被加载两次，ArcMarginProduct 变成两个不同类，
# isinstance 判断、权重加载都会踩坑。这里把顶层名钉到同一个模块对象上。
try:
    from . import base as _base_mod          # noqa: F401
    from . import heads as _heads_mod        # noqa: F401
    sys.modules.setdefault("base", _base_mod)
    sys.modules.setdefault("heads", _heads_mod)
except Exception as _e:                      # 缺 ctsnet.py 时不阻塞其它功能
    _ = _e

# ---------------------------------------------------------------- 老工程基线
try:
    from .CCNet import ccnet            # noqa: F401
except Exception as _e:                  # 缺依赖时不阻塞消融方案的使用
    ccnet = None
try:
    from .CompNet import CompNet        # noqa: F401
except Exception as _e:
    CompNet = None
try:
    from .sf2net import SF2Net          # noqa: F401
except Exception as _e:
    SF2Net = None

__all__ = ["ccnet", "CompNet", "SF2Net", "get_model", "list_models", "describe", "weights_dir"]

# ---------------------------------------------------------------- 消融注册表
REGISTRY = json.loads((_DIR / "registry.json").read_text(encoding="utf-8"))

ALIASES = {
    "ctsnet": "ctsnet_orig",
    "A1_orig": "ctsnet_orig",
    "CTSNet": "ctsnet_orig",
}

ORDER_MODELS = [k for k, v in REGISTRY.items() if v["kind"] == "order"]
FUSION_MODELS = [k for k, v in REGISTRY.items() if v["kind"] == "fusion"]


def list_models(kind=None):
    if kind == "order":
        return ORDER_MODELS
    if kind == "fusion":
        return FUSION_MODELS
    return list(REGISTRY)


def describe(name):
    return REGISTRY.get(ALIASES.get(name, name), {}).get("desc", "")


def _is_ablation(key):
    """本文消融方案（kind = order / fusion）在 model/ablation/ 下，其余基线在 model/ 根下。"""
    return REGISTRY.get(key, {}).get("kind") in ("order", "fusion")


def _resolve_module(key):
    """先找 model.ablation.<key>，再退回老的 model.<key>（兼容未迁移的方案）。"""
    for pkg in (f"model.ablation.{key}", f"model.{key}"):
        try:
            if importlib.util.find_spec(pkg) is not None:
                return pkg
        except (ImportError, ValueError, AttributeError):
            continue
    return None


def get_model(name, num_classes):
    """按方案名构建模型；名字不在注册表则返回 None（由调用方回落到基线）。"""
    key = ALIASES.get(name, name)
    if key not in REGISTRY:
        return None
    pkg = _resolve_module(key)
    if pkg is None:
        raise ModuleNotFoundError(
            f"方案 {key} 已注册但找不到模型包：model/ablation/{key} 或 model/{key}")
    return importlib.import_module(pkg).build(num_classes)


def weights_dir(name, dataset):
    """model/[ablation/]<方案>/weights/<数据集>_weights"""
    key = ALIASES.get(name, name)
    base = _DIR / "ablation" / key if _is_ablation(key) else _DIR / key
    return base / "weights" / f"{dataset}_weights"
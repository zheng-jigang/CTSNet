# -*- coding: utf-8 -*-
"""Model zoo used by the paper.

Two groups live side by side and do not interfere:

1. Compared baselines: ``CompNet.py``, ``CCNet.py``, ``sf2net.py`` (+ the
   vendored ``SF2Net/`` package), ``cnn.py`` (ResNet-18 / VGG-16) and
   ``co3net/``, all with the shared ArcFace head of ``heads.py``.

2. CTSNet and its ablations, one directory per scheme under ``model/ablation``:
       model/ablation/<scheme>/model.py                  exposes build(num_classes)
       model/ablation/<scheme>/weights/<dataset>_weights/ weights and logs

   Submitted model (45.57M parameters at 600 classes, D = 2048, ViT width 128)
       ctsnet_vit128_w2048_taub3   L1 M2 S2, ACA + learned temperature + learned offsets
   Width-2048 variants used by the aggregation study (Table 6)
       ctsnet_vit128_w2048         plain ACA, no temperature
       ..._tau                      + learned temperature
       ..._l2                       per-branch L2 normalisation, then mean score
       ..._znl                      main branch z-normalised, then mean score
       ..._catlin                   three branches concatenated, one linear layer
       ctsnet_vit128                parent implementation (projection 1024), kept because
                                    the width-2048 variants import it
   Scale-order grid (Table 5): the eight L/M/S assignments plus the Transformer-free
   variant, in two flavours -- plain ACA (``ctsnet_so_*``) and the final aggregation
   (``ctsnet_so_*_tb``), so a grid row and the proposed model differ only in the
   assignment.
   Aggregation rules (Table 6): ``fusion_equal_v128``, ``fusion_fixed_v128``,
   ``fusion_chanattn_v128``, ``fusion_mlp_v128``.

3. One classifier for everything: every ArcFace head comes from ``model/heads.py``
   (s = 30, m = 0.5, easy_margin = False); only the embedding width follows the
   architecture. Check with ``python eval/check_heads.py``.

Usage:
    from model import get_model, list_models, weights_dir
    net = get_model("ctsnet_vit128_w2048_taub3", num_classes=600)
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

# The SF2Net baseline is vendored as ``model/SF2Net`` (upstream code, see the
# file headers) and its modules import ``SF2Net.vit`` as a top-level package.
# Register that package explicitly so the import works from any working
# directory.
def _register_sf2net_package():
    if "SF2Net" in sys.modules:
        return
    cand = _DIR / "SF2Net"
    if (cand / "vit.py").exists():
        import types
        pkg = types.ModuleType("SF2Net")
        pkg.__path__ = [str(cand)]
        pkg.__package__ = "SF2Net"
        sys.modules["SF2Net"] = pkg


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
    "ctsnet": "ctsnet_vit128_w2048_taub3",
    "CTSNet": "ctsnet_vit128_w2048_taub3",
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
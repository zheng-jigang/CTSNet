# -*- coding: utf-8 -*-
"""
兼容层：给原 train.py 补上它需要但当前磁盘上缺失/大小写不一致的模块，
不改动 01_code 下任何原文件。

已知两处问题（探测结果）：
  1. train.py 写的是 `from CTSNet import CTSNet`，而主模型文件实际是
     D:\\PythonProject3\\ctsnet.py（全小写），在 Windows 的 Python 导入器下仍报
     ModuleNotFoundError: No module named 'CTSNet'；
  2. `from compnew_convmix import compnew` 全盘搜索不到该文件。
处理方式：在导入原 train.py 之前，先把 'CTSNet' 注册成 ctsnet.py 的别名，
再注入一个 compnew_convmix 占位模块（真被调用时抛明确错误）。
"""
import sys
import types
import importlib.util
from pathlib import Path

import config as C


def setup_paths():
    """把模型、注意力库、原代码目录加进 sys.path。
    顺序：01_code\\model > D:\\PythonProject3\\ctsnet\\model > work > 注意力库 > 项目根。
    01_code\\model 里已有 CCNet/CompNet/sf2net/cnn 的老副本，优先用它；
    D:\\PythonProject3 必须排在最后，否则 `from CompNet import CompNet` 会命中
    工程内版本（那个文件依赖 component.CB，单独导入会失败）。
    """
    for p in reversed((C.BASE_DIR, C.MODEL_ROOT, C.FALLBACK_MODEL_DIR,
                       C.WORK_DIR, C.ATTN_DIR, C.MODEL_HOME)):
        p = str(p)
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def register_model_alias():
    """把 D:\\PythonProject3\\ctsnet.py 注册为模块名 'CTSNet'。"""
    if "CTSNet" in sys.modules:
        return sys.modules["CTSNet"]
    path = C.MODEL_HOME / "ctsnet.py"
    spec = importlib.util.spec_from_file_location("CTSNet", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["CTSNet"] = mod
    spec.loader.exec_module(mod)
    return mod


def register_stub_modules():
    """compnew_convmix 缺失，注入占位模块以免 import 直接失败。"""
    if "compnew_convmix" not in sys.modules:
        stub = types.ModuleType("compnew_convmix")

        def compnew(*args, **kwargs):
            raise NotImplementedError(
                "compnew_convmix 在原工程中已缺失，本实验套件不使用该基线；"
                "请改用 compnet / ccnet / sf2net / resnet18。")

        stub.compnew = compnew
        sys.modules["compnew_convmix"] = stub


def prepare():
    """所有入口脚本开头调用一次。"""
    setup_paths()
    register_model_alias()
    register_stub_modules()


def load_original_train():
    """以模块方式执行原 train.py 源码（主块不触发），拿到 get_args/train_one_epoch 等。"""
    prepare()
    if "orig_train" in sys.modules:
        return sys.modules["orig_train"]
    mod = types.ModuleType("orig_train")
    mod.__file__ = str(C.ORIG_TRAIN)
    src = C.ORIG_TRAIN.read_text(encoding="utf-8")
    exec(compile(src, str(C.ORIG_TRAIN), "exec"), mod.__dict__)
    sys.modules["orig_train"] = mod
    return mod


def run_original_main(mod, argv):
    """用给定 argv 执行原 train.py 的 __main__ 块（训练逻辑完全复用，未做改写）。"""
    import textwrap

    src = C.ORIG_TRAIN.read_text(encoding="utf-8")
    marker = 'if __name__ == "__main__":'
    head, block = src.split(marker, 1)
    body = textwrap.dedent(block.lstrip("\n"))
    code = compile("if True:\n" + textwrap.indent(body, "    "), str(C.ORIG_TRAIN), "exec")
    old_argv = sys.argv[:]
    sys.argv = argv
    g = mod.__dict__
    g["__name__"] = "__main__"
    try:
        exec(code, g)
    finally:
        sys.argv = old_argv


def set_seed(seed: int):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


if __name__ == "__main__":
    prepare()
    m = load_original_train()
    print("原 train.py 载入成功：", m.__file__)
    print("build_model 支持的模型名推断：", [n for n in dir(m) if n in
          ("build_model", "train_one_epoch", "val_one_epoch", "get_args")])
    print("CTSNet 来源：", sys.modules["CTSNet"].__file__)
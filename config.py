# -*- coding: utf-8 -*-
"""Repository-wide configuration: paths, splits, model lists, training defaults.

Layout assumed by this file
    train.py / train_reuse.py / train_ft.py   training entry points
    model/<scheme>/model.py                    model definition (ablation schemes)
    model/<scheme>/weights/<dataset>_weights/  weights, logs and curves
    dataset/<dataset>/{train,val,test}.txt     identity-disjoint splits
    eval/                                      evaluation, perturbation, efficiency
    reports/                                   CSV tables reproduced in the paper

Every path can be redirected with an environment variable, so the repository
runs unchanged on another machine or from a different working directory.
"""
from pathlib import Path
import os
import sys

# ---------------------------------------------------------------- paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_ROOT = BASE_DIR / "model"
ABLATION_DIR = MODEL_ROOT / "ablation"   # ablation schemes (ctsnet_* / fusion_*)
ABLATION_PREFIXES = ("ctsnet_", "fusion_")
DATASET_DIR = BASE_DIR / "dataset"
EVAL_DIR = BASE_DIR / "eval"
TEST_DIR = EVAL_DIR                      # legacy alias, kept for old scripts
REPORT_DIR = BASE_DIR / "reports"
ORIG_TRAIN = BASE_DIR / "train.py"

PYTHON = Path(os.environ.get("CTSNET_PYTHON", sys.executable))
# Candidate interpreters for the sub-process launchers: the first one that can
# import torch wins. Defaults to the interpreter running this file.
PYTHON_CANDIDATES = [PYTHON]

# Root of the raw palmprint databases (one sub-directory per dataset, see
# DATASETS below). Override it with the CTSNET_DATA_ROOT environment variable,
# e.g. ``set CTSNET_DATA_ROOT=D:\datasets`` on Windows or
# ``export CTSNET_DATA_ROOT=~/datasets`` on Linux.
DATA_ROOT = Path(os.environ.get("CTSNET_DATA_ROOT", BASE_DIR / "datasets"))

# ---------------------------------------------------------------- 方案名
MAIN_MODEL = "ctsnet_orig"
ORDER_MODELS = [
    "ctsnet_orig",     # L1 M2 S2 + ViT，46.50M（已有权重，参数量基准）
    "ctsnet_l1m1s1",   # 全一阶
    "ctsnet_l1m1s2",   # 仅小核二阶
    "ctsnet_l1m2s1",   # 仅中核二阶
    "ctsnet_l2m1s1",   # 仅大核二阶
    "ctsnet_l2m1s2",   # 大核 + 小核二阶
    "ctsnet_l2m2s1",   # 大核 + 中核二阶
    "ctsnet_l2m2s2",   # 全二阶
    "ctsnet_novit",    # L1 M2 S2 去掉 Transformer
]
# 融合机制对照：ctsnet_orig 本身就是 ACA，故不在列表里重复列 fusion_aca
# （旧 fusion_aca 已归档到 model/ablation/_archive/fusion_aca，仅作实现等价性自检）
FUSION_MODELS = [
    "fusion_equal", "fusion_fixed", "fusion_chanattn",
    "fusion_mlp", "fusion_normmag",
    "ctsnet_temper",   # ACA + 可学习温度 τ（本文主模型带温度版）
    "ctsnet_innorm",   # 分支独立 L2 归一打分
    "ctsnet_grpnorm",  # 分组归一（L 单独，M/S 共享尺度）
    "ctsnet_scoz",     # 只对打分做 z-score
    "ctsnet_l2",       # 打分=L2 范数（能量型）
    "ctsnet_std",      # 打分=标准差（离散度型）
    "ctsnet_lin",      # 可学习线性打分
    "ctsnet_pcos",     # 原型余弦相似度打分（置信型）
]
BASELINES = ["co3net", "compnet", "ccnet", "sf2net", "resnet18"]
BASELINE_TRAIN = ["co3net"]        # --stage baseline 默认真训的基线（可命令行覆盖）
# 汇总表格里显示用的简称（这些基线是 .py 模型，不在 registry.json 里）
BASELINE_DESC = {
    "co3net":   "CO3Net (CompNet, T-IFS'21)",
    "compnet":  "CompNet (T-IFS'21)",
    "ccnet":    "CCNet (T-IFS'21)",
    "sf2net":   "SF2Net (T-IFS'21)",
    "resnet18": "ResNet-18 (trained from scratch)",
    "vgg16":    "VGG-16 (trained from scratch)",
}

# ---------------------------------------------------------------- 数据集
DATASETS = {
    "Tongji": {"root": DATA_ROOT / "Tongji", "ext": (".tiff", ".tif", ".bmp", ".png")},
    "IITD":   {"root": DATA_ROOT / "IITD_dataset_official_renamed", "ext": (".bmp", ".jpg", ".png")},
    "CASIA":  {"root": DATA_ROOT / "CASIA_dataset_pklnet_extracted_roi", "ext": (".bmp", ".jpg", ".png")},
    # COEP 实际位于 littleSamplesDataset 子目录（163 类 × 8~9 张），此前 root 少了一层导致全部路径缺失
    "COEP":   {"root": DATA_ROOT / "littleSamplesDataset" / "COEP_dataset_pklnet_extracted_roi",
               "ext": (".bmp", ".jpg", ".png")},
    "PolyU":  {"root": DATA_ROOT / "polyu", "ext": (".bmp", ".png", ".jpg")},
    "REST":   {"root": DATA_ROOT / "REST_dataset_pklnet_extracted_roi", "ext": (".bmp", ".jpg", ".png")},

    # ---- PolyU Multispectral Palmprint Database（polyu_multi）----
    # 结构：polyu_multi/{Blue,Green,NIR,Red}/<掌纹类别>/<会话>_<序号>_s.jpg
    #       每类（每只手掌）12 张 = 2 个会话 × 6 张，共 500 类
    # 划分：与 PolyU 完全同一套策略（n=12 → train/val/test = 8/2/2）
    # split_group 相同 → 四个光谱用同一个随机种子 → 同名图像在各光谱下落在同一 split，
    # 这样光谱内对比公平，且可直接做「某光谱训练 → 另一光谱测试」的跨光谱实验
    # （类目录名 0001..0500 排序一致，因此四个光谱的 label 0..499 语义完全对齐）
    "PolyU_Blue":  {"root": DATA_ROOT / "polyu_multi" / "Blue",
                    "ext": (".bmp", ".png", ".jpg"), "split_group": "polyu_multi"},
    "PolyU_Green": {"root": DATA_ROOT / "polyu_multi" / "Green",
                    "ext": (".bmp", ".png", ".jpg"), "split_group": "polyu_multi"},
    "PolyU_NIR":   {"root": DATA_ROOT / "polyu_multi" / "NIR",
                    "ext": (".bmp", ".png", ".jpg"), "split_group": "polyu_multi"},
    "PolyU_Red":   {"root": DATA_ROOT / "polyu_multi" / "Red",
                    "ext": (".bmp", ".png", ".jpg"), "split_group": "polyu_multi"},
}

# 多光谱四通道（划分已对齐，可任选其一作为主数据集，也可做跨光谱迁移）
POLYU_MULTI = ["PolyU_Blue", "PolyU_Green", "PolyU_NIR", "PolyU_Red"]

# 三段划分：按类分层，类内随机打乱后切片
#   n >= 10     val = max(2, round(0.10n))，test 同理，其余 train
#   5 <= n < 10 val = 1，test = 2（测试集每类至少 2 张，否则组不出 genuine 对）
#   n < 5       丢弃
SPLIT_POLICY = {
    "seed": 42,
    "val_ratio": 0.10,
    "test_ratio": 0.10,
    "min_big": 2,
    "small_val": 1,
    "small_test": 2,
    "min_per_class": 5,
}

# ---------------------------------------------------------------- 鲁棒性扰动
PERTURBATIONS = {
    "bright": [1.6, 2.2, 2.8],
    "blur":   [5, 9, 15],
    "noise":  [10, 25, 40],
    "down":   [0.50, 0.35, 0.25],
}

# ---------------------------------------------------------------- 各阶段跑哪些
MAIN_DATASETS = ["Tongji", "IITD", "CASIA", "COEP", "PolyU"]
ORDER_DATASETS = ["Tongji", "PolyU"]      # 阶数消融
FUSION_DATASETS = ["Tongji", "PolyU"]     # 融合消融
ROBUST_DATASETS = ["Tongji", "PolyU"]     # 鲁棒性（复用主模型权重）
REPEAT_DATASETS = ["COEP", "CASIA", "IITD"]   # 多源多重复
EFFICIENCY_DATASETS = ["Tongji"]

# ---------------------------------------------------------------- 训练超参
TRAIN_ARGS = {
    "epochs": 80,
    "batch_size": 32,
    "lr": 1e-4,
    "weight_decay": 1e-5,
    "img_size": (128, 128),
    "seeds": [0],
}
QUICK_ARGS = {"epochs": 2, "seeds": [0]}
REPEAT_SEEDS = [0, 1, 2]


# ---------------------------------------------------------------- 权重路径
def scheme_dir(scheme: str) -> Path:
    """方案根目录

    ctsnet_* / fusion_*  → model/ablation/<方案>/    （本文消融）
    其余（co3net / compnet / ccnet / sf2net ...）→ model/<方案>/  （外部基线，与 .py 基线平级）
    """
    if scheme.startswith(ABLATION_PREFIXES):
        return ABLATION_DIR / scheme
    return MODEL_ROOT / scheme


def weights_root(scheme: str) -> Path:
    """model/[ablation/]<方案>/weights"""
    return scheme_dir(scheme) / "weights"


def weight_dir(scheme: str, dataset: str) -> Path:
    """model/<方案>/weights/<数据集>_weights"""
    return weights_root(scheme) / f"{dataset}_weights"


def run_dir(scheme: str, dataset: str, seed: int) -> Path:
    """model/<方案>/weights/<数据集>_weights/<方案>_s<seed>"""
    return weight_dir(scheme, dataset) / f"{scheme}_s{seed}"


def ckpt_path(scheme: str, dataset: str, seed: int) -> Path:
    return run_dir(scheme, dataset, seed) / "ckpts" / "best.pth"


def split_dir(dataset: str) -> Path:
    return DATASET_DIR / dataset


def level_tag(level) -> str:
    """扰动强度写进文件名时的规范形式：5.0 → 5，1.6 → 1.6，0.25 → 0.25

    evaluate.py 存文件、run_all.py 判断是否已跑过，两处必须用同一套写法，
    否则 eval_test_blur_5.json 与 eval_test_blur_5.0.json 对不上，鲁棒性会重复跑。
    """
    if level is None:
        return ""
    v = float(level)
    return str(int(v)) if v.is_integer() else str(v)
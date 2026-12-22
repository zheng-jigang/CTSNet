# -*- coding: utf-8 -*-
"""
受控退化：只施加单一已知强度的扰动，用于画「强度—EER」曲线。
四类扰动对应审稿意见里的四组实验：
    bright : 光照（亮度 + 对比度同乘系数）
    blur   : 运动模糊（线性核，长度 k 像素）
    noise  : 高斯噪声（sigma 取 0-255 尺度）
    down   : 降采样（缩小 scale 倍后双线性插值回 128×128）
所有函数输入输出都是 PIL 灰度图，接在 Resize 之后、ToTensor 之前。
"""
import cv2
import numpy as np
from PIL import Image


def _to_np(img: Image.Image):
    return np.array(img.convert("L"), dtype=np.uint8)


def _to_pil(arr: np.ndarray):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def bright(img, level):
    arr = _to_np(img).astype(np.float32)
    arr = (arr - 128.0) * level + 128.0          # 对比度
    arr = arr * (1.0 + 0.15 * (level - 1.0))     # 亮度
    return _to_pil(arr)


def blur(img, level):
    """水平线性运动模糊核，长度 = level 像素（保证奇数）。"""
    k = int(level) | 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / k
    arr = cv2.filter2D(_to_np(img), -1, kernel)
    return _to_pil(arr)


def noise(img, level):
    arr = _to_np(img).astype(np.float32)
    rng = np.random.default_rng(abs(hash((int(level), arr.shape[0]))) % (2 ** 32))
    arr = arr + rng.normal(0.0, float(level), arr.shape)
    return _to_pil(arr)


def down(img, level):
    arr = _to_np(img)
    h, w = arr.shape[:2]
    small = cv2.resize(arr, (max(2, int(w * level)), max(2, int(h * level))),
                       interpolation=cv2.INTER_AREA)
    arr = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return _to_pil(arr)


KINDS = {"bright": bright, "blur": blur, "noise": noise, "down": down}


class Perturb:
    """可放进 torchvision.transforms.Compose 的扰动算子。"""

    def __init__(self, kind, level):
        if kind not in KINDS:
            raise ValueError(f"未知扰动类型：{kind}，可选 {list(KINDS)}")
        self.kind, self.level = kind, level

    def __call__(self, img):
        return KINDS[self.kind](img, self.level)

    def __repr__(self):
        return f"Perturb({self.kind}, {self.level})"
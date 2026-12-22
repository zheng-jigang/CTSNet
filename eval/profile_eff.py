# -*- coding: utf-8 -*-
"""
效率评估：Params / MACs / 单张延迟 / 训练显存峰值 / 特征模板大小。
MACs 用 hook 自己数（Conv2d + Linear），不依赖 thop/fvcore，换环境不会挂。

用法：
    python profile_eff.py --exps A1_orig A2_all_first F4_mlp compnet ccnet --dataset Tongji
结果追加写入 reports/efficiency.csv
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # 01_code 根目录

import config as C
import compat
import model as model_registry

compat.prepare()


class MACCounter:
    def __init__(self):
        self.total = 0
        self.handles = []

    def _conv(self, module, inp, out):
        k = module.kernel_size[0] * module.kernel_size[1]
        self.total += out.numel() * k * (module.in_channels // module.groups)

    def _linear(self, module, inp, out):
        self.total += out.numel() * module.in_features

    def _gabor(self, module, inp, out):
        # GaborConv2d 内部用 F.conv2d 生成可学习核，不是 nn.Conv2d，必须单独计数
        k = module.kernel_size
        self.total += out.numel() * k * k * module.channel_in

    def attach(self, model):
        for m in model.modules():
            if type(m).__name__ == "GaborConv2d":
                self.handles.append(m.register_forward_hook(self._gabor))
            elif isinstance(m, nn.Conv2d):
                self.handles.append(m.register_forward_hook(self._conv))
            elif isinstance(m, nn.Linear):
                self.handles.append(m.register_forward_hook(self._linear))

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def measure(exp, num_classes, device, img_size=128, batch=32, warmup=10, iters=50):
    net = model_registry.get_model(exp, num_classes)
    if net is None:
        net = compat.load_original_train().build_model(exp, num_classes)
    model = net.to(device).eval()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    x1 = torch.randn(1, 1, img_size, img_size, device=device)

    counter = MACCounter()
    counter.attach(model)
    with torch.no_grad():
        model(x1)
    counter.detach()
    macs = counter.total / 1e9

    with torch.no_grad():
        for _ in range(warmup):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) / iters * 1000

    peak_mem = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        xb = torch.randn(batch, 1, img_size, img_size, device=device)
        with torch.no_grad():
            model(xb)
        peak_mem = torch.cuda.max_memory_allocated() / 1024 ** 2

    template_kb = 1024 * 4 / 1024          # float32 特征向量
    return {
        "exp": exp, "params_M": round(params, 3), "macs_G": round(macs, 3),
        "latency_ms": round(latency_ms, 2), "train_peak_mem_MB": None if peak_mem is None else round(peak_mem, 1),
        "template_KB": template_kb,
    }


def main():
    ap = argparse.ArgumentParser("效率评估")
    ap.add_argument("--exps", nargs="+",
                    default=C.ORDER_MODELS + C.FUSION_MODELS + C.BASELINES)
    ap.add_argument("--dataset", default="Tongji", help="只用来确定类别数")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    num_classes = sum(1 for _ in open(C.split_dir(args.dataset) / "label_map.csv", encoding="utf-8")) - 1
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = C.REPORT_DIR / "efficiency.csv"
    rows = []
    for exp in args.exps:
        try:
            r = measure(exp, num_classes, device)
        except Exception as e:                      # 单个模型炸了不影响其它
            print(f"[fail] {exp}: {e}")
            continue
        r["dataset"] = args.dataset
        r["num_classes"] = num_classes
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False))

    if rows:
        write_header = not out_csv.exists()
        with open(out_csv, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if write_header:
                w.writeheader()
            w.writerows(rows)
        print(f"[saved] {out_csv}")


if __name__ == "__main__":
    main()

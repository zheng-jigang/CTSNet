#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run.py —— 纯 Python 一键跑完整套实验（不依赖 PowerShell 脚本）

默认计划
    splits   按 config.SPLIT_POLICY 生成 train/val/test（已存在则跳过）
    训练     6 个模型 × 4 个数据集，与主模型同划分、同 80 epoch、同一份 ArcFace 头
               ctsnet_orig / co3net / compnet / ccnet / sf2net / resnet18
               Tongji / IITD / CASIA / PolyU（COEP 默认不在计划内）
    评测     每训完一个立刻算 Rank-1 / EER / AUC / TAR@FAR，并画 GI+ROC
    鲁棒性   同一权重 × 4 类受控扰动 × 3 档强度（不重训）
    效率     Params / MACs / 延迟 / 显存
    汇总     reports/summary.md（含基线对比表、鲁棒性表）

用法
    python run.py                         全跑（Ctrl+C 后重跑即断点续跑）
    python run.py --dry-run               只打印将要执行的命令
    python run.py --quick                 冒烟：Tongji + 2 epoch，不做鲁棒性
    python run.py --models ctsnet_orig co3net --datasets Tongji
    python run.py --no-robust --epochs 40
    python run.py --force                 已有权重/结果也重跑

依赖：同 run_all.py（子进程解释器自动挑一个能 import torch 的）
"""
import argparse
import csv
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import config as C
import run_all as R          # 复用计划项结构、命令拼装、断点判断、日志透传

DEFAULT_MODELS = ["ctsnet_orig", "co3net", "compnet", "ccnet", "sf2net", "resnet18"]
DEFAULT_DATASETS = ["Tongji", "IITD", "CASIA", "PolyU"]


# ------------------------------------------------------------------ 打印工具
def _w(s):
    """按显示宽度算长度：中文/全角算 2"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(s))


def pad(s, n, right=False):
    s = str(s)
    d = max(0, n - _w(s))
    return " " * d + s if right else s + " " * d


def table(headers, rows, rights=None):
    rights = rights if rights is not None else [False] * len(headers)
    widths = [max([_w(h)] + [_w(r[i]) for r in rows]) + 2 for i, h in enumerate(headers)]
    out = ["".join(pad(h, widths[i], rights[i]) for i, h in enumerate(headers))]
    out.append("-" * sum(widths))
    for r in rows:
        out.append("".join(pad(c, widths[i], rights[i]) for i, c in enumerate(r)))
    return "\n".join(out)


def pct(v):
    try:
        return f"{float(v) * 100:.2f}"
    except (TypeError, ValueError):
        return "—"


# ------------------------------------------------------------------ 计划
def missing_datasets(names):
    out = []
    for n in names:
        root = C.DATASETS.get(n, {}).get("root")
        if root is None or not Path(root).exists():
            out.append(n)
    return out


def build_plan(models, datasets, seeds, epochs, robust, efficiency):
    plan = [{"kind": "splits", "datasets": list(datasets)}]
    for ds in datasets:
        for m in models:
            for s in seeds:
                plan.append({"kind": "train", "scheme": m, "dataset": ds,
                             "seed": s, "epochs": epochs})
                plan.append({"kind": "eval", "scheme": m, "dataset": ds, "seed": s,
                             "split": "test", "perturb": "none", "level": None})
    if robust:
        for ds in datasets:
            for m in models:
                for s in seeds:
                    for kind, levels in C.PERTURBATIONS.items():
                        for lv in levels:
                            plan.append({"kind": "eval", "scheme": m, "dataset": ds,
                                         "seed": s, "split": "test",
                                         "perturb": kind, "level": lv})
    if efficiency:
        plan.append({"kind": "efficiency", "dataset": datasets[0], "exps": list(models)})
    plan.append({"kind": "collect"})
    return plan


def label(item):
    k = item["kind"]
    if k == "splits":
        return f"splits  {len(item['datasets'])} 个数据集"
    if k == "train":
        return f"train   {item['scheme']:<12} {item['dataset']:<7} s{item['seed']}"
    if k == "eval":
        tag = "clean" if item["perturb"] in (None, "none") else \
            f"{item['perturb']}@{C.level_tag(item['level'])}"
        return f"eval    {item['scheme']:<12} {item['dataset']:<7} {tag}"
    if k == "efficiency":
        return f"efficiency  {len(item['exps'])} 个模型 @ {item['dataset']}"
    return k


# ------------------------------------------------------------------ 结果摘要
def load_rows():
    p = C.REPORT_DIR / "summary_all.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        # 扰动评测的 split 字段写成 test_bright_1.6，所以按前缀判断
        return [r for r in csv.DictReader(f)
                if (r.get("split") or "").split("_")[0] == "test"]


def digest(models, datasets):
    rows = load_rows()
    if not rows:
        return
    clean = [r for r in rows if (r.get("perturb") or "none") == "none"]

    print("\n【test 集：Rank-1 / EER / AUC，%】")
    body = []
    for ds in datasets:
        for m in models:
            hit = [r for r in clean if r["dataset"] == ds and r["exp"] == m]
            if hit:
                r = hit[0]
                body.append([ds, m, pct(r["rank1"]), pct(r["eer"]), pct(r["auc"]),
                             pct(r.get("tar@1e-3"))])
    if body:
        print(table(["数据集", "模型", "Rank-1", "EER", "AUC", "TAR@1e-3"],
                    body, [False, False, True, True, True, True]))

    rob = [r for r in rows if (r.get("perturb") or "none") != "none"]
    if not rob:
        return
    print("\n【鲁棒性：各扰动最强档的 EER，%】（完整 3 档曲线见 reports/summary.md）")
    kinds = list(C.PERTURBATIONS)
    body = []
    for ds in datasets:
        for m in models:
            base = [r for r in clean if r["dataset"] == ds and r["exp"] == m]
            if not base:
                continue
            line = [ds, m, pct(base[0]["eer"])]
            for k in kinds:
                lv = C.PERTURBATIONS[k][-1]
                hit = [r for r in rob if r["dataset"] == ds and r["exp"] == m
                       and r["perturb"] == k
                       and C.level_tag(r["level"]) == C.level_tag(lv)]
                line.append(pct(hit[0]["eer"]) if hit else "—")
            body.append(line)
    if body:
        print(table(["数据集", "模型", "原图"] + [f"{k}@{C.PERTURBATIONS[k][-1]}" for k in kinds],
                    body, [False, False] + [True] * (len(kinds) + 1)))


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser("一键跑完整套掌纹实验（纯 Python 入口）",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help="要训的模型，默认 6 个（ctsnet_orig + 5 基线）")
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS,
                    help="数据集，默认 Tongji IITD CASIA PolyU；all = config 里全部")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="随机种子，默认 0")
    ap.add_argument("--epochs", type=int, default=None, help="默认 config 的 80")
    ap.add_argument("--no-robust", action="store_true", help="跳过鲁棒性评测")
    ap.add_argument("--no-efficiency", action="store_true", help="跳过效率统计")
    ap.add_argument("--quick", action="store_true", help="冒烟：第 1 个数据集 + 2 epoch，不跑鲁棒性")
    ap.add_argument("--force", action="store_true", help="已有 best.pth / eval json 也重跑")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令")
    ap.add_argument("--python", default=None, help="子进程解释器；默认自动挑带 torch 的")
    args = ap.parse_args()

    datasets = list(C.DATASETS) if args.datasets == ["all"] else args.datasets
    bad = [d for d in datasets if d not in C.DATASETS]
    if bad:
        raise SystemExit(f"未知数据集 {bad}，可选 {list(C.DATASETS)}")
    models = args.models

    epochs = args.epochs or (C.QUICK_ARGS["epochs"] if args.quick else C.TRAIN_ARGS["epochs"])
    robust = not (args.no_robust or args.quick)
    efficiency = not args.no_efficiency
    if args.quick:
        datasets = datasets[:1]
        models = models[:1]

    # 解释器预检（splits 阶段也要 pandas/PIL，统一用带 torch 的那个）
    py, info = R.resolve_python(args.python)
    if py is None:
        raise SystemExit("找不到能 import torch 的 Python 解释器。\n"
                         "  指定：python run.py --python D:\\PythonProject3\\.venv\\Scripts\\python.exe\n"
                         "  或设环境变量 CTSNET_PYTHON")
    print(f"[env] python {py}")
    print(f"[env] torch  {info}")

    miss = missing_datasets(datasets)
    if miss:
        datasets = [d for d in datasets if d not in miss]
        print(f"[!] 数据目录不存在，本次跳过：{', '.join(miss)}")
        if not datasets:
            raise SystemExit("[x] 没有可用的数据集")

    plan = build_plan(models, datasets, args.seeds, epochs, robust, efficiency)
    todo = [it for it in plan if args.force or not R.already_done(it)]
    print(f"\n[plan] 模型 {len(models)} 个：{', '.join(models)}")
    print(f"[plan] 数据集 {len(datasets)} 个：{', '.join(datasets)}   epochs={epochs}  "
          f"seeds={args.seeds}")
    print(f"[plan] 动作 {len(plan)} 个，待执行 {len(todo)} 个（其余已存在会跳过）"
          f"{'   [dry-run]' if args.dry_run else ''}")

    if args.dry_run:
        for it in plan:
            mark = "[skip]" if R.already_done(it) and not args.force else "[run ]"
            print(f"  {mark} {' '.join(R.to_cmd(it, py))}")
        return

    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = C.REPORT_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
    log_f = open(log_path, "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"# 开始 {datetime.now():%Y-%m-%d %H:%M:%S}  模型={models}  数据集={datasets}")
    total = ok = skip = fail = 0
    t_start = time.time()

    for it in plan:
        if not args.force and R.already_done(it):
            skip += 1
            log(f"[skip] {label(it)}")
            continue
        cmd = R.to_cmd(it, py)
        total += 1
        log(f"[run ] {label(it)}")
        t0 = time.time()
        rc, tail = R.run_stream(cmd, log)
        dt = (time.time() - t0) / 60
        if rc == 0:
            ok += 1
            log(f"[ok  ] {dt:.1f} min  " + " | ".join(tail[-1:]))
        else:
            fail += 1
            log(f"[fail] {dt:.1f} min  " + " | ".join(tail[-6:]))
            log_f.close()
            raise SystemExit(f"[x] 中断于 {label(it)}（exit={rc}）。"
                             f"修好后重跑同一条命令即可断点续跑。日志 {log_path}")

    log(f"\n# 结束：执行 {total}，成功 {ok}，跳过 {skip}，失败 {fail}，"
        f"耗时 {(time.time() - t_start) / 3600:.2f} h")
    log(f"# 日志 {log_path}")

    digest(models, datasets)
    print(f"\n[产物] {C.REPORT_DIR / 'summary.md'}")
    print(f"[产物] {C.REPORT_DIR / 'summary_all.csv'}")
    print(f"[日志] {log_path}")
    log_f.close()


if __name__ == "__main__":
    main()
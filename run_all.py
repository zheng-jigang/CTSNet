# -*- coding: utf-8 -*-
"""
一键总控。按 config.py 的清单串到底：
    splits     生成 dataset/<库>/{train,val,test}.txt
    main       各数据集上的主模型（ctsnet_orig）
    baseline   外部基线（co3net / compnet / ccnet / sf2net / resnet18）
    order      8 组尺度-阶数分配消融
    fusion     6 种融合机制消融（顺带导出分支权重）
    robust     四种受控扰动的强度曲线（不重训）
    repeat     多源 × 多种子
    efficiency Params / MACs / 延迟 / 显存
    collect    汇总 csv + markdown

权重落盘：model/ablation/<方案>/weights/<数据集>_weights/<方案>_s<seed>/   （ctsnet_* / fusion_*）
          model/<基线>/weights/<数据集>_weights/<基线>_s<seed>/            （co3net 等）

用法：
    python run_all.py --stage all
    python run_all.py --stage order --quick
    python run_all.py --stage baseline --baseline-models co3net compnet
    python run_all.py --stage robust --robust-exps ctsnet_orig fusion_mlp
    python run_all.py --dry-run                 # 只打印命令
    run_full.ps1                                # 带预检/日志/摘要的完整入口
"""
import argparse
import os
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import config as C

STAGES = ["splits", "main", "baseline", "order", "fusion", "robust", "repeat",
          "efficiency", "collect"]


def build_plan(stage, quick, epochs=None, baseline_models=None, robust_exps=None,
               skip_ds=None, only_ds=None):
    if quick:
        main_ds, abl_ds, rob_ds, rep_ds = ["COEP"], ["COEP"], ["COEP"], ["COEP"]
        seeds, ep = C.QUICK_ARGS["seeds"], C.QUICK_ARGS["epochs"]
    else:
        main_ds, abl_ds, rob_ds, rep_ds = (C.MAIN_DATASETS, C.ORDER_DATASETS,
                                           C.ROBUST_DATASETS, C.REPEAT_DATASETS)
        seeds, ep = C.TRAIN_ARGS["seeds"], C.TRAIN_ARGS["epochs"]
    if epochs:
        ep = int(epochs)
    baseline_models = baseline_models or C.BASELINE_TRAIN
    robust_exps = robust_exps or [C.MAIN_MODEL]
    if skip_ds:                                    # 数据目录缺失时把它们从计划里剔掉
        drop = set(skip_ds)
        main_ds = [d for d in main_ds if d not in drop]
        abl_ds = [d for d in abl_ds if d not in drop]
        rob_ds = [d for d in rob_ds if d not in drop]
        rep_ds = [d for d in rep_ds if d not in drop]
    if only_ds:                                    # 只跑指定数据集
        keep = set(only_ds)
        main_ds = [d for d in main_ds if d in keep]
        abl_ds = [d for d in abl_ds if d in keep]
        rob_ds = [d for d in rob_ds if d in keep]
        rep_ds = [d for d in rep_ds if d in keep]

    plan = []

    def add_train(scheme, ds, s, with_val=False):
        plan.append({"kind": "train", "scheme": scheme, "dataset": ds, "seed": s, "epochs": ep})
        plan.append({"kind": "eval", "scheme": scheme, "dataset": ds, "seed": s,
                     "split": "test", "perturb": "none", "level": None})
        if with_val:
            plan.append({"kind": "eval", "scheme": scheme, "dataset": ds, "seed": s,
                         "split": "val", "perturb": "none", "level": None})

    if stage == "splits":
        keep = set(only_ds) if only_ds else None
        drop = set(skip_ds) if skip_ds else set()
        ready = [d for d in C.DATASETS if (not keep or d in keep) and d not in drop]
        plan.append({"kind": "splits", "datasets": ready})
    elif stage == "main":
        for ds in main_ds:
            for s in seeds:
                add_train(C.MAIN_MODEL, ds, s, with_val=True)
    elif stage == "baseline":
        # 外部基线（CO3Net / CompNet / CCNet / SF2Net / ResNet18）跑与主模型完全相同的划分与轮数
        for ds in main_ds:
            for scheme in (["co3net"] if quick else baseline_models):
                for s in seeds:
                    add_train(scheme, ds, s)
    elif stage == "order":
        for ds in abl_ds:
            for scheme in C.ORDER_MODELS:
                for s in seeds:
                    add_train(scheme, ds, s)
    elif stage == "fusion":
        for ds in abl_ds:
            for scheme in C.FUSION_MODELS:
                for s in seeds:
                    add_train(scheme, ds, s)
    elif stage == "robust":
        for ds in rob_ds:
            for exp in robust_exps:
                for s in seeds:
                    plan.append({"kind": "eval", "scheme": exp, "dataset": ds, "seed": s,
                                 "split": "test", "perturb": "none", "level": None})
                    for kind, levels in C.PERTURBATIONS.items():
                        for lv in levels:
                            plan.append({"kind": "eval", "scheme": exp, "dataset": ds,
                                         "seed": s, "split": "test", "perturb": kind, "level": lv})
    elif stage == "repeat":
        for ds in rep_ds:
            for s in ([0] if quick else C.REPEAT_SEEDS):
                add_train(C.MAIN_MODEL, ds, s)
    elif stage == "efficiency":
        cand = rep_ds if quick else C.EFFICIENCY_DATASETS
        allow = (set(only_ds) if only_ds else None)
        drop = (set(skip_ds) if skip_ds else set())
        pick = next((d for d in cand if (not allow or d in allow) and d not in drop), cand[0])
        plan.append({"kind": "efficiency", "dataset": pick,
                     "exps": C.ORDER_MODELS + C.FUSION_MODELS + C.BASELINES})
    elif stage == "collect":
        plan.append({"kind": "collect"})
    return plan


def already_done(item):
    if item["kind"] == "train":
        return C.ckpt_path(item["scheme"], item["dataset"], item["seed"]).exists()
    if item["kind"] == "eval":
        tag = item["split"] if item["perturb"] in (None, "none") else \
            f"{item['split']}_{item['perturb']}_{C.level_tag(item['level'])}"
        return (C.run_dir(item["scheme"], item["dataset"], item["seed"]) / f"eval_{tag}.json").exists()
    return False


def to_cmd(item, py=None):
    py = str(py) if py else sys.executable
    k = item["kind"]
    if k == "splits":
        return [py, "dataset/prepare_splits.py", "--datasets", *item["datasets"]]
    if k == "train":
        return [py, "train_reuse.py", "--scheme", item["scheme"], "--dataset", item["dataset"],
                "--seed", str(item["seed"]), "--epochs", str(item["epochs"])]
    if k == "eval":
        cmd = [py, "test/evaluate.py", "--dataset", item["dataset"], "--exp", item["scheme"],
               "--seed", str(item["seed"]), "--split", item["split"]]
        if item["perturb"] not in (None, "none"):
            cmd += ["--perturb", item["perturb"], "--level", C.level_tag(item["level"])]
        elif item["scheme"].startswith("fusion"):
            cmd += ["--dump-weights"]
        return cmd
    if k == "efficiency":
        return [py, "test/profile_eff.py", "--exps", *item["exps"], "--dataset", item["dataset"]]
    if k == "collect":
        return [py, "test/collect.py"]
    raise ValueError(k)


def _has_torch(py):
    """解释器里能 import torch 才算可用"""
    try:
        p = subprocess.run([str(py), "-c", "import torch,sys;"
                            "print(torch.__version__, torch.cuda.is_available())"],
                           capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return (p.stdout or "").strip()


def resolve_python(explicit=None, require_cuda=True):
    """挑一个带 torch 的解释器：命令行 > 环境变量 > 当前解释器 > config 候选表

    优先返回 CUDA 可用的解释器。系统 Python 里也可能装着 torch（CPU 版），
    按"能 import 就算"的旧逻辑会挑到它，于是训练静默跑在 CPU 上（约慢 40 倍）。
    """
    cands = []
    if explicit:
        cands.append(Path(explicit))
    env = os.environ.get("CTSNET_PYTHON")
    if env:
        cands.append(Path(env))
    cands.append(Path(sys.executable))
    cands += [Path(p) for p in getattr(C, "PYTHON_CANDIDATES", [])]

    seen = set()
    fallback = None
    for py in cands:
        key = str(py).lower()
        if key in seen or not Path(py).exists():
            seen.add(key)
            continue
        seen.add(key)
        info = _has_torch(py)
        if not info:
            continue
        cuda = info.strip().split()[-1].lower() in ("true", "1")
        if cuda or not require_cuda:
            return Path(py), info
        if fallback is None:
            fallback = (Path(py), info)
    if fallback is not None:
        print(f"[warn] 只找到 CPU 版 torch：{fallback[0]}（{fallback[1]}），训练会非常慢")
    return fallback if fallback else (None, None)


def run_stream(cmd, log, keep=8):
    """stdout 边跑边透传关键行；stderr 不接管，让 tqdm 进度条直接画在终端上"""
    tail = deque(maxlen=keep)
    p = subprocess.Popen(cmd, cwd=str(C.BASE_DIR), stdout=subprocess.PIPE,
                         stderr=None, text=True, encoding="utf-8",
                         errors="replace", bufsize=1)
    key = ("Epoch ", "ep ", "New best", "Early stop", "Traceback", "Error", "[saved]", "[done]")
    for raw in p.stdout:
        line = raw.rstrip("\n")
        if not line.strip():
            continue
        tail.append(line.strip())
        if line.lstrip().startswith(key) or "Traceback" in line:
            log("        " + line.strip())
    return p.wait(), list(tail)


def main():
    ap = argparse.ArgumentParser("Revision 实验总控")
    ap.add_argument("--stage", nargs="+", default=["all"], help="all 或 " + " / ".join(STAGES))
    ap.add_argument("--quick", action="store_true", help="冒烟：COEP + 2 epoch")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--epochs", type=int, default=None,
                    help="覆盖 config.TRAIN_ARGS['epochs']（默认 80）")
    ap.add_argument("--python", default=None,
                    help="指定子进程解释器；默认自动挑一个能 import torch 的")
    ap.add_argument("--baseline-models", nargs="+", default=None,
                    help="--stage baseline 要训哪些外部基线，默认 config.BASELINE_TRAIN")
    ap.add_argument("--robust-exps", nargs="+", default=None,
                    help="--stage robust 对哪些模型做扰动评测，默认只做主模型")
    ap.add_argument("--skip-datasets", nargs="+", default=None,
                    help="本次跳过这些数据集（数据目录缺失时用）")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="本次只跑这些数据集，如 Tongji IITD CASIA PolyU")
    args = ap.parse_args()

    stages = STAGES if args.stage == ["all"] else args.stage
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"未知阶段 {s}，可选 {STAGES}")

    # 解释器预检：splits 只用 pandas/PIL，其余阶段都要 torch
    need_torch = any(s not in ("splits", "collect") for s in stages)
    py, info = resolve_python(args.python)
    if py is None:
        if need_torch:
            raise SystemExit(
                "找不到带 torch 的 Python 解释器。\n"
                f"  当前解释器：{sys.executable}（无 torch）\n"
                "  三选一：\n"
                "    1) 用对解释器：D:\\PythonProject3\\.venv\\Scripts\\python.exe run_all.py --stage all\n"
                "    2) 显式指定：run_all.py --python D:\\PythonProject3\\.venv\\Scripts\\python.exe ...\n"
                "    3) 设环境变量：$env:CTSNET_PYTHON='D:\\PythonProject3\\.venv\\Scripts\\python.exe'")
        py = Path(sys.executable)

    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = C.REPORT_DIR / f"run_log_{datetime.now():%Y%m%d_%H%M%S}.txt"
    log_f = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"# 开始 {datetime.now():%Y-%m-%d %H:%M:%S}  stages={stages} quick={args.quick}")
    log(f"# 解释器 {py}" + (f"  torch {info}" if info else "  (无 torch，仅能跑 splits/collect)"))
    total = ok = skip = fail = 0

    for stage in stages:
        plan = build_plan(stage, args.quick, args.epochs,
                          args.baseline_models, args.robust_exps,
                          args.skip_datasets, args.datasets)
        log(f"\n=== 阶段 {stage}：{len(plan)} 个动作 ===")
        for item in plan:
            if not args.force and already_done(item):
                skip += 1
                extra = "" if item.get("perturb") in (None, "none") else \
                    f" {item['perturb']}@{item.get('level')}"
                log(f"[skip] {item['kind']:<5} {item.get('dataset')} / "
                    f"{item.get('scheme') or '-'} / seed{item.get('seed')}{extra}")
                continue
            cmd = to_cmd(item, py)
            total += 1
            if args.dry_run:
                log("[dry] " + " ".join(cmd))
                continue
            t0 = time.time()
            log("[run ] " + " ".join(cmd))
            rc, tail = run_stream(cmd, log)
            dt = time.time() - t0
            if rc == 0:
                ok += 1
                log(f"[ok  ] {dt / 60:.1f} min  " + " | ".join(tail[-2:]))
            else:
                fail += 1
                log(f"[fail] {dt / 60:.1f} min  " + " | ".join(tail[-8:]))

    log(f"\n# 结束：执行 {total}，成功 {ok}，跳过 {skip}，失败 {fail}")
    log(f"# 日志 {log_path}")
    log_f.close()


if __name__ == "__main__":
    main()
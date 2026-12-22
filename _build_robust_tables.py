# -*- coding: utf-8 -*-
"""Rebuild the robustness tables (per-dataset seed-0 values and the four-dataset mean +- sd)."""
import csv
import os
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = Path(os.environ.get("CTSNET_REPORTS", ROOT / "reports"))
T = Path(os.environ.get("CTSNET_TABLES", ROOT / "paper" / "tables"))
DS = ["Tongji", "CASIA", "IITD", "PolyU"]

rows = list(csv.DictReader(open(R / "taub3_robust.csv", encoding="utf-8")))
for r in rows:
    r["level"] = float(r["level"]); r["eer"] = float(r["eer"]); r["rank1"] = float(r["rank1"])
    r["seed"] = int(r["seed"])

ORDER_KEY = {"none": 0, "bright": 1, "blur": 2, "noise": 3, "down": 4}
keys = sorted({(r["perturb"], r["level"]) for r in rows},
              key=lambda k: (ORDER_KEY[k[0]], (k[0] != "down") * k[1] if k[0] != "down" else -k[1]))
NAME = {"bright": "bright", "blur": "blur", "noise": "noise", "down": "down"}

def lab(k):
    p, v = k
    if p == "none":
        return "clean"
    if p == "noise":
        return "noise $\\sigma$=" + f"{v:g}"
    return f"{NAME[p]} {v:g}"

def sel(k, ds=None, seed=None):
    return [r["eer"] for r in rows if r["perturb"] == k[0] and r["level"] == k[1]
            and (ds is None or r["dataset"] == ds) and (seed is None or r["seed"] == seed)]

def dsmean(k, seed):
    return st.mean(sel(k, seed=seed))

def cond(k):
    """三次训练各自的四库均值 -> (mean, sd, [三次])"""
    v = [dsmean(k, s) for s in range(3)]
    return st.mean(v), st.stdev(v), v

def f2(x):
    return f"{x:.2f}"

# ---------------------------------------------------------------- 表 9
L = [r"\begin{table*}[htbp]", r"\centering",
     r"\caption{Controlled robustness under illumination scaling (bright, factor), Gaussian blur (kernel size), "
     r"additive Gaussian noise (noise, $\sigma$ on the 0--255 scale) and resolution down-scaling (down, factor). "
     r"Columns 2--5 give the EER (\%) of the seed-0 run on the test split of each dataset; the last column is the "
     r"mean over the four datasets with the standard deviation over the three training runs per dataset. Only the "
     r"test images are perturbed and the model is never retrained on degraded data.}",
     r"\label{tab:robust}", r"\small", r"\setlength{\tabcolsep}{5pt}",
     r"\begin{tabular}{lccccc}", r"\toprule",
     r"Condition & Tongji & CASIA & IITD & PolyU & 4-set mean \\", r"\midrule"]
for k in keys:
    cells = [f2(st.mean(sel(k, ds=d, seed=0))) for d in DS]
    m, sd, _ = cond(k)
    L.append(f"{lab(k)} & " + " & ".join(cells) + f" & ${m:.2f}\\pm{sd:.2f}$" + r" \\")
    if k[0] == "none":
        L.append(r"\midrule")
    if (k[0], k[1]) == ("bright", 2.8):
        L.append(r"\midrule")
    if (k[0], k[1]) == ("blur", 15):
        L.append(r"\midrule")
    if (k[0], k[1]) == ("noise", 40):
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
(T / "tab_robust.tex").write_text("\n".join(L), encoding="utf-8")
print("[写] tab_robust.tex")

# ---------------------------------------------------------------- 表 10
base = list(csv.DictReader(open(R / "robust_full_w2048.csv", encoding="utf-8")))
BASE = {}
for r in base:
    BASE[(r["model"], r["perturb"], float(r["level"]) / (100 if r["model"] == "ctsnet" and r["perturb"] == "none" else 1))] = None
def bget(model, k):
    for r in base:
        if r["model"] == model and r["perturb"] == k[0] and abs(float(r["level"]) - k[1]) < 1e-9:
            return float(r["mean_eer"])
    return None

ORDER = [("ctsnet", "CTSNet"), ("ccnet", "CCNet"), ("compnet", "CompNet"),
         ("co3net", r"CO$_3$Net"), ("sf2net", "SF2Net"), ("resnet18", "ResNet-18")]
ours = {k: cond(k) for k in keys}

L = [r"\begin{table*}[htbp]", r"\centering",
     r"\caption{Robustness of the final model against the five competing methods at every perturbation level "
     r"(EER, \%, mean over the four datasets). The CTSNet column is a mean $\pm$ standard deviation over three "
     r"training runs per dataset; the competitors are single runs under the identical harness. The best value in "
     r"each row is in bold; a difference inside one standard deviation of our column is not read as a win.}",
     r"\label{tab:robust_cmp}", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}",
     r"\begin{tabular}{lcccccc}", r"\toprule",
     r"Condition & CTSNet & CCNet & CompNet & CO$_3$Net & SF2Net & ResNet-18 \\", r"\midrule"]
stats = []
for k in keys:
    m, sd, v = ours[k]
    vals = {"ctsnet": m}
    for mdl, _ in ORDER[1:]:
        vals[mdl] = bget(mdl, k)
    best = min(vals.values())
    cells = []
    for mdl, _ in ORDER:
        if mdl == "ctsnet":
            txt = f"${m:.2f}\\pm{sd:.2f}$"
            if abs(m - best) < 1e-9:
                txt = "$\\mathbf{" + f"{m:.2f}\\pm{sd:.2f}" + "}$"
        else:
            cells.append(None)
    row = []
    for mdl, _ in ORDER:
        if mdl == "ctsnet":
            txt = f"${m:.2f}\\pm{sd:.2f}$"
            if abs(m - best) < 1e-9:
                txt = "$\\mathbf{" + f"{m:.2f}\\pm{sd:.2f}" + "}$"
            row.append(txt)
        else:
            v_ = vals[mdl]
            s_ = f"{v_:.2f}"
            row.append("\\textbf{" + s_ + "}" if abs(v_ - best) < 1e-9 else s_)
    L.append(f"{lab(k)} & " + " & ".join(row) + r" \\")
    if k[0] == "none":
        L.append(r"\midrule")
    if (k[0], k[1]) == ("bright", 2.8):
        L.append(r"\midrule")
    if (k[0], k[1]) == ("blur", 15):
        L.append(r"\midrule")
    if (k[0], k[1]) == ("noise", 40):
        L.append(r"\midrule")
    # 记录：我们是否最优、最近对手差多少
    others = {mdl: vals[mdl] for mdl, _ in ORDER[1:]}
    closest = min(others, key=others.get)
    stats.append((lab(k), m, sd, best, min(others.values()), min(others, key=others.get)))
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
(T / "tab_robust_cmp.tex").write_text("\n".join(L), encoding="utf-8")
print("[写] tab_robust_cmp.tex")

# ---------------------------------------------------------------- 打印统计
print("\n== 逐条件：我们 mean±sd | 最优者 | 最近对手差 ==")
nwin = 0
for (name, m, sd, best, ob, om) in stats:
    win = abs(m - best) < 1e-9
    nwin += win
    print(f"{name:14s} {m:6.2f}±{sd:4.2f}  最优 {best:6.2f}  最近对手 {om:8s} {ob:6.2f}  Δ={ob-m:+6.2f} ({(ob-m)/sd if sd else 0:5.2f} sd)  {'WIN' if win else 'lose'}")
print("我们最优条件数:", nwin, "/", len(stats))

print("\n== 典型条件 ==")
for k in [("none", 0.0), ("bright", 2.8), ("noise", 40.0), ("blur", 15.0), ("down", 0.25)]:
    m, sd, v = ours[k]
    print(f"{lab(k):14s} mean {m:.2f}±{sd:.2f}  seeds {[round(x,2) for x in v]}  per-ds seed0 {[round(st.mean(sel(k,ds=d,seed=0)),2) for d in DS]}")

print("\n== 与 CCNet 比 ==")
cc = {k: bget("ccnet", k) for k in keys}
print("clean ccnet", round(cc[("none",0.0)],2), "ours", round(ours[("none",0.0)][0],2),
      "ratio", round(cc[("none",0.0)]/ours[("none",0.0)][0],2))
for k in [("bright",2.8),("noise",40.0)]:
    print(lab(k), "ours/ccnet ratio", round(ours[k][0]/cc[k],2), "ccnet ratio", round(cc[k]/cc[("none",0.0)],2),
          "ours ratio", round(ours[k][0]/ours[("none",0.0)][0],2), "abs", round(ours[k][0],2), round(cc[k],2))
print("我们 13 条是否全部低于 CCNet:", all(ours[k][0] < cc[k] for k in keys),
      "最大差距", round(max(cc[k]-ours[k][0] for k in keys),2))

print("\n== 逐库×条件单元格种子波动 ==")
mx = []
for k in keys:
    for d in DS:
        v = sel(k, ds=d)
        mx.append((max(v)-min(v), lab(k), d, [round(x,2) for x in v]))
mx.sort(reverse=True)
small = sum(1 for x in mx if x[0] < 0.6)
print(f"<0.6 的单元格 {small}/{len(mx)}；最大 3 个：")
for x in mx[:3]:
    print("   ", round(x[0],2), x[1], x[2], x[3])
sds = [ours[k][1] for k in keys]
print("条件均值的 sd 范围:", round(min(sds),2), "-", round(max(sds),2))

# Rank-1 顺带
print("\n== clean / bright2.8 的 Rank-1 ==")
for k in [("none",0.0),("bright",2.8)]:
    v=[r["rank1"] for r in rows if r["perturb"]==k[0] and r["level"]==k[1]]
    print(lab(k), "4ds mean Rank-1 seed0", round(st.mean([st.mean([r["rank1"] for r in rows if r["perturb"]==k[0] and r["level"]==k[1] and r["dataset"]==d and r["seed"]==0]) for d in DS]),2))

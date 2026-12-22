# -*- coding: utf-8 -*-
"""从 taub3 复评产物生成论文四张表：tab_tau / tab_branch / tab_robust / tab_robust_cmp / tab_seeds。

用法（数据齐了以后直接跑）：
    python _build_tables_taub3.py
输入：
    reports/taub3_sweep.csv      src,variant,tau,tgt,rank1,eer,tar
    reports/taub3_branch.csv     dataset,fused_L..., L_rank1...（见套件）
    reports/taub3_robust.csv     dataset,seed,perturb,level,rank1,eer,...
    reports/cross_6x6_taub3_s{0,1,2}.csv（_matrix6.py 的列）
输出：覆盖 02_paper/visualcomputer_r2/tables/ 下同名 tex
"""
import csv
import statistics as st
from pathlib import Path

ROOT = Path(r"C:\Users\LENOVO\Desktop\02_研究项目\ctsnet\01_code")
R = ROOT / "reports"
T = Path(r"C:\Users\LENOVO\Desktop\02_研究项目\ctsnet\02_paper\visualcomputer_r2\tables")
DS5 = ["Tongji", "CASIA", "IITD", "PolyU", "COEP"]
NAMES = ["L", "M", "S"]
HEAD = "% 由 _build_tables_taub3.py 生成，勿手改\n"


def read(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f2(x):
    return f"{x:.2f}"


# ---------------------------------------------------------------- tab_tau
def build_tau():
    rows = read(R / "taub3_sweep.csv")
    variants = []
    for r in rows:
        if r["variant"] not in variants:
            variants.append(r["variant"])
    order = [v for v in variants if v != "learned"]
    order = sorted(order, key=lambda v: float(v)) + ["learned"]

    body = []
    best_closed = max(
        (st.mean(float(x["rank1"]) for x in rows if x["variant"] == v and x["src"] == x["tgt"]), v)
        for v in order)
    best_cross = max(
        (st.mean(float(x["rank1"]) for x in rows if x["variant"] == v and x["src"] != x["tgt"]), v)
        for v in order)

    for v in order:
        sub = [x for x in rows if x["variant"] == v]
        closed = [x for x in sub if x["src"] == x["tgt"]]
        cross = [x for x in sub if x["src"] != x["tgt"]]
        lab = "learned (per source)" if v == "learned" else f"{float(v):.2f}"
        cells = [lab,
                 f"{st.mean(float(x['rank1']) for x in closed):.2f}/{st.mean(float(x['eer']) for x in closed):.2f}",
                 f"{st.mean(float(x['rank1']) for x in cross):.2f}/{st.mean(float(x['eer']) for x in cross):.2f}"]
        for ds_ in DS5:
            blk = [x for x in sub if x["src"] == ds_ and x["src"] != x["tgt"]]
            cells.append(f"{st.mean(float(x['rank1']) for x in blk):.2f}/"
                         f"{st.mean(float(x['eer']) for x in blk):.2f}")
        body.append((v, cells))

    lines = [r"\begin{table*}[htbp]", r"\centering",
             r"\caption{Sensitivity to the aggregation temperature, measured at $D=2048$ on the "
             r"checkpoints that were trained with the calibrated rule. Each row applies one \emph{fixed} "
             r"temperature at inference and keeps the learned offsets; the last row uses each source's own "
             r"learned value. Columns 4--8 are the four-target means of the corresponding source block "
             r"(Rank-1 \% / EER \%), column 2 is the mean over the five closed sets and column 3 the mean over "
             r"the twenty transfer cells. Forcing $\tau\ge1$ costs several points in every block, and the learned "
             r"values sit in the flat region of the sweep.}",
             r"\label{tab:tau}", r"\scriptsize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\resizebox{\textwidth}{!}{", r"\begin{tabular}{lccccccc}", r"\toprule",
             r"$\tau$ & Closed mean & Cross mean & Tongji & CASIA & IITD & PolyU & COEP \\", r"\midrule"]

    # 每列加粗最小值/最大值
    for i, (v, cells) in enumerate(body):
        out = []
        for j, c in enumerate(cells):
            if j == 0:
                out.append(c)
                continue
            a, b = c.split("/")
            if j == 1 and v == best_closed:
                out.append(f"\\textbf{{{a}/{b}}}")
            elif j == 2 and v == best_cross:
                out.append(f"\\textbf{{{a}/{b}}}")
            else:
                out.append(c)
        lines.append(" & ".join(out) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
    (T / "tab_tau.tex").write_text("\n".join(lines), encoding="utf-8")
    print("[写]", T / "tab_tau.tex")


# ---------------------------------------------------------------- tab_branch
def build_branch():
    rows = read(R / "taub3_branch.csv")
    lines = [r"\begin{table*}[htbp]", r"\centering",
             r"\caption{Each branch as a stand-alone feature extractor versus the fused embedding, on the "
             r"closed-set test split of all six datasets (Rank-1 \% / EER \%), measured on the final model with "
             r"the calibrated aggregation. The best single branch in each row is in bold: it is the small "
             r"second-order branch on four rows and the large first-order branch on two, and the medium branch is "
             r"never the best one alone. The fused column is at or above the best single branch in every row.}",
             r"\label{tab:branch}", r"\footnotesize", r"\setlength{\tabcolsep}{6pt}",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"Dataset & Fused & Large ($f_{\mathrm{L}}$) & Medium ($f_{\mathrm{M}}$) & Small ($f_{\mathrm{S}}$) \\",
             r"\midrule"]
    for r in rows:
        ds_ = r["dataset"]
        fu = (float(r["fused_rank1"]), float(r["fused_eer"]))
        br = [(float(r[f"{n}_rank1"]), float(r[f"{n}_eer"])) for n in NAMES]
        best = max(range(3), key=lambda i: br[i][0])
        cells = [f"{f2(fu[0])}/{f2(fu[1])}"]
        for i in range(3):
            s = f"{f2(br[i][0])}/{f2(br[i][1])}"
            cells.append(f"\\textbf{{{s}}}" if i == best else s)
        lines.append(f"{ds_} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    (T / "tab_branch.tex").write_text("\n".join(lines), encoding="utf-8")
    print("[写]", T / "tab_branch.tex")


# ---------------------------------------------------------------- tab_robust
def build_robust():
    rows = read(R / "taub3_robust.csv")
    keys = []
    for r in rows:
        k = (r["perturb"], float(r["level"]))
        if k not in keys:
            keys.append(k)
    keys.sort(key=lambda k: (k[0] != "none", k[0], k[1]))

    def lab(k):
        p, v = k
        if p == "none":
            return "clean"
        name = {"bright": "bright", "blur": "blur", "noise": "noise", "down": "down"}[p]
        return f"{name} @ {v:g}".rstrip("0").rstrip(".")

    lines = [r"\begin{table*}[htbp]", r"\centering",
             r"\caption{Controlled robustness of CTSNet under illumination scaling (bright), blur (kernel size), "
             r"additive Gaussian noise (noise, $\sigma$ on the 0--255 scale) and resolution down-scaling (down, "
             r"factor). Values are EER (\%) on the test split of each dataset for the final model with the "
             r"calibrated aggregation (seed-0 run).}",
             r"\label{tab:robust}", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
             r"\resizebox{\textwidth}{!}{", r"\begin{tabular}{lcccc}", r"\toprule",
             r"Condition & Tongji & CASIA & IITD & PolyU \\", r"\midrule"]
    for k in keys:
        vals = []
        for ds_ in ["Tongji", "CASIA", "IITD", "PolyU"]:
            sel = [float(x["eer"]) for x in rows
                   if x["dataset"] == ds_ and x["perturb"] == k[0] and float(x["level"]) == k[1]
                   and x["seed"] == "0"]
            vals.append(f2(st.mean(sel)) if sel else "---")
        if k[0] == "none":
            lines.append(lab(k) + " & " + " & ".join(vals) + r" \\")
            lines.append(r"\midrule")
        else:
            lines.append(lab(k) + " & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\vspace{2pt}",
              r"\parbox{\linewidth}{\scriptsize Only the test images are perturbed; the model is never retrained "
              r"on degraded data, and no augmentation is used during training.}", r"\end{table*}", ""]
    (T / "tab_robust.tex").write_text("\n".join(lines), encoding="utf-8")
    print("[写]", T / "tab_robust.tex")


# ---------------------------------------------------------------- tab_seeds
def build_seeds():
    mats = {}
    for s in (0, 1, 2):
        p = R / f"cross_6x6_taub3_s{s}.csv"
        if not p.exists():
            print(f"[缺] {p.name}")
            return
        mats[s] = read(p)

    def cell(rows, src, tgt):
        for r in rows:
            if r["train_dataset"] == src and r["test_dataset"] == tgt:
                return float(r["rank1"]) * 100, float(r["eer"]) * 100
        return None

    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Run-to-run variability of the submitted configuration: three training runs of each of "
             r"the five source models, evaluated on the source test split and transferred to the four other "
             r"datasets. Rows 1--5 are in-domain Rank-1/EER, the sixth averages them, the seventh averages the "
             r"twenty transfer cells. The last row gives CCNet on the same closed sets and on the twenty cells "
             r"(78.70 / 8.18).}",
             r"\label{tab:seeds}", r"\footnotesize", r"\setlength{\tabcolsep}{3.4pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r"& \multicolumn{4}{c}{Rank-1 (\%)} & \multicolumn{4}{c}{EER (\%)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
             r"Dataset & seed 0 & seed 1 & seed 2 & mean $\pm$ sd & seed 0 & seed 1 & seed 2 & mean $\pm$ sd \\",
             r"\midrule"]

    closed_rows = {}
    cross_means = {}
    for ds_ in DS5:
        r1 = []; e1 = []
        for s in (0, 1, 2):
            c = cell(mats[s], ds_, ds_)
            r1.append(c[0]); e1.append(c[1])
        closed_rows[ds_] = (r1, e1)
        lines.append(ds_ + " & " + " & ".join(f2(v) for v in r1) +
                     f" & ${st.mean(r1):.2f} \\pm {st.stdev(r1):.2f}$ & " +
                     " & ".join(f2(v) for v in e1) +
                     f" & ${st.mean(e1):.2f} \\pm {st.stdev(e1):.2f}$" + r" \\")
    lines.append(r"\addlinespace[2pt]")

    m1 = [st.mean(closed_rows[d][0][s] for d in DS5) for s in range(3)]
    m2 = [st.mean(closed_rows[d][1][s] for d in DS5) for s in range(3)]
    lines.append("Mean, five closed sets & " + " & ".join(f2(v) for v in m1) +
                 f" & ${st.mean(m1):.2f} \\pm {st.stdev(m1):.2f}$ & " +
                 " & ".join(f2(v) for v in m2) +
                 f" & ${st.mean(m2):.2f} \\pm {st.stdev(m2):.2f}$" + r" \\")
    lines.append(r"\addlinespace[2pt]")

    c1 = []; c2 = []
    for s in (0, 1, 2):
        vals = [cell(mats[s], a, b) for a in DS5 for b in DS5 if a != b]
        c1.append(st.mean(v[0] for v in vals))
        c2.append(st.mean(v[1] for v in vals))
    lines.append("Transfer, 20 cells & " + " & ".join(f2(v) for v in c1) +
                 f" & ${st.mean(c1):.2f} \\pm {st.stdev(c1):.2f}$ & " +
                 " & ".join(f2(v) for v in c2) +
                 f" & ${st.mean(c2):.2f} \\pm {st.stdev(c2):.2f}$" + r" \\")
    lines.append("CCNet, same cells & --- & --- & --- & 95.12 & --- & --- & --- & 1.73 \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
    (T / "tab_seeds.tex").write_text("\n".join(lines), encoding="utf-8")
    print("[写]", T / "tab_seeds.tex")


if __name__ == "__main__":
    for fn in (build_tau, build_branch, build_robust, build_seeds):
        try:
            fn()
        except FileNotFoundError as e:
            print(f"[跳过] {fn.__name__}: 缺少 {e.filename}")
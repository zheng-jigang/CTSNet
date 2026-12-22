# -*- coding: utf-8 -*-
"""表 5 多源版：尺度—阶数分配在三个源域（Tongji / COEP / IITD）上的闭集 + 跨库均值。

数据源：
  Tongji : reports/matrix1_<scheme>.csv            （_run1_all.py）
  COEP   : reports/matrix1src_COEP_<scheme>.csv    （_run_so_src.py）
  IITD   : reports/matrix1src_IITD_<scheme>.csv

输出：
  reports/table5_multisrc.csv        汇总（每行一个配置）
  <paper>/tables_1src/table5_multisrc.tex
控制台打印按 Tongji 闭集排序的摘要、缺失项、三源均值。

    python _rebuild_table5_multi.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REP = ROOT / "reports"
PAP = ROOT.parent / "02_paper" / "ctsnet1221"
TAB = PAP / "tables_1src"
TAB.mkdir(exist_ok=True)

ALL = ["Tongji", "CASIA", "IITD", "PolyU", "COEP"]
SRCS = ["Tongji", "PolyU", "COEP", "IITD"]
SRC_LABEL = {"Tongji": "Tongji (source)", "PolyU": "PolyU (source)",
             "COEP": "COEP (source)", "IITD": "IITD (source)"}

SO_ROWS = [
    ("ctsnet_vit128_w2048_taub3", r"L1\,M2\,S2 (proposed)"),
    ("ctsnet_so_l1m1s1_tb", r"L1\,M1\,S1"),
    ("ctsnet_so_l1m1s2_tb", r"L1\,M1\,S2"),
    ("ctsnet_so_l1m2s1_tb", r"L1\,M2\,S1"),
    ("ctsnet_so_l2m1s1_tb", r"L2\,M1\,S1"),
    ("ctsnet_so_l2m1s2_tb", r"L2\,M1\,S2"),
    ("ctsnet_so_l2m2s1_tb", r"L2\,M2\,S1"),
    ("ctsnet_so_l2m2s2_tb", r"L2\,M2\,S2"),
    ("ctsnet_so_novit_tb", r"L1\,M2\,S2, no Transformer"),
]


def load(scheme, src):
    """按优先级找：matrix1_<scheme>.csv（Tongji 口径）→ matrix1src_<src>_<scheme>.csv
    → matrix5_<scheme>.csv（5×5 矩阵里取该源域那一行）。"""
    names = [f"matrix1src_{src}_{scheme}.csv"]
    if src == "Tongji":
        names.append(f"matrix1_{scheme}.csv")
    names.append(f"matrix5_{scheme}.csv")
    for name in names:
        p = REP / name
        if not p.exists():
            continue
        cells = {}
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r["train_dataset"] != src:
                continue
            cells[r["test_dataset"]] = (float(r["rank1"]), float(r["eer"]))
        if src not in cells:
            continue
        tg = [t for t in ALL if t != src]
        if not all(t in cells for t in tg):
            continue
        cl = cells[src]
        tr = (sum(cells[t][0] for t in tg) / len(tg), sum(cells[t][1] for t in tg) / len(tg))
        return cl, tr
    return None


def main():
    data = {}
    for scheme, _ in SO_ROWS:
        data[scheme] = {s: load(scheme, s) for s in SRCS}

    # 汇总 csv
    out = REP / "table5_multisrc.csv"
    try:
        fh = open(out, "w", newline="", encoding="utf-8")
    except PermissionError:
        out = REP / "table5_multisrc.csv.new"   # 文件被表格软件占用时退回新文件
        print(f"[warn] {REP / 'table5_multisrc.csv'} 被占用，改写 {out.name}")
        fh = open(out, "w", newline="", encoding="utf-8")
    with fh as f:
        w = csv.writer(f)
        head = ["scheme"]
        for s in SRCS:
            head += [f"{s}_closed_rank1", f"{s}_closed_eer", f"{s}_transfer_rank1", f"{s}_transfer_eer"]
        w.writerow(head)
        for scheme, _ in SO_ROWS:
            row = [scheme]
            for s in SRCS:
                v = data[scheme][s]
                row += ["", "", "", ""] if v is None else [f"{v[0][0]:.2f}", f"{v[0][1]:.2f}",
                                                           f"{v[1][0]:.2f}", f"{v[1][1]:.2f}"]
            w.writerow(row)

    # 控制台摘要
    print(f"{'scheme':32s} " + " ".join(f"{s[:6]:>15s}" for s in SRCS) + "   mean closed / mean transfer")
    for scheme, _ in SO_ROWS:
        cells = []
        for s in SRCS:
            v = data[scheme][s]
            cells.append(f"{v[0][0]:7.2f}/{v[0][1]:5.2f}" if v else "      ——     ")
        vs = [data[scheme][s][0] for s in SRCS if data[scheme][s]]
        m = f"{sum(a for a, _ in vs) / len(vs):7.2f}/{sum(b for _, b in vs) / len(vs):5.2f}" if vs else "——"
        vt = [data[scheme][s][1] for s in SRCS if data[scheme][s]]
        mt = f"{sum(a for a, _ in vt) / len(vt):7.2f}/{sum(b for _, b in vt) / len(vt):5.2f}" if vt else "——"
        print(f"{scheme:32s} " + " ".join(f"{c:>15s}" for c in cells) + f"   {m} / {mt}")
    miss = [(sch, s) for sch, _ in SO_ROWS for s in SRCS if data[sch][s] is None]
    if miss:
        print("missing:", miss)

    # 每列最优（含三源均值列）
    def col_of(scheme, s, which):
        v = data[scheme][s]
        return None if v is None else (v[0] if which == "cl" else v[1])

    def mean_of(scheme, which):
        vs = [data[scheme][s] for s in SRCS if data[scheme][s]]
        if not vs:
            return None
        idx = 0 if which == "cl" else 1
        rs = [v[idx][0] for v in vs]
        es = [v[idx][1] for v in vs]
        return (sum(rs) / len(rs), sum(es) / len(es))

    best = {}
    for s in SRCS:
        for which in ("cl", "tr"):
            vals = [col_of(sch, s, which) for sch, _ in SO_ROWS if col_of(sch, s, which)]
            best[(s, which, "r1")] = max(v[0] for v in vals) if vals else None
            best[(s, which, "eer")] = min(v[1] for v in vals) if vals else None
    for which in ("cl", "tr"):
        vals = [mean_of(sch, which) for sch, _ in SO_ROWS if mean_of(sch, which)]
        best[("MEAN", which, "r1")] = max(v[0] for v in vals) if vals else None
        best[("MEAN", which, "eer")] = min(v[1] for v in vals) if vals else None

    def cell(v, s, which):
        if v is None:
            return "—"
        r1, eer = v
        a, b = f"{r1:.2f}", f"{eer:.2f}"
        if best[(s, which, "r1")] is not None and abs(r1 - best[(s, which, "r1")]) < 1e-9:
            a = f"\\textbf{{{a}}}"
        if best[(s, which, "eer")] is not None and abs(eer - best[(s, which, "eer")]) < 1e-9:
            b = f"\\textbf{{{b}}}"
        return f"{a}/{b}"

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    n_src = len(SRCS)
    lines.append(r"\caption{Scale and order allocation evaluated with "
                 + ("four" if n_src == 4 else "three")
                 + r" different source domains; top: closed set on the source database, bottom: "
                 r"mean over the four remaining databases. All configurations share the front "
                 r"end, the embedding width and the adaptive competitive aggregation of "
                 r"Section~\ref{sec:aca}, so only the distribution of the first- and "
                 r"second-order stages over the three scales changes; the number of identities, "
                 r"and with it the classifier, changes with the source domain. PolyU provides "
                 r"$21$ training images per identity, so its closed-set column saturates (four "
                 r"configurations reach $100.00$ Rank-1, i.e. no error on the $773$-image test "
                 r"split) and that column discriminates through its transfer entry only. "
                 r"L1\,M1\,S1 uses a single Gabor stage in all three branches and L2\,M2\,S2 "
                 r"cascades all of them.}")
    lines.append(r"\label{tab:scale_order_multi}")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{4pt}")

    def panel(which, title):
        out = [r"\begin{minipage}{\linewidth}", r"\centering",
               r"{\scriptsize " + title + r"}\par\vspace{2pt}"]
        out.append(r"\begin{tabular}{l" + "c" * (n_src + 1) + "}")
        out.append(r"\toprule")
        out.append(r"Configuration & " + " & ".join(SRC_LABEL[s].replace(" (source)", "")
                                                     for s in SRCS) + r" & Mean \\")
        out.append(r"\midrule")
        for scheme, label in SO_ROWS:
            cells = [cell(data[scheme][s][0] if which == "cl" else data[scheme][s][1]
                          if data[scheme][s] else None, s, which) if data[scheme][s] else "—"
                     for s in SRCS]
            cells.append(cell(mean_of(scheme, which), "MEAN", which))
            out.append(f"{label} & " + " & ".join(cells) + r" \\")
        out.append(r"\bottomrule")
        out.append(r"\end{tabular}")
        out.append(r"\end{minipage}")
        return out

    lines += panel("cl", "(a) Closed set, Rank-1\\,/\\,EER (\\%)")
    lines.append(r"\vspace{6pt}\par\vspace{6pt}")
    lines += panel("tr", "(b) Transfer, mean over the four remaining databases, Rank-1\\,/\\,EER (\\%)")
    lines.append(r"\end{table*}")
    tex = TAB / "table5_multisrc.tex"
    tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", tex)

    # 论文里不落盘：多源域表只作为回复信/邮件佐证，输出到 tables_1src
    print("wrote", out)


if __name__ == "__main__":
    main()







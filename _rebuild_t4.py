# -*- coding: utf-8 -*-
"""从 paper.docx 取回表 4 的基线值（含对角线），与 taub3 的 ours 列合并后重建 tab_matrix.tex。"""
import json
import os
import re
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parent
PAP = Path(os.environ.get("CTSNET_PAPER_DIR", ROOT / "paper"))
TB = PAP / "tables"

OURS = {
    ("Tongji", "Tongji"): (99.17, 0.51), ("Tongji", "CASIA"): (93.06, 3.54),
    ("Tongji", "IITD"): (85.54, 7.17), ("Tongji", "PolyU"): (97.02, 2.27),
    ("Tongji", "COEP"): (94.79, 1.24),
    ("CASIA", "Tongji"): (80.75, 7.78), ("CASIA", "CASIA"): (97.66, 0.81),
    ("CASIA", "IITD"): (84.35, 7.56), ("CASIA", "PolyU"): (97.28, 1.41),
    ("CASIA", "COEP"): (93.87, 1.24),
    ("IITD", "Tongji"): (77.58, 9.17), ("IITD", "CASIA"): (92.18, 4.86),
    ("IITD", "IITD"): (92.17, 2.84), ("IITD", "PolyU"): (97.41, 1.33),
    ("IITD", "COEP"): (91.72, 1.24),
    ("PolyU", "Tongji"): (75.00, 10.18), ("PolyU", "CASIA"): (89.44, 5.17),
    ("PolyU", "IITD"): (81.41, 8.70), ("PolyU", "PolyU"): (99.61, 0.24),
    ("PolyU", "COEP"): (92.33, 2.46),
    ("COEP", "Tongji"): (67.92, 10.49), ("COEP", "CASIA"): (89.68, 4.18),
    ("COEP", "IITD"): (76.96, 10.01), ("COEP", "PolyU"): (92.24, 2.88),
    ("COEP", "COEP"): (95.71, 0.15),
}
MODELS = ["CTSNet (ours)", "CO3Net", "CompNet", "CCNet", "SF2Net", "ResNet-18"]
PAIR = re.compile(r"(\d+\.\d+)\s*/\s*(\d+\.\d+)")

doc = Document(str(PAP / "paper.docx"))
tab = None
for t in doc.tables:
    hdr = [c.text.strip() for c in t.rows[0].cells]
    if any("ours" in h for h in hdr):
        tab = t
        break
assert tab is not None, "table 4 not found"
hdr = [c.text.strip() for c in tab.rows[0].cells]
print("header:", hdr)

# 每行第 2 列是 "A→B" 或 "AB"；从第 3 列起是模型
NAMES = ["Tongji", "CASIA", "IITD", "PolyU", "COEP"]
base = {}
rows_out = []
for r in tab.rows[1:]:
    cells = [c.text.strip() for c in r.cells]
    label = cells[1].replace("\u2192", " ").replace("-", " ")
    found = []
    pos = 0
    while pos < len(label):
        hit = None
        for nm in NAMES:
            if label.startswith(nm, pos):
                hit = nm
                break
        if hit:
            found.append(hit)
            pos += len(hit)
        else:
            pos += 1
    if len(found) < 2:
        print("[skip label]", repr(cells[1]))
        continue
    src, tgt = found[0], found[1]
    row = {}
    for name, txt in zip(MODELS, cells[2:]):
        g = PAIR.search(txt)
        row[name] = (float(g.group(1)), float(g.group(2))) if g else None
    base[(src, tgt)] = row
    rows_out.append((src, tgt, row))

print("rows:", len(rows_out))
missing = [k for k in OURS if k not in base]
print("ours keys not in docx:", missing)
json.dump({f"{k[0]}|{k[1]}": base[k] for k in base}, open(PAP / "_canvas" / "t4_base.json", "w"),
          ensure_ascii=False, indent=1)

ORDER = [("Tongji", "Tongji"), ("Tongji", "CASIA"), ("Tongji", "IITD"),
         ("Tongji", "PolyU"), ("Tongji", "COEP"),
         ("CASIA", "Tongji"), ("CASIA", "CASIA"), ("CASIA", "IITD"),
         ("CASIA", "PolyU"), ("CASIA", "COEP"),
         ("IITD", "Tongji"), ("IITD", "CASIA"), ("IITD", "IITD"),
         ("IITD", "PolyU"), ("IITD", "COEP"),
         ("PolyU", "Tongji"), ("PolyU", "CASIA"), ("PolyU", "IITD"),
         ("PolyU", "PolyU"), ("PolyU", "COEP"),
         ("COEP", "Tongji"), ("COEP", "CASIA"), ("COEP", "IITD"),
         ("COEP", "PolyU"), ("COEP", "COEP")]
SPACER = {4, 9, 14, 19}
DIAG = {"Tongji": r"\textit{Tongji}$\to$\textit{Tongji}",
        "CASIA": r"\textit{CASIA}$\to$\textit{CASIA}",
        "IITD": r"\textit{IITD}$\to$\textit{IITD}",
        "PolyU": r"\textit{PolyU}$\to$\textit{PolyU}",
        "COEP": r"\textit{COEP}$\to$\textit{COEP}"}

lines = []
for idx, (s, t) in enumerate(ORDER):
    pairs = [OURS[(s, t)]] + [base[(s, t)].get(n) for n in MODELS[1:]]
    r1 = [p[0] for p in pairs if p]
    ee = [p[1] for p in pairs if p]
    br, be = max(r1), min(ee)
    txt = []
    for p in pairs:
        if p is None:
            txt.append("---")
            continue
        sa = r"\textbf{%.2f}" % p[0] if abs(p[0] - br) < 5e-3 else "%.2f" % p[0]
        sb = r"\textbf{%.2f}" % p[1] if abs(p[1] - be) < 5e-3 else "%.2f" % p[1]
        txt.append(f"{sa} / {sb}")
    nm = DIAG.get(s) if s == t else f"{s}$\\to${t}"
    lines.append(f"  &  {nm}  & " + " & ".join(txt) + r"  \\")
    if idx in SPACER:
        lines.append(r"\addlinespace[2pt]")

table = r"""\begin{table*}[t]
\centering
\caption{Within-dataset (diagonal, $A\to A$) and cross-dataset (off-diagonal, $A\to B$) Rank-1 / EER (\%) of the reproduced models on the five benchmarks. Each cell is one trained model, evaluated on the target dataset without any fine-tuning; the diagonal is the same run on its own test split. Best per row in bold.}
\label{tab:matrix}
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llcccccc@{}}
\toprule
Train $\to$ test & & CTSNet (ours) & CO$_3$Net & CompNet & CCNet & SF2Net & ResNet-18 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
(TB / "tab_matrix.tex").write_text(table, encoding="utf-8")
print("\n".join(lines))
print("[写出]", TB / "tab_matrix.tex")
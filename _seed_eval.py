# -*- coding: utf-8 -*-
"""τ 定版多 seed 评测：闭集 + 跨库，s0/s1/s2。

    python _seed_eval.py            # 全部
    python _seed_eval.py 0          # 只测 seed 0

输出 reports/tau_seeds.csv
"""
import csv
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
SCHEME = "ctsnet_vit128_w2048_tau"
SRC = ["Tongji", "CASIA", "IITD", "PolyU", "COEP"]
TGT = ["Tongji", "CASIA", "IITD", "PolyU", "COEP"]
W = ROOT / "model" / "ablation" / SCHEME / "weights"


def ckpt(ds, seed):
    return W / f"{ds}_weights" / f"{SCHEME}_t1_s{seed}" / "ckpts" / "best.pth"


def run(cmd):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    txt = (p.stdout or "") + (p.stderr or "")
    m = re.search(r"rank1=([\d.]+)\s+eer=([\d.]+)", txt)
    if not m:
        m2 = re.search(r"Rank-1[=: ]+([\d.]+).*?EER[=: ]+([\d.]+)", txt, re.S)
        if not m2:
            raise RuntimeError(f"no parse: {' '.join(map(str, cmd))}\n{txt[-600:]}")
        return float(m2.group(1)), float(m2.group(2))
    return float(m.group(1)), float(m.group(2))


def main():
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    out = ROOT / "reports" / "tau_seeds.csv"
    old = []
    if out.exists():
        old = [r for r in csv.DictReader(out.open(encoding="utf-8"))
               if int(r["seed"]) not in seeds]
    rows = [[r["seed"], r["src"], r["dst"], r["rank1"], r["eer"]] for r in old]
    for s in seeds:
        for src in SRC:
            cp = ckpt(src, s)
            if not cp.exists():
                print(f"[skip] seed {s} {src}: no ckpt")
                continue
            r1, eer = run([PY, "_probe_pth.py", "--exp", SCHEME, "--dataset", src,
                           "--ckpt", str(cp)])
            print(f"seed{s} {src:6s} -> {src:6s} {r1:.2f}/{eer:.2f}", flush=True)
            rows.append([s, src, src, f"{r1:.2f}", f"{eer:.2f}"])
            for tgt in TGT:
                if tgt == src:
                    continue
                r1, eer = run([PY, "_probe_cross_tta.py", "--exp", SCHEME,
                               "--train-ds", src, "--test-ds", tgt, "--ckpt", str(cp)])
                print(f"seed{s} {src:6s} -> {tgt:6s} {r1:.2f}/{eer:.2f}", flush=True)
                rows.append([s, src, tgt, f"{r1:.2f}", f"{eer:.2f}"])
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "src", "dst", "rank1", "eer"])
        w.writerows(rows)
    print(f"[写出] {out}  ({len(rows)} 行)")


if __name__ == "__main__":
    main()
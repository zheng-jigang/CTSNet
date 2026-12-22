# -*- coding: utf-8 -*-
"""测最终模型在 Tongji 测试集上的分支统计：均值/标准差、权重、范数、幅度占比"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

import config as C        # noqa: E402
import compat             # noqa: E402
import model as MR        # noqa: E402
from evaluate import make_loader  # noqa: E402

compat.prepare()
EXP = "ctsnet_vit128_w2048"

net = MR.get_model(EXP, 600).cuda().eval()
wd = MR.weights_dir(EXP, "Tongji") / f"{EXP}_s0" / "ckpts" / "best.pth"
st = torch.load(wd, map_location="cpu", weights_only=False)
net.load_state_dict(st["model"] if "model" in st else st, strict=True)

buf = {}
def mk(name):
    def h(m, i, o):
        buf[name] = o.detach()
    return h

net.fc1.register_forward_hook(mk("L"))
net.fc2.register_forward_hook(mk("M"))
net.fc3.register_forward_hook(mk("S"))
# 记录 ViT 输出宽度
vit_shape = {}
def hvit(m, i, o):
    vit_shape["out"] = tuple(o.shape)
net.vit1.register_forward_hook(hvit)

split_txt = C.split_dir("Tongji") / "test.txt"
loader = make_loader(split_txt, C.TRAIN_ARGS["img_size"], "none", None)

stats = {k: [0.0, 0.0, 0.0] for k in "LMS"}   # sum, sum_sq, norm_sum
w_sum = torch.zeros(3)
n = 0
with torch.no_grad():
    for imgs, labels in loader:
        imgs = imgs.cuda()
        net(imgs)
        st3 = torch.stack([buf["L"], buf["M"], buf["S"]], dim=1)
        att = F.softmax(st3.mean(dim=-1), dim=-1)
        w_sum += att.sum(0).cpu()
        b = imgs.shape[0]
        for i, k in enumerate("LMS"):
            f = buf[k].double()
            stats[k][0] += f.sum().item()
            stats[k][1] += (f ** 2).sum().item()
            stats[k][2] += f.norm(dim=1).sum().item()
        n += b

print("ViT out", vit_shape["out"])
w = (w_sum / n).tolist()
print("weights  %.4f %.4f %.4f" % tuple(w))
for k in "LMS":
    mean = stats[k][0] / (n * 2048)
    var = max(stats[k][1] / (n * 2048) - mean ** 2, 0.0)
    print(k, "mean %.3f  std %.3f  norm %.2f" % (mean, var ** 0.5, stats[k][2] / n))
norms = [stats[k][2] / n for k in "LMS"]
prod = [w[i] * norms[i] for i in range(3)]
s = sum(prod)
print("amplitude share", ["%.1f%%" % (100 * p / s) for p in prod])
print("equal-weight share", ["%.1f%%" % (100 * x / sum(norms)) for x in norms])

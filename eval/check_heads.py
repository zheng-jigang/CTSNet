# -*- coding: utf-8 -*-
"""
分类头一致性自检：确认参与比较的每个模型用的都是同一个 ArcFace 配置
    s = 30.0, m = 0.5, easy_margin = False
只有 embedding 维度（in_features）随架构不同，这是结构属性，不是超参差异。

用法：
    python test/check_heads.py                # 表格 + 断言
    python test/check_heads.py --no-forward   # 只查头，不做前向（更快）

输出可直接贴进 response letter：审稿人 2/3/4 质疑“各模型复现细节不明”，
这张表说明分类头严格同源。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

import config as C
import model as MR
from model.heads import ArcMarginProduct, ARCFACE_CFG, head_signature


def build_all(num_classes):
    """按统一入口构建全部参与比较的模型：返回 [(名字, 模型)]"""
    items = []
    for scheme in MR.list_models():
        items.append((scheme, MR.get_model(scheme, num_classes)))

    from model.CCNet import ccnet
    from model.CompNet import CompNet
    from model.sf2net import SF2Net
    from model.cnn import ResNet18, VGG16

    items += [("ccnet", ccnet(num_classes)), ("compnet", CompNet(num_classes)),
              ("sf2net", SF2Net(num_classes)), ("resnet18", ResNet18(num_classes)),
              ("vgg16", VGG16(num_classes))]
    return items


def find_head(net):
    for m in net.modules():
        if isinstance(m, ArcMarginProduct):
            return m
    return None


def main():
    ap = argparse.ArgumentParser("ArcFace 头一致性自检")
    ap.add_argument("--num-classes", type=int, default=None,
                    help="默认取 Tongji 的类别数")
    ap.add_argument("--no-forward", action="store_true", help="跳过前向检查")
    args = ap.parse_args()

    nc = args.num_classes or max(1, sum(1 for _ in open(
        C.split_dir("Tongji") / "label_map.csv", encoding="utf-8")) - 1)

    print(f"期望配置：s={ARCFACE_CFG['s']}, m={ARCFACE_CFG['m']}, "
          f"easy_margin={ARCFACE_CFG['easy_margin']}   classes={nc}")
    print(f"{'模型':<20}{'in_features':>12}{'s':>7}{'m':>7}{'easy':>7}"
          f"{'Params(M)':>11}{'前向':>15}")
    print("-" * 81)

    bad = []
    for name, net in build_all(nc):
        head = find_head(net)
        if head is None:
            bad.append((name, "找不到 ArcFace 头"))
            print(f"{name:<20}{'—':>12}{'—':>7}{'—':>7}{'—':>7}{'—':>11}{'缺失':>8}")
            continue
        sig = head_signature(head)
        same = (sig["s"] == ARCFACE_CFG["s"] and sig["m"] == ARCFACE_CFG["m"]
                and sig["easy_margin"] == ARCFACE_CFG["easy_margin"])
        if not same:
            bad.append((name, f"头配置不一致 {sig}"))

        fwd = "skip"
        if not args.no_forward:
            net.eval()
            with torch.no_grad():
                logits, feat = net(torch.zeros(1, 1, 128, 128))
            fwd = f"ok {tuple(logits.shape)}"
            if logits.shape[0] != 1 or logits.shape[1] != nc:
                bad.append((name, f"logits 形状异常 {tuple(logits.shape)}"))

        n = sum(p.numel() for p in net.parameters()) / 1e6
        print(f"{name:<20}{sig['in_features']:>12}{sig['s']:>7.1f}{sig['m']:>7.2f}"
              f"{str(sig['easy_margin']):>7}{n:>11.2f}{fwd:>15}")

    print("-" * 81)
    if bad:
        print("不一致项：")
        for name, why in bad:
            print(f"  [X] {name}: {why}")
        raise SystemExit(1)
    print(f"全部一致：{len(build_all(nc))} 个模型共用 s={ARCFACE_CFG['s']}, "
          f"m={ARCFACE_CFG['m']}, easy_margin={ARCFACE_CFG['easy_margin']} 的 ArcFace 头")


if __name__ == "__main__":
    main()
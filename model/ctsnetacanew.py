import torch
import torch.nn as nn
import torch.nn.functional as F


class CTSNetTempACA(nn.Module):
    def __init__(self, base_model, init_tau=0.743):
        super().__init__()
        self.base = base_model
        # 可学习温度系数
        self.tau = nn.Parameter(torch.tensor(init_tau, dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # 提取三支特征：x1:cb1(ViT), x2:cb2, x3:cb3  [B, D]
        x1, x2, x3 = self.base.extract_three_branches(x)
        stacked = torch.stack([x1, x2, x3], dim=1)  # [B, 3, D]

        score = stacked.mean(dim=-1)                # [B, 3]
        score = score / self.tau                    # 温度缩放
        attn = F.softmax(score, dim=-1).unsqueeze(-1) # [B,3,1]

        feat_concat = (stacked * attn).sum(dim=1)   # [B, D]
        logits = self.base.arcface_head(feat_concat)
        return logits, feat_concat

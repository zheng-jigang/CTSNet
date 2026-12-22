# 01_code 目录结构（2026-12-12 整理后）

总占用约 20.3 GB，其中 `model/` 的 `best.pth` 约 19 GB。

```
01_code/
├─ train.py                 原始训练实现（优化器/余弦退火/早停/存 best.pth）
│                           环境变量：CTSNET_NUM_WORKERS=0 单进程；
│                                     CTSNET_AUG="affine"/"affine+erase" 开启加强增强
├─ train_reuse.py           训练入口包装：复用 train.py，只换 build_model 与权重落盘目录
├─ config.py / compat.py    路径与模型注册（ORDER_MODELS / FUSION_MODELS / BASELINES）
├─ PalmprintDataset.py      数据读取（cv2 resize + torchvision 变换）
├─ run_all.py / run.py      批量跑实验
├─ run_aug1.ps1             当前增强配方对照队列（IITD/CASIA × CTSNet/CCNet，seed 7）
├─ run_queue3.ps1           COEP 长跑 + no-Transformer 重训队列（已结束）
│
├─ dataset/                 各库 split 与 label_map（train/val/test.txt），只读
├─ model/
│   ├─ <基线>/               ccnet / co3net / compnet / sf2net / resnet18
│   │   └─ weights/<数据集>_weights/<方案>_s<seed>/{ckpts,visual,train_log.txt,eval_test.json}
│   └─ ablation/<方案>/      本文方案（ctsnet_orig、八种 L-M-S 配置、novit、fusion_*、
│       ├─ model.py          各融合/归一化变体）；每个方案一个包，暴露 build()
│       └─ weights/...       同上结构
├─ reports/                 结果 CSV（论文表格的唯一数据源）
│   └─ _superseded/         历史中间结果：旧 run_log、tradeoff_*、cross_* 试验分支、
│                           已废弃的 *_scoz/table_closed_cross 等（仅留痕，不再引用）
├─ logs/                    训练/评测的 stdout、stderr、队列日志（按时间追加）
├─ test/                    评测与建表脚本（evaluate.py、cross_dataset.py、
│                           build_matrix_cells.py、build_tab_*.py、branch_*.py、update_letter_*.py）
└─ _archive/                归档：run_logs_20261212（原 reports 里的 .log/.err）、
                            scripts_obsolete（已失效的 run_*.ps1）
```

## 约定

1. **权重**：每个 run 目录保留 `best.pth`（约 185 MB）；`last.pth` 只是断点续训用，
   训练结束后已统一清理（本轮释放 17.3 GB），需要续训会重新生成。
2. **结果**：新实验的数字先进 `reports/*.csv`，再由 `test/build_*.py` 生成
   `02_paper/visualcomputer_r2/tables/*.tex`，不手改表格。
3. **日志**：训练输出写 `logs/`；`reports/` 不再存放 `.log/.err`。
4. **归档**：不再被脚本引用的中间产物移到 `reports/_superseded/` 或 `_archive/`，
   不直接删除，便于回溯审稿意见里的历史数字。
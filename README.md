# CTSNet: A Complementary Texture-Scale Network for Robust Contactless Palmprint Recognition

Reference implementation, evaluation and table-generation code for

> **CTSNet: A Complementary Texture-Scale Network for Robust Contactless Palmprint Recognition**
> Jigang Zheng, *The Visual Computer* (major revision under review).

The model couples three branches: a large-scale branch that applies a first-order competitive
Gabor response and feeds it to a lightweight Transformer encoder, two local branches that apply a
cascaded (second-order) Gabor response, and a score-calibration module that lets the three branches
compete through four learnable scalars. The submitted configuration is

```
model/ablation/ctsnet_vit128_w2048_taub3/model.py     # 45.57M parameters, D = 2048, ViT width 128
```

## Repository layout

```
config.py                     paths, dataset registry, scheme lists, training defaults
train.py                      training loop for every model (optimiser, schedule, checkpoints)
train_reuse.py                scheme-aware wrapper around train.py (resolves where weights go)
train_ft.py                   optional second-stage fine-tuning
augment.py                    the single input pipeline shared by all models
PalmprintDataset.py           dataset reader (one "path label" pair per line)
compat.py                     path setup and seeding helpers
model/
  backbone.py                 competitive Gabor block and Transformer encoder (original CTSNet code)
  base.py                     Gabor bank, competitive block wrapper, aggregation
  heads.py                    ArcFace head (s = 30, m = 0.5) used by every model in the paper
  cnn.py                      plain CNN baselines (ResNet-18, VGG-16)
  ctsnet_taub3.py             the submitted model as a single readable file
  CCNet.py, CompNet.py, sf2net.py, SF2Net/, co3net/   re-implementations of the compared models
  registry.json               name -> module map for the 27 schemes below
  ablation/<scheme>/model.py  submitted model, scale-order grid, aggregation rules
eval/
  evaluate.py                 closed-set Rank-1, open-set EER, ROC, optional perturbation
  cross_eval.py               source -> target transfer, one cell or the full matrix
  perturb.py                  brightness / blur / noise / down-sampling operators
  profile_eff.py              parameter, MAC and latency measurement
  check_heads.py              verifies that every model uses the same ArcFace head
dataset/<name>/{train,val,test}.txt, label_map.csv, stats.json
                              identity-disjoint splits used in the paper (seed 42, 10% / 10%)
reports/*.csv                 measurements behind every reported table
run_taub3_all.ps1, run_taub3_seeds.ps1, run_robust_seeds.ps1, run_vit128w2048_batch.ps1
                              batch launchers used for the reported runs
```

Only the schemes that appear in the paper are shipped:

| Group | Schemes |
| --- | --- |
| Submitted model | `ctsnet_vit128_w2048_taub3` (45.57M at 600 classes) |
| Aggregation study, Table 6 | `ctsnet_vit128_w2048`, `_tau`, `_l2`, `_znl`, `_catlin`, `fusion_equal_v128`, `fusion_fixed_v128`, `fusion_chanattn_v128`, `fusion_mlp_v128` |
| Scale-order grid, Table 5 | `ctsnet_so_{l1m1s1,l1m1s2,l1m2s1,l2m1s1,l2m1s2,l2m2s1,l2m2s2,novit}` and the same eight with `_tb` (final aggregation) |
| Parent implementation | `ctsnet_vit128`, imported by the width-2048 variants |
| Compared baselines | `co3net`, `compnet`, `ccnet`, `sf2net`, `resnet18` |

## Environment

Python 3.12 and PyTorch 2.6 (CUDA 12.4); a single 8 GB GPU is enough for training at 128 x 128.

```
pip install -r requirements.txt
```

## Data

Six contactless palmprint databases are used: Tongji, CASIA, IITD, PolyU, COEP and REST, plus the
four bands of the PolyU multispectral database. Download them from their original providers and
point the code at your copy:

```
set CTSNET_DATA_ROOT=D:\path\to\datasets     # PowerShell
export CTSNET_DATA_ROOT=/path/to/datasets    # bash
```

If the variable is unset, `<repository>/datasets` is assumed.

Each database is expected as `<root>/<identity>/<image>.tif`. The splits in
`dataset/<name>/{train,val,test}.txt` hold absolute paths from the machine the experiments ran on;
either rewrite the prefix or regenerate them with

```
python dataset/prepare_splits.py --root <your_root>/<name> --name <name>
```

which reproduces the same policy (identity-disjoint, seed 42, 10% validation and 10% test, at least
five images per identity, small identities forced into validation and test).

## Training

```
python train_reuse.py --scheme ctsnet_vit128_w2048_taub3 --dataset Tongji --seed 0 --epochs 100 --patience 15
```

Every model in the paper — CTSNet and the compared networks — is trained through this entry point
with AdamW (lr 1e-4, weight decay 1e-5, cosine schedule), batch size 32, and one augmentation
recipe shared by all of them (`augment.py`, recipe `paper`): random horizontal flip, colour jitter
(brightness and contrast 0.2), affine jitter (rotation +-7 deg, translation 3%, scale 0.95-1.05) and
random erasing (p = 0.25, 2-8% of the area). Evaluation uses the deterministic pipeline only.
Early stopping monitors validation accuracy: 100 epochs with patience 15 for CTSNet, 80 epochs with
patience 10 for the compared models. Checkpoints go to
`model/<scheme>/weights/<dataset>_weights/<scheme>_s<seed>/ckpts/best.pth`.

Useful environment variables: `CTSNET_NUM_WORKERS=0` if the data loader dead-locks on Windows,
`CTSNET_PYTHON` to pin the interpreter used by the batch drivers.

`run_taub3_all.ps1`, `run_taub3_seeds.ps1`, `run_robust_seeds.ps1` and
`run_vit128w2048_batch.ps1` are the batch launchers used for the reported runs.

## Evaluation

```
python eval/evaluate.py --dataset Tongji --exp ctsnet_vit128_w2048_taub3 --split test
python eval/evaluate.py --dataset Tongji --exp ctsnet_vit128_w2048_taub3 --split test --perturb blur --level 9
python eval/cross_eval.py --exp ctsnet_vit128_w2048_taub3 --train-ds Tongji --test-ds CASIA IITD PolyU COEP REST
python eval/cross_eval.py --exp ctsnet_vit128_w2048_taub3 --train-ds Tongji CASIA IITD PolyU COEP REST \
    --test-ds Tongji CASIA IITD PolyU COEP REST --csv reports/matrix_6x6.csv
python eval/profile_eff.py --exp ctsnet_vit128_w2048_taub3 --dataset Tongji
```

Cross-dataset evaluation discards the source classifier, so no target image, label or template
takes part in training or model selection.

## Reported numbers and how to regenerate them

| Result | Data in `reports/` |
| --- | --- |
| Table 4, full transfer matrix | `cross_6x6_taub3_s0.csv` |
| Table 5, scale-order grid, four sources | `table5_multisrc.csv` |
| Table 7, per-branch truncation | `taub3_branch.csv` |
| Table 8, perturbation study | `tau_robust.csv`, `taub3_robust.csv` |
| Table 9, accuracy/efficiency | measured with `eval/profile_eff.py` on the same GPU as the paper |
| Table 10, multispectral matrix | `multispec_summary.csv` (per cell), `multispec_agg.csv` (averages) |
| Response letter Table R2, three seeds | `cross_6x6_taub3_s{0,1,2}.csv`, `multiseed.csv` |

`reports/cross_6x6_taub3_s0.csv` reproduces the seed-0 row of the paper (99.17 / 0.51 on Tongji and
87.53 / 5.14 over the twenty transfer cells); seeds 1 and 2 give 87.17 / 5.39 and 87.38 / 5.18.

## Model variants

`model/ctsnet_taub3.py` is the submitted model as one readable file. The function that scores the
three branches is still called `ACA` for continuity with the earlier implementation, although it now
applies a temperature-scaled softmax plus a learned per-branch offset, initialised from the branch
lengths ($\delta = 0.20$, bias $(-0.200, +0.115, +0.085)$). Aggregation variants used in the
ablation (plain ACA, learned temperature only, per-branch $L_2$, main-branch $z$-score,
concatenation, equal / fixed / channel-attention / MLP weighting) live in `model/ablation/` and
differ from the submitted model only in the combination of the three branch embeddings.

## Weights

Trained weights are not in this repository (about 45 GB for all variants). They are available from
the corresponding author on reasonable request, together with the evaluation logs.

## Contact

Jigang Zheng, School of Software, Northwestern Polytechnical University —
zhengjigang@mail.nwpu.edu.cn
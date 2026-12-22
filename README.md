# CTSNet: scale-dependent texture order for contactless palmprint recognition

Reference implementation, evaluation and table-generation code for the paper

> **CTSNet: allocating Gabor texture order to scale for cross-dataset contactless palmprint recognition**
> Jigang Zheng et al., submitted to *Machine Vision and Applications* (major revision under review).

The model couples three branches: a large-scale branch that applies a first-order competitive
Gabor response and feeds it to a lightweight Transformer encoder, two local branches that apply a
cascaded (second-order) Gabor response, and a score-calibration module that lets the three branches
compete through four learnable scalars. The released configuration is

```
model/ablation/ctsnet_vit128_w2048_taub3/model.py      # 45.57M parameters, D = 2048, ViT width 128
```

## Repository layout

```
config.py                     paths, dataset registry, run bookkeeping
run.py, train.py, train_reuse.py, train_ft.py, run_all.py
                              training entry points (train.py is the original trainer)
PalmprintDataset.py           dataset reader (path label per line)
compat.py                     small shims for torch / timm compatibility
model/
  base.py                     Gabor bank, competitive block, Transformer encoder, aggregation
  heads.py                    ArcFace head (s = 30, m = 0.5) used by every model in the paper
  pre.py, cnn.py              preprocessing and CNN helpers
  ctsnetold.py, ctsnet_z.py, ctsnet_temper.py, ctsnet_taub2.py, ctsnet_taub3.py
                              successive CTSNet implementations (see "Version note")
  CCNet.py, CompNet.py, sf2net.py, co3net/   re-implementations of the compared models
  ablation/<scheme>/model.py  76 model variants: scale-order grid, fusion rules, width, and the
                              temperature / offset / calibration variants
dataset/<name>/{train,val,test}.txt, label_map.csv, stats.json
                              identity-disjoint splits used in the paper, plus the split policy
                              (seed 42, val/test 10% each) recorded in stats.json
reports/*.csv                 measurements behind the reported tables
_probe_pth.py                 closed-set evaluation of one checkpoint
_probe_cross_tta.py           cross-dataset evaluation (source head discarded)
_matrix6.py                   full N x N transfer matrix
_seed_eval.py, _seed_stats.py three-seed repeats (reports/cross_6x6_taub3_s{0,1,2}.csv)
_rebuild_t4.py, _rebuild_table5_multi.py, _build_tables_taub3.py, _build_robust_tables.py,
_eff_taub3.py                 table generation from the CSVs above
_fig_*.py                     kernel, branch-score, Grad-CAM and weight-flow figures
```

## Environment

Python 3.12, PyTorch 2.6.0 + CUDA 12.4, a single 8 GB GPU is enough for training at
128 x 128. Install with

```
pip install -r requirements.txt
```

## Data

Six contactless palmprint databases are used: Tongji, CASIA, IITD, PolyU, COEP and REST.
Download them from their original providers. Each database is expected as

```
<root>/<identity>/<image>.tif
```

The splits in `dataset/<name>/{train,val,test}.txt` are one `path label` pair per line. **The paths
in these files are absolute and point at the machine the experiments were run on.** Either rewrite
the prefix, or regenerate the splits with

```
python dataset/prepare_splits.py --root <your_root>/<name> --name <name>
```

which reproduces the same policy (identity-disjoint, seed 42, 10% validation and 10% test, at least
five images per identity, small identities forced into validation/test).

## Training

```
python train.py --exp ctsnet_vit128_w2048_taub3 --dataset Tongji --seed 0
```

Every model in the paper — CTSNet and the compared networks — is trained through this entry point
with AdamW (lr 1e-4, weight decay 1e-5, cosine schedule), batch size 32, random affine
augmentation (rotation +-7 deg, translation 3%, scale 0.95-1.05), early stopping on the validation
split: 100 epochs with patience 15 for CTSNet, 80 epochs with patience 10 for the compared models.
Checkpoints are written to `model/<scheme>/weights/<dataset>_weights/<scheme>_t1_s<seed>/ckpts/best.pth`.

`run_taub3_all.ps1`, `run_taub3_seeds.ps1`, `run_robust_seeds.ps1` and
`run_vit128w2048_batch.ps1` are the batch launchers used for the reported runs.

## Evaluation

```
python _probe_pth.py      --exp ctsnet_vit128_w2048_taub3 --dataset Tongji  --ckpt <best.pth>
python _probe_cross_tta.py --exp ctsnet_vit128_w2048_taub3 --train-ds Tongji --test-ds CASIA --ckpt <best.pth>
python _matrix6.py  --exp ctsnet_vit128_w2048_taub3          # full transfer matrix
python _seed_eval.py 0 1 2                                   # three independent runs
```

Cross-dataset evaluation discards the source classifier, so no target image, label or template
takes part in training or model selection.

## Reported numbers and how to regenerate them

| Result | Script | Data |
| --- | --- | --- |
| Table 4, full transfer matrix | `_rebuild_t4.py` | `reports/cross_6x6_taub3_s0.csv` |
| Table 5, scale-order grid, 4 sources | `_rebuild_table5_multi.py` | `reports/table5_multisrc.csv` |
| Table 7, per-branch truncation | `_build_tables_taub3.py` | branch embeddings from the checkpoint |
| Table 8, perturbation study | `_build_robust_tables.py` | `reports/tau_robust.csv` |
| Table 9, accuracy/efficiency | `_eff_taub3.py` | measured on the same GPU as the paper |
| Response letter Table R2, three seeds | `_seed_stats.py` | `reports/cross_6x6_taub3_s0/s1/s2.csv` |

`reports/cross_6x6_taub3_s0.csv` reproduces the seed-0 row of the paper (99.17 / 0.51 on Tongji and
87.53 / 5.14 over the twenty transfer cells); seeds 1 and 2 give 87.17 / 5.39 and 87.38 / 5.18.

## Version note

`model/ctsnetold.py` is the original implementation with the competitive aggregation inlined in the
forward pass; `ctsnet_z.py` keeps the same scoring with a z-score front end; `ctsnet_temper.py`
adds the learnable softmax temperature; `ctsnet_taub2.py` and `ctsnet_taub3.py` add the per-branch
offsets with the two length-quota initialisations. The submitted model is
`ablation/ctsnet_vit128_w2048_taub3`. The function that scores the three branches is still called
`ACA` for continuity with the earlier implementation, although it now applies a temperature-scaled
softmax plus a fixed offset prior.

## Weights

Trained weights are not in this repository (about 45 GB for all variants). They are available from
the corresponding author on reasonable request, together with the evaluation logs.

## Contact

Jigang Zheng, School of Software, Northwestern Polytechnical University —
zhengjigang@mail.nwpu.edu.cn
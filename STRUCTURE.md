# Repository map and conventions

```
config.py                 paths, dataset registry, model lists, training defaults
train.py                  one training loop for every model (AdamW, cosine schedule, early stop)
train_reuse.py            scheme + dataset + seed -> weight directory, then calls train.py
train_ft.py               optional second-stage fine-tuning
augment.py                the single input pipeline (train / eval) shared by all models
PalmprintDataset.py       txt-list dataset reader (one "image_path label" pair per line)
compat.py                 path setup, seeding and checkpoint helpers used by the analysis scripts
run_all.py, run.py        batch drivers for the full experiment grid
model/                    CTSNet implementations, base blocks and re-implemented baselines
  backbone.py             competitive Gabor block and Transformer encoder of the original CTSNet
  base.py, heads.py       shared Gabor bank / aggregation and the ArcFace head
  registry.json           scheme name -> module, 76 entries
  ablation/<scheme>/      scale-order grid, fusion rules, width and calibration variants
eval/                     closed set, open set, perturbation and efficiency measurement
dataset/<name>/           identity-disjoint train/val/test lists, label map, statistics
reports/*.csv             the measurements behind the reported tables
```

## Conventions

1. **Weights.** Each run writes `model/<scheme>/weights/<dataset>_weights/<run_tag>/`
   with `ckpts/best.pth` (selected on validation accuracy), `ckpts/last.pth` (resume),
   `train_log.txt` and `visual/training_curves.png`. Weights are not distributed with the
   repository; see the README.
2. **Results.** New numbers go into `reports/*.csv` first and the tables are rebuilt from
   those CSVs by the `_build_*.py` / `_rebuild_*.py` scripts. LaTeX tables are never edited
   by hand, so every reported value can be traced back to a run.
3. **Splits.** `dataset/<name>/{train,val,test}.txt` are frozen; regenerate them only with
   `dataset/prepare_splits.py`, which reproduces the published policy (identity-disjoint,
   seed 42, 10 % validation and 10 % test).
4. **Paths.** Nothing outside the repository is hard-coded: the dataset root comes from
   `CTSNET_DATA_ROOT`, the interpreter from `CTSNET_PYTHON`, and the vendored backbone can
   be redirected with `CTSNET_BACKBONE`.
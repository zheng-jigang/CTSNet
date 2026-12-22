# Repository map and conventions

```
config.py                 paths, dataset registry, scheme lists, training defaults
train.py                  one training loop for every model (AdamW, cosine schedule, early stop)
train_reuse.py            scheme + dataset + seed -> weight directory, then calls train.py
train_ft.py               optional second-stage fine-tuning
augment.py                the single input pipeline (train / eval) shared by all models
PalmprintDataset.py       txt-list dataset reader (one "image_path label" pair per line)
compat.py                 path setup and seeding helpers
model/                    CTSNet, its ablations and the re-implemented baselines
  backbone.py             competitive Gabor block and Transformer encoder of the original CTSNet
  base.py, heads.py       shared Gabor bank / aggregation and the ArcFace head
  ctsnet_taub3.py         the submitted model as a single file
  registry.json           scheme name -> module, 27 entries
  ablation/<scheme>/      submitted model, scale-order grid, aggregation rules
eval/                     closed set, cross-dataset transfer, perturbation, efficiency
dataset/<name>/           identity-disjoint train/val/test lists, label map, statistics
reports/*.csv             the measurements behind every reported table
```

## Conventions

1. **Weights.** Each run writes `model/<scheme>/weights/<dataset>_weights/<run_tag>/`
   with `ckpts/best.pth` (selected on validation accuracy), `ckpts/last.pth` (resume),
   `train_log.txt` and `visual/training_curves.png`. Weights are not distributed with the
   repository; see the README.
2. **Results.** Numbers enter `reports/*.csv` first; the LaTeX tables of the paper are built
   from those files and never edited by hand, so every reported value traces back to a run.
3. **Splits.** `dataset/<name>/{train,val,test}.txt` are frozen; regenerate them only with
   `dataset/prepare_splits.py`, which reproduces the published policy (identity-disjoint,
   seed 42, 10 % validation and 10 % test).
4. **Paths.** Nothing outside the repository is hard-coded: the dataset root comes from
   `CTSNET_DATA_ROOT`, the interpreter from `CTSNET_PYTHON`, and the vendored backbone can
   be redirected with `CTSNET_BACKBONE`.
5. **Scope.** Only the 27 schemes that appear in the paper are kept; anything else tried
   during the revision stays out of the release.
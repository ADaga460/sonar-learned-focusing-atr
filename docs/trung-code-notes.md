# Notes on Trung Hoang's code

Two-stage hierarchy (GitHub: `3D-Hierarchical-Classification`):

1. **First Classifier (Bi-Conv-LSTM):** resonant vs. non-resonant, 20 depth slices, `First Model` data (475 targets).
2. **Second Classifier (Domain Enrich / JTCV):** munition vs. shotput vs. cylinder on 230 resonant targets.
   Branches: along-track MIP DenseNet, cross-track MIP DenseNet, multi-slice DenseNet encoder + bidirectional
   ConvLSTM over depth, plus a slice-reconstruction decoder. Epochs 1–25 reconstruction only; then
   CE + 0.01·SmoothL1 + 0.005·(1 − MS-SSIM).

## Known issues

| Issue | Where | Effect |
| --- | --- | --- |
| Cross-track image written into the along-track array | local `Create_H5_PNG2H5_No_Aug.py` | Cross-track input all zeros |
| Along-track / cross-track swapped in augmented copies; MIPs not rotated with slices | `create_HDF5_Augmentation.py` (GitHub + local) | Half the training samples have views mislabeled |
| Validation split taken after augmentation (644/92) | GitHub `train.py` | Rotated copies in train and val; inflated val accuracy |
| Test set used as validation; every checkpoint scored on test | local `train.py`, `test.py` | Optimistic reported accuracy |
| Softmax before CrossEntropyLoss | local `model_AT.py` | Loss floors at ~0.55 |
| `init_lr=opt.lr` default and undefined `num_epochs` | GitHub `train.py` | Script crashes on start |
| Imports `Preporcessing_fromH5`, `utils.py` in repo root, `pytorch-msssim` hyphenated | GitHub repo | Imports fail until fixed |
| Raw input concatenated into decoder's last stage | `model.py` | Reconstruction nearly free; weak auxiliary task |
| Labels inferred from folder ID ranges | H5 scripts | Silent mislabeling if IDs are not contiguous per class |

The `Results/` runs on the share used a clean 161/23 split from the 184 no-aug set and show no softmax
floor, so the paper's numbers likely came from an unreleased version.

## Dataset findings (Dec 4, 2026, `scripts/check_leakage.py` on `80 pct - 184 samples`, along-track MIPs)

- **Duplicates:** 114 of 184 targets have a pixel-identical twin (correlation 1.000) under another ID,
  e.g. Munition 14/55, 4/45, 13/54 (many pairs 41 IDs apart). Plain k-fold puts copies in both train and test.
  If copies also span Trung's 80/20 split, his test set overlapped training; unverified until the
  46-sample test folder is recovered.
- **Size shortcut:** Munition PNGs are all 107x99; some Shotput and Steel_Alu PNGs are 108x103.
- **Brightness differs by class:** mean intensity 73.8 (Munition), 66.7 (Shotput), 51.4 (Steel_Alu).
  A classifier on size and brightness alone reaches 0.867 balanced accuracy (chance 0.333).
  Physical or export artifact: open question for ARL.
- **PNGs are stored in color** (possibly a colormap); the loader converts to grayscale.
- First baseline before these fixes (plain 5-fold, whole-image resize): along-track 1.000, cross-track 0.982,
  both 0.994, slices 0.910 balanced accuracy. Not valid: inflated by the duplicates and the size cue.

Fixes in `scripts/train_2d.py`: duplicates grouped into the same fold (StratifiedGroupKFold, also for the
validation slice), 98x98 center crop before resizing, optional `--norm per-image` to remove brightness.

## Baseline after fixes (Dec 4, 2026)

ResNet-18 (ImageNet weights), 5-fold StratifiedGroupKFold with copies grouped, 98x98 center crop, CPU run
(G6 GPU unavailable: driver/library mismatch pending reboot). 114 distinct targets out of 184 (70 copies).
Balanced accuracy, mean ± std over folds:

| Input | Brightness kept | Brightness removed (`--norm per-image`) |
| --- | --- | --- |
| Along-track MIP | 0.947 ± 0.053 | 0.971 ± 0.043 |
| Cross-track MIP | 0.966 ± 0.055 | 0.950 ± 0.046 |
| Both MIPs | 0.924 ± 0.077 | not run |
| 20 depth slices | not run | not run |

- Grouping duplicates dropped along-track from 1.000 to ~0.95: the first run was inflated.
- Removing brightness changes results by ~2 points either way: the model is not relying on brightness.
- Steel_Alu recall is ~100%; nearly all errors are Munition vs. Shotput.
- Differences between inputs are within one standard deviation; ~23 distinct targets per test fold cannot separate them.
- Test metrics still count copies of a target separately; scoring each distinct target once is a pending refinement.

## Image export (Dec 24, 2026, from 14 sample PNGs in the "sonar images" deck)

- The PNGs use a 254-color palette (black, navy, slate, gold, white), not grayscale or a standard
  matplotlib map. All observed colors lie on one smooth curve, so the mapping back to intensity rank is
  exact (re-coloring reproduces every image pixel for pixel). Saved as `src/data/svss_colormap.npy`.
- Every image spans the whole palette, so each was stretched to its own range on export: absolute
  brightness is not comparable between images or between depth slices. Linear vs. dB scaling unknown.
- The loader now converts through the palette instead of converting color to gray; earlier 2D baseline
  numbers were computed with the plain gray conversion.

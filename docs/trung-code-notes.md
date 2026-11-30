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

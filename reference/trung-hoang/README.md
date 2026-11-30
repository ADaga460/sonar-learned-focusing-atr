# Trung Hoang's code (reference, unmodified)

Original code by Trung Hoang (Penn State) for the TGRS 2023 paper "Resonant Scattering-Inspired Deep Networks
for Munition Detection in 3D Sonar Imagery" (doi:10.1109/TGRS.2023.3324223). Copied here unmodified for
internal lab reference; fixes and new work go in `src/` so changes stay visible as diffs against this copy.
The original repository has no license file, so do not redistribute or make this repository public without
asking Trung and the PI.

| Folder | Source | What it is |
| --- | --- | --- |
| `github-3f0ff7b/` | https://github.com/trungpsu1210/3D-Hierarchical-Classification at commit `3f0ff7b1fb0ba343b1fca495dd1b9bc4a4261dff` (2024-01-23) | Published version: First Classifier (Bi-Conv-LSTM, resonant vs. non-resonant) and Second Classifier (Domain Enrich / JTCV, 3-class) |
| `jointly-train-local/` | Lab share, `trung\3D Sonar Classification\Second Stage\Implementation\Jointly Train\` (scripts only) | Working copy of the 3-class model; `train.py` is set to the along-track + cross-track ablation |

Neither version runs as-is; see `docs/trung-code-notes.md` for the known issues.

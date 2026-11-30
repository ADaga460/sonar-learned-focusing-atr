# Sonar learned-focusing ATR

Automated target recognition (ATR) that combines focused and unfocused sonar imagery and learns the
focusing parameters from the classification loss. This implements Fig. 8 / Section 3.2 of the 2025 ONR
proposal ("Focusing of Resonant Texture for Echoed ATR").

## Idea

- **Focused image formation:** a Physical Parameter Learner learns the focal range β and delay τ of the
  range-hybrid reconstruction (Eqs. 1–7) from raw echoes, producing a focused image (RF).
- **Primary task:** an encoder takes the focused (RF) and unfocused delay-and-sum (UF) images; an ATR head
  classifies from the encoded features.
- **Auxiliary task:** a decoder reconstructs RF and UF from the features during training only.

Hypothesis: RF + UF with learned β, τ beats either input alone.

## Plan

| Phase | Work | Needs |
| --- | --- | --- |
| 1 | Clean baseline: fix known bugs in Trung's JTCV code, leak-free 161/23/46 split by target, reproduce 3-class result | Data in hand |
| 2 | Two-input encoder → ATR → decoder, with Trung's along-track / cross-track MIPs as RF / UF placeholders | Data in hand |
| 3 | Real paired delay-and-sum and range-hybrid images at fixed β, τ; UF vs RF vs both | Paired RF/UF data or a simulator |
| 4 | Eqs. 1–7 as a differentiable layer; learn β, τ from the ATR loss | Raw echoes + range-hybrid code |

Evaluation: accuracy, balanced accuracy, per-class recall and confusion matrix, as mean ± std over
5 folds; checkpoints chosen on validation only.

## Layout

```
src/models/   network components (encoder, ATR head, decoder, focusing layer)
src/data/     dataset loading and splits
scripts/      entry points (prepare data, train, evaluate)
configs/      experiment settings
docs/         notes (prior code review, references)
reference/    Trung Hoang's original code, unmodified (see reference/trung-hoang/README.md)
data/         local data, not tracked (see data/README.md)
experiments/  run outputs, not tracked
```

## Setup (lab GPU machine E5-EE-VUM-G6)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## References

- T. Hoang et al., "Resonant Scattering-Inspired Deep Networks for Munition Detection in 3D Sonar Imagery,"
  IEEE TGRS 61, 2023. doi:10.1109/TGRS.2023.3324223
- Trung Hoang's code: https://github.com/trungpsu1210/3D-Hierarchical-Classification
- 2025 ONR proposal, Section 3.2 and Figs. 7–8

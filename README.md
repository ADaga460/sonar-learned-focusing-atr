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

## Run the 2D baseline

`scripts/train_2d.py` trains a 2D classifier (ResNet-18, ImageNet weights) on Trung's PNGs directly,
with 5-fold stratified cross-validation. Each fold picks its checkpoint on a validation slice of the
training folds and scores the held-out fold once. Labels come from the class folders, and the
along-track / cross-track images are never swapped.

The 184-target set contains pixel-identical copies of targets under different IDs, and the PNG size
differs by class (see `docs/trung-code-notes.md`). By default the script therefore keeps copies in the
same fold and center-crops to 98x98 before resizing. `--norm per-image` also removes brightness;
`--no-group` reproduces the leaky setup for comparison. `scripts/check_leakage.py` reruns the checks.

```bash
DATA="$HOME/Dataset/Second Stage/Dataset 80-20 Jointly Train/80 pct - 184 samples"
python scripts/train_2d.py --data-root "$DATA" --dry-run          # check the data loads
python scripts/train_2d.py --data-root "$DATA" --views at,ct      # one run (~minutes on a TITAN Xp)
bash scripts/run_baselines.sh "$DATA"                             # at / ct / at,ct / slices, x2 norms
```

`--views` picks the input channels: `at` and `ct` are the MIPs, `slices` stacks the 20 depth slices as
channels, and `proj` collapses the slices into five top-down maps (max, mean, std, peak depth, energy
centroid depth) that keep how energy is spread over depth, where resonance shows up. Views combine, e.g.
`--views at,ct,proj`. See `docs/figures/projection_explainer.png` (synthetic illustration) and run
`scripts/visualize_projections.py` to render real targets. Augmentation respects the geometry: MIPs get only left-right flips (their vertical axis is
depth); slices also get 90-degree rotations. Results land in `experiments/<run>/results.json`.

## Resonant vs. non-resonant with an activation-map loss

`scripts/train_cam.py` (plan from the Dec. 2026 meeting with Srijit). Data: Trung's `First Model` set,
IDs 1-245 non-resonant and 246-475 resonant (slices only). Each target becomes a side view built from
its 20 depth slices (depth runs down; `--side both` puts the two horizontal directions side by side).
A box around the resonance region (target plus the ringing below it, found automatically or drawn by
hand) becomes the ground-truth map; non-resonant targets get an empty map. A ResNet-18 predicts the
class and a class activation map; loss = cross-entropy + lambda x map loss, where the map loss is a
depth-weighted, rarity-balanced BCE computed per vertical strip (`--strips 8`) and averaged.
`--strip-mode separate` runs each strip through the network on its own instead of cutting one map.

```bash
FM="$HOME/Dataset/Second Stage/First Model"
python scripts/show_resonance_boxes.py --data-root "$FM" --n 12    # check the auto boxes first
python scripts/train_cam.py --data-root "$FM" --dry-run           # counts, boxes found, duplicates
python scripts/train_cam.py --data-root "$FM"                     # 5 folds; results.json + maps_fold0.png
python scripts/train_cam.py --data-root "$FM" --lambda-cam 0      # same without the map loss, for comparison
```

No lab access? `scripts/make_synthetic_data.py` writes a synthetic stand-in in the same folder format
(toy targets, not sonar data) so the whole pipeline can be run and debugged on a laptop.

Two data facts this relies on (see `src/data/colormap.py`, `src/data/resonance.py`): the PNGs are drawn
with a 254-color palette, which is undone exactly before any intensity math, and every slice was
stretched to the full palette on export, so each depth row of a side view is normalized against its own
background. Fix wrong boxes by editing the JSON that `show_resonance_boxes.py` writes and passing it with
`--boxes`. With equal-width strips, averaging the per-strip losses equals one depth-weighted average over
the image; the strips matter for `--strip-mode separate` or if strips are later weighted differently.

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

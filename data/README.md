# Data

Data is not tracked in git. Keep it under `data/` locally (ignored) or point scripts at its location.

## Sources

- **Trung Hoang's SVSS dataset (placeholder data):** lab share,
  `\\130.203.197.160\Data\4TB SSD\trung\3D Sonar Classification\Second Stage\Dataset\`
  - `Dataset 80-20 Jointly Train/80 pct - 184 samples/`: 3-class training set
    (58 munition, 55 shotput, 71 steel/aluminum; IDs 1-58, 59-113, 114-184)
  - `Dataset 80-20 Jointly Train/20 pct - 46 samples/`: test set (the copy on G6 is incomplete; re-copy)
  - `Second Model/`: all 230 resonant targets
  - `First Model/`: 475 targets for the resonant vs. non-resonant classifier (slices only)
  - Each target folder: `MultiSlices/` (20 PNG depth slices), `AlongTrack/` and `CrossTrack/` (1 PNG MIP each)
- **Paired focused/unfocused (RF/UF) imagery and raw echoes:** not yet available; requested.

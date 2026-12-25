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
- **Public linear AirSAS dataset** (Blanford et al. 2024, Scientific Data; figshare doi 10.6084/m9.figshare.26961892,
  CC BY): `python scripts/get_airsas.py` fetches chosen scenes into `data/airsas/scenes/` (about 178 MB each) without
  downloading the 92 GB zip. Each `tXeY_NN.h5` holds, per microphone `ch1`..`ch4`: `ts` raw echoes (1001 pings x 3000
  samples) and `img_re`/`img_im` complex delay-and-sum image (767 x 1667); and `na/` with per-ping `position`,
  `temperature`, `humidity` and the image grid `xVec`, `yVec`, `zPlane`. t1 = solid sphere, t2 = hollow sphere.
- **Range-hybrid (focused) imagery:** not in the release; to be formed from the raw echoes.

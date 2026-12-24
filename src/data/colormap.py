"""Undo the color palette Trung's SVSS PNGs were exported with.

The PNGs are not grayscale: echo strength was drawn with a 254-step palette running
black -> navy -> slate -> gold -> white. Treating the RGB as gray scrambles the order of
intensities, so any thresholding or "high intensity" logic must run on the recovered index.

`svss_colormap.npy` holds the palette, darkest first. It was recovered from the exported
images themselves (all 254 distinct colors in a sample of real slices and MIPs lie on one
smooth curve, steps of at most 6 RGB units), so the mapping back is exact for these files.
The scale is the palette's rank, 0 = darkest, 1 = brightest; whether the export was linear
or in dB is not known. Pure black also fills padding around the data.
"""

from __future__ import annotations

import os

import numpy as np

_LUT = np.load(os.path.join(os.path.dirname(__file__), "svss_colormap.npy")).astype(np.int32)  # (254, 3) RGB
_CACHE: dict[int, float] = {}


def _key(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0].astype(np.int64) << 16) | (rgb[..., 1].astype(np.int64) << 8) | rgb[..., 2].astype(np.int64)


def is_palette_image(bgr: np.ndarray) -> bool:
    """True if the image is in color (channels differ), i.e. drawn with the palette."""
    return bgr.ndim == 3 and not (np.array_equal(bgr[..., 0], bgr[..., 1]) and np.array_equal(bgr[..., 1], bgr[..., 2]))


def to_intensity(bgr: np.ndarray) -> np.ndarray:
    """Map an OpenCV BGR palette image to float32 intensity in [0, 1] by nearest palette color."""
    rgb = bgr[..., ::-1]
    keys = _key(rgb)
    uniq, inv = np.unique(keys, return_inverse=True)
    missing = [k for k in uniq.tolist() if k not in _CACHE]
    if missing:
        m = np.array(missing, dtype=np.int64)
        cols = np.stack([(m >> 16) & 255, (m >> 8) & 255, m & 255], axis=1)
        idx = ((cols[:, None, :] - _LUT[None]) ** 2).sum(-1).argmin(1)
        for k, i in zip(missing, idx):
            _CACHE[k] = float(i) / (len(_LUT) - 1)
    vals = np.array([_CACHE[k] for k in uniq.tolist()], dtype=np.float32)
    return vals[inv].reshape(keys.shape)


def to_palette(intensity: np.ndarray) -> np.ndarray:
    """Inverse of to_intensity: draw [0, 1] intensities with the palette (BGR uint8). For tests and figures."""
    idx = np.clip(np.rint(intensity * (len(_LUT) - 1)), 0, len(_LUT) - 1).astype(np.int64)
    return _LUT[idx][..., ::-1].astype(np.uint8)

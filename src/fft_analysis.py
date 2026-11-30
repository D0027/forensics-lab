"""Frequency-domain check.

Up-sampling layers in many generators leave periodic peaks in the high-frequency
spectrum. We remove the radial average and look for isolated outlier peaks.
This is a *heuristic* - treat it as a hint, not evidence.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .utils import to_gray


def run_fft(img: Image.Image, size: int = 512) -> dict:
    g = to_gray(img)
    h, w = g.shape
    s = min(h, w, size)
    y0, x0 = (h - s) // 2, (w - s) // 2
    g = g[y0 : y0 + s, x0 : x0 + s]
    g = g - g.mean()
    g = g * np.outer(np.hanning(s), np.hanning(s)).astype(np.float32)

    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
    c = s // 2
    yy, xx = np.indices(mag.shape)
    r = np.hypot(yy - c, xx - c).astype(np.int32)
    prof = np.bincount(r.ravel(), mag.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    resid = mag - prof[r]

    rmax = c
    region = (r > 0.3 * rmax) & (r < 0.95 * rmax) & (np.abs(yy - c) > 3) & (np.abs(xx - c) > 3)
    vals = resid[region]
    if vals.size < 50:
        return {"name": "FFT", "score": 0.0, "map": None, "vis": None, "peak_z": 0.0}
    z = (vals - vals.mean()) / (vals.std() + 1e-6)
    peak_z = float(z.max())
    score = float(np.clip((peak_z - 6.0) / 10.0, 0, 1))

    vis = (np.clip((mag - mag.min()) / (np.ptp(mag) + 1e-6), 0, 1) * 255).astype(np.uint8)
    vis = cv2.cvtColor(cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    return {"name": "FFT", "score": score, "map": None, "vis": Image.fromarray(vis), "peak_z": peak_z}

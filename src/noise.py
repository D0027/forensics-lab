"""Noise-residual consistency.

A real camera sensor leaves fairly uniform noise. Spliced, retouched, denoised or
generated regions tend to have a different local noise level.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .utils import adaptive_block, block_var, grid_to_result, robust_z, to_gray


def run_noise(img: Image.Image, block: int = 32) -> dict:
    gray = to_gray(img)
    med = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
    resid = gray - med

    bs = adaptive_block(gray.shape, block)
    var = block_var(resid, bs)
    z = robust_z(np.log1p(var))
    heat, score = grid_to_result(z, gray.shape, bs, two_sided=True)  # too noisy OR too clean

    r = np.abs(resid)
    vis = np.clip(r / max(float(np.percentile(r, 99.5)), 1.0), 0, 1)
    return {
        "name": "Noise",
        "map": heat,
        "score": score,
        "vis": Image.fromarray((vis * 255).astype(np.uint8)),
        "block": bs,
    }

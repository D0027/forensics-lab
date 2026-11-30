"""Error Level Analysis.

Re-save as JPEG at a known quality and look at the difference. Regions with a different
compression history (pasted / retouched) react differently to the re-save.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

from .utils import adaptive_block, block_mean, grid_to_result, robust_z, to_gray


def run_ela(img: Image.Image, quality: int = 90, block: int = 32, texture_norm: bool = True) -> dict:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    a = np.asarray(img, dtype=np.float32)
    b = np.asarray(resaved, dtype=np.float32)
    diff = np.abs(a - b).max(axis=2)  # strongest channel error per pixel

    # Pretty visualisation (classic amplified ELA image)
    scale = 255.0 / max(float(diff.max()), 1.0)
    vis = Image.fromarray(np.clip(np.abs(a - b) * scale, 0, 255).astype(np.uint8))

    bs = adaptive_block(diff.shape, block)
    grid = block_mean(diff, bs)
    if texture_norm:
        # ELA is naturally higher on edges/texture; divide by local gradient energy.
        g = to_gray(img)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
        tex = block_mean(np.sqrt(gx**2 + gy**2), bs)
        grid = grid / (0.5 + 0.5 * tex / (np.median(tex) + 1e-3))
    z = robust_z(np.log1p(grid))  # log domain: relative change matters, not raw pixel units
    heat, score = grid_to_result(z, diff.shape, bs, two_sided=False)
    return {"name": "ELA", "map": heat, "score": score, "vis": vis, "quality": quality, "block": bs}

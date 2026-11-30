"""Shared helpers: image loading, block statistics, robust z-scores, heatmap overlay."""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1600  # downscaling destroys forensic traces, so keep this generous


def load_image(data: bytes, max_side: int = MAX_SIDE) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    return img


def to_gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float32)


def adaptive_block(shape: tuple[int, int], block: int) -> int:
    """Shrink the block size for small images so we always get a usable grid."""
    h, w = shape
    return int(max(4, min(block, min(h, w) // 4)))


def block_mean(m: np.ndarray, b: int) -> np.ndarray:
    h, w = m.shape
    H, W = (h // b) * b, (w // b) * b
    return m[:H, :W].reshape(H // b, b, W // b, b).mean(axis=(1, 3))


def block_var(m: np.ndarray, b: int) -> np.ndarray:
    h, w = m.shape
    H, W = (h // b) * b, (w // b) * b
    return m[:H, :W].reshape(H // b, b, W // b, b).var(axis=(1, 3))


def robust_z(x: np.ndarray, min_scale: float = 0.12) -> np.ndarray:
    """Robust z-score (median/MAD) with a floor on the scale.

    The floor stops perfectly uniform inputs (MAD ~ 0, e.g. an image that was already
    saved at the ELA quality) from turning tiny differences into huge z-scores.
    """
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return (x - med) / max(1.4826 * mad, min_scale)


def grid_to_result(
    z: np.ndarray, shape: tuple[int, int], block: int, two_sided: bool = False
) -> tuple[np.ndarray, float]:
    """Turn a grid of robust z-scores into (full-res map in [0,1], score in [0,1]).

    Map uses an *absolute* scale (z<=1.5 -> 0, z>=6.5 -> 1) so clean images stay cool
    instead of being stretched to look suspicious.
    """
    zz = np.abs(z) if two_sided else z
    score = float(np.clip((np.percentile(zz, 99) - 2.0) / 6.0, 0, 1))
    g = np.clip((zz - 1.5) / 5.0, 0, 1).astype(np.float32)
    h, w = shape
    H, W = g.shape[0] * block, g.shape[1] * block
    up = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    up = np.pad(up, ((0, h - H), (0, w - W)), mode="edge")
    k = max(3, (block // 2) * 2 + 1)
    up = cv2.GaussianBlur(up, (k, k), 0)
    return np.clip(up, 0, 1), score


def resize_map(m: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    if m.shape == (h, w):
        return m
    return cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def colorize(m: np.ndarray, cmap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """float map [0,1] -> RGB uint8."""
    u8 = (np.clip(m, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(u8, cmap), cv2.COLOR_BGR2RGB)


def overlay(img: Image.Image, heat: np.ndarray, alpha: float = 0.6) -> Image.Image:
    base = np.asarray(img.convert("RGB"), dtype=np.float32)
    heat = resize_map(heat, base.shape[:2])
    color = colorize(heat).astype(np.float32)
    a = (alpha * np.clip(heat, 0, 1) ** 0.8)[..., None]
    out = base * (1 - a) + color * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

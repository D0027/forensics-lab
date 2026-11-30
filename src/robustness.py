"""Robustness lab: how much do the scores move after common 'laundering' operations?"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from .cnn import CNNDetector
from .pipeline import Settings, analyze


def _jpeg(q: int):
    def f(img: Image.Image) -> Image.Image:
        b = io.BytesIO()
        img.save(b, "JPEG", quality=q)
        b.seek(0)
        return Image.open(b).convert("RGB")

    return f


def _resize_half(img: Image.Image) -> Image.Image:
    w, h = img.size
    return img.resize((max(8, w // 2), max(8, h // 2)), Image.LANCZOS)


def _crop80(img: Image.Image) -> Image.Image:
    w, h = img.size
    dx, dy = int(w * 0.1), int(h * 0.1)
    return img.crop((dx, dy, w - dx, h - dy))


def _blur(img: Image.Image) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(1.2))


def _noise(img: Image.Image) -> Image.Image:
    a = np.asarray(img, dtype=np.float32)
    rng = np.random.default_rng(0)
    return Image.fromarray(np.clip(a + rng.normal(0, 4, a.shape), 0, 255).astype(np.uint8))


TRANSFORMS = [
    ("Original", lambda im: im),
    ("JPEG q95", _jpeg(95)),
    ("JPEG q75", _jpeg(75)),
    ("JPEG q50", _jpeg(50)),
    ("Resize 50%", _resize_half),
    ("Crop 80%", _crop80),
    ("Blur 1.2px", _blur),
    ("Add noise", _noise),
]


def run_robustness(img: Image.Image, detector: CNNDetector | None, s: Settings) -> pd.DataFrame:
    rows = []
    for name, fn in TRANSFORMS:
        out = analyze(fn(img), raw_bytes=None, detector=detector, s=s, with_cam=False)  # no EXIF: transforms strip it
        r = out["results"]
        row = {"Transform": name}
        for k in ("ELA", "Noise", "FFT", "CNN"):
            row[k] = None if k not in r or r[k].get("score") is None else round(float(r[k]["score"]), 3)
        row["Overall"] = round(out["fused"]["overall"], 3)
        rows.append(row)
    return pd.DataFrame(rows)

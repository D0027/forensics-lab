"""Create a tampered demo image (copy-move splice) to test the lab.

    python scripts/make_demo.py input.jpg --out demo_spliced.jpg
"""
import argparse

import numpy as np
from PIL import Image, ImageFilter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="demo_spliced.jpg")
    ap.add_argument("--size", type=float, default=0.22, help="patch size as fraction of the short side")
    a = ap.parse_args()

    img = Image.open(a.input).convert("RGB")
    w, h = img.size
    p = int(min(w, h) * a.size)
    rng = np.random.default_rng(7)
    sx, sy = int(rng.integers(0, w - p)), int(rng.integers(0, h - p))
    dx, dy = int(rng.integers(0, w - p)), int(rng.integers(0, h - p))

    patch = img.crop((sx, sy, sx + p, sy + p)).rotate(6, resample=Image.BICUBIC)
    patch = patch.filter(ImageFilter.GaussianBlur(0.6))
    mask = Image.new("L", (p, p), 0)
    mask.paste(255, (p // 8, p // 8, p - p // 8, p - p // 8))
    mask = mask.filter(ImageFilter.GaussianBlur(p // 14))
    img.paste(patch, (dx, dy), mask)
    img.save(a.out, quality=92)
    print(f"saved {a.out}  (patch pasted at x={dx}, y={dy}, size={p})")


if __name__ == "__main__":
    main()

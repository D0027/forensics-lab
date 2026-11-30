import io

import numpy as np
from PIL import Image

from src.fusion import fuse
from src.noise import run_noise
from src.ela import run_ela
from src.pipeline import Settings, analyze
from src.utils import load_image

RNG = np.random.default_rng(0)


def _scene(h=480, w=640, noise=3.0, seed=0):
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 120 + 60 * np.sin(x / 90) * np.cos(y / 70)
    tex = r.normal(0, 6, (h, w)).astype(np.float32)
    tex = np.asarray(Image.fromarray(np.clip(tex + 128, 0, 255).astype(np.uint8)).resize((w, h)), np.float32) - 128
    img = np.stack([base, base * 0.9 + 10, base * 0.8 + 20], -1) + tex[..., None] * 0.5
    img += r.normal(0, noise, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def _jpeg_bytes(img, q):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    return b.getvalue()


def _spliced():
    base = Image.open(io.BytesIO(_jpeg_bytes(_scene(seed=1, noise=3), 75))).convert("RGB")  # previously compressed
    patch = _scene(h=120, w=140, seed=2, noise=9)  # different noise, never compressed
    base.paste(patch, (360, 200))
    return Image.open(io.BytesIO(_jpeg_bytes(base, 95))).convert("RGB"), (200, 320, 360, 500)  # y0,y1,x0,x1


def test_load_and_shapes():
    data = _jpeg_bytes(_scene(), 90)
    img = load_image(data)
    out = analyze(img, data, detector=None, s=Settings(use_cnn=False))
    assert set(out["results"]) == {"ELA", "Noise", "FFT", "EXIF"}
    assert out["fused"]["map"].shape == (img.size[1], img.size[0])
    for r in out["results"].values():
        assert 0.0 <= r["score"] <= 1.0
    assert 0.0 <= out["fused"]["overall"] <= 1.0


def test_noise_map_localises_splice():
    img, (y0, y1, x0, x1) = _spliced()
    m = run_noise(img)["map"]
    inside, outside = m[y0:y1, x0:x1].mean(), np.delete(m.ravel(), np.s_[0:0]).mean()
    assert inside > outside * 2, (inside, outside)


def test_clean_scores_lower_than_spliced():
    clean = Image.open(io.BytesIO(_jpeg_bytes(_scene(seed=3), 90))).convert("RGB")
    spliced, _ = _spliced()
    s = Settings(use_cnn=False)
    a = analyze(clean, None, None, s)["fused"]["overall"]
    b = analyze(spliced, None, None, s)["fused"]["overall"]
    assert b > a, (a, b)
    assert a < 0.3, a  # clean synthetic image must not be flagged


def test_tiny_image_does_not_crash():
    img = Image.fromarray(RNG.integers(0, 255, (40, 50, 3), dtype=np.uint8))
    analyze(img, None, None, Settings(use_cnn=False))


def test_fuse_without_cnn_renormalises():
    f = fuse({"ELA": {"score": 1.0, "map": np.ones((10, 10), np.float32)}}, (10, 10))
    assert abs(f["overall"] - 1.0) < 1e-6

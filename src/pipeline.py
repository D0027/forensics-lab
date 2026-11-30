"""Run every forensic lens on an image and fuse the output."""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from .cnn import CNNDetector
from .ela import run_ela
from .exif_analysis import run_exif
from .fft_analysis import run_fft
from .fusion import fuse
from .noise import run_noise


@dataclass
class Settings:
    ela_quality: int = 90
    block: int = 32
    texture_norm: bool = True
    use_cnn: bool = True


def analyze(
    img: Image.Image,
    raw_bytes: bytes | None = None,
    detector: CNNDetector | None = None,
    s: Settings | None = None,
    with_cam: bool = True,
) -> dict:
    s = s or Settings()
    results: dict[str, dict] = {
        "ELA": run_ela(img, s.ela_quality, s.block, s.texture_norm),
        "Noise": run_noise(img, s.block),
        "FFT": run_fft(img),
    }
    if raw_bytes is not None:
        results["EXIF"] = run_exif(raw_bytes)
    if s.use_cnn and detector is not None:
        results["CNN"] = detector.predict(img, with_cam=with_cam)
    h, w = img.size[1], img.size[0]
    fused = fuse(results, (h, w))
    return {"results": results, "fused": fused}

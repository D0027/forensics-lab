"""Combine per-method scores and maps into one verdict + fused suspicion heatmap."""
from __future__ import annotations

import numpy as np

from .utils import resize_map

BASE_WEIGHTS = {"ELA": 0.20, "Noise": 0.15, "FFT": 0.10, "EXIF": 0.15, "CNN": 0.40}

VERDICTS = [
    (0.30, "Likely authentic", "No strong signs of manipulation"),
    (0.55, "Inconclusive", "Some weak signals - do not rely on this alone"),
    (0.75, "Suspicious", "Multiple signals point to editing or generation"),
    (1.01, "Likely edited / AI-generated", "Strong, consistent signals"),
]


def fuse(results: dict[str, dict], shape: tuple[int, int]) -> dict:
    avail = {k: r for k, r in results.items() if r.get("score") is not None}
    if not avail:
        return {"overall": 0.0, "label": "No data", "note": "", "map": np.zeros(shape, np.float32), "agreement": 0, "weights": {}}

    wsum = sum(BASE_WEIGHTS[k] for k in avail)
    weights = {k: BASE_WEIGHTS[k] / wsum for k in avail}
    overall = float(sum(weights[k] * avail[k]["score"] for k in avail))

    # Hard evidence (embedded AI-generation metadata) should not be diluted by the average.
    if "EXIF" in avail and avail["EXIF"]["score"] >= 0.9:
        overall = max(overall, 0.9)

    # Spatial map: methods with real signal count more than methods that found nothing.
    num = np.zeros(shape, np.float32)
    den = 0.0
    for k, r in avail.items():
        if r.get("map") is None:
            continue
        w = BASE_WEIGHTS[k] * (0.25 + float(r["score"]))
        num += w * resize_map(r["map"], shape)
        den += w
    fused = np.clip(num / den, 0, 1) if den > 0 else np.zeros(shape, np.float32)
    if fused.max() > 0:  # light stretch so the strongest region is visible, but not to full range on clean images
        fused = np.clip(fused / max(float(fused.max()), 0.35), 0, 1)

    agreement = sum(1 for r in avail.values() if r["score"] >= 0.5)
    label, note = next((l, n) for t, l, n in VERDICTS if overall < t)
    return {"overall": overall, "label": label, "note": note, "map": fused, "agreement": agreement, "weights": weights, "n_methods": len(avail)}

"""CNN branch: EfficientNet-B0 binary classifier (real=0, fake=1) + Grad-CAM.

torch is imported lazily so the app still works (classical forensics only) without it
or without a trained checkpoint.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "detector.pth")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401

        return True
    except Exception:
        return False


def build_model(pretrained: bool = False):
    """Must match the architecture used in notebooks/01_train_detector.ipynb."""
    import torch.nn as nn
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    m = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
    return m


class CNNDetector:
    def __init__(self, path: str = MODEL_PATH):
        self.path = path
        self.model = None
        self.meta: dict = {}
        self.error: str | None = None
        self.img_size = 224
        if not torch_available():
            self.error = "PyTorch is not installed."
        elif not os.path.exists(path):
            self.error = f"No checkpoint found at {os.path.relpath(path)}."
        else:
            self._load()

    @property
    def available(self) -> bool:
        return self.model is not None

    def _load(self):
        import torch

        try:
            ckpt = torch.load(self.path, map_location="cpu", weights_only=True)
            self.model = build_model(False)
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.eval()
            self.img_size = int(ckpt.get("img_size", 224))
            self.meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        except Exception as e:
            self.model, self.error = None, f"Failed to load checkpoint: {e}"

    def _tensor(self, img: Image.Image):
        import torch

        x = img.convert("RGB").resize((self.img_size, self.img_size), Image.BICUBIC)
        a = np.asarray(x, dtype=np.float32) / 255.0
        a = (a - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
        return torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0)

    def predict(self, img: Image.Image, with_cam: bool = True) -> dict:
        if not self.available:
            return {"name": "CNN", "score": None, "map": None, "error": self.error}
        import torch

        x = self._tensor(img)
        cam = None
        if with_cam:
            cam, prob = self._gradcam(x)
        else:
            with torch.no_grad():
                prob = float(torch.sigmoid(self.model(x)).item())
        return {"name": "CNN", "score": prob, "map": cam, "error": None}

    def _gradcam(self, x):
        import cv2
        import torch

        store: dict = {}
        layer = self.model.features[-1]

        def fwd_hook(_m, _i, out):
            store["a"] = out.detach()
            out.register_hook(lambda g: store.__setitem__("g", g.detach()))

        h = layer.register_forward_hook(fwd_hook)
        try:
            self.model.zero_grad()
            logit = self.model(x.requires_grad_(False)).squeeze()
            logit.backward()
            prob = float(torch.sigmoid(logit).item())
            w = store["g"].mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((w * store["a"]).sum(dim=1)).squeeze().cpu().numpy()
        finally:
            h.remove()
        cam = cam / (cam.max() + 1e-8)
        cam = cv2.resize(cam.astype(np.float32), (self.img_size, self.img_size), interpolation=cv2.INTER_CUBIC)
        # Scale by confidence so a "looks real" image does not glow red
        return np.clip(cam, 0, 1) * prob, prob

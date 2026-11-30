"""Metadata / provenance check (EXIF, PNG text chunks, C2PA marker)."""
from __future__ import annotations

import io

from PIL import ExifTags, Image

EDITORS = ("photoshop", "gimp", "lightroom", "snapseed", "canva", "affinity", "pixlr", "paint.net", "picsart", "facetune")
AI_TOOLS = ("midjourney", "stable diffusion", "dall-e", "dall·e", "firefly", "comfyui", "automatic1111", "novelai", "invokeai", "sdxl", "leonardo", "ideogram", "imagen")
AI_KEYS = ("parameters", "prompt", "workflow", "sd-metadata", "invokeai_metadata")


def run_exif(data: bytes) -> dict:
    flags: list[tuple[str, str]] = []  # (severity, message)
    fields: dict[str, str] = {}
    score = 0.0
    try:
        img = Image.open(io.BytesIO(data))
        exif = img.getexif()
        fmt = img.format
        info = dict(img.info)
    except Exception as e:  # corrupt / unsupported
        return {"name": "EXIF", "score": 0.0, "fields": {}, "flags": [("info", f"Could not read metadata: {e}")]}

    tags = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
    try:
        tags.update({ExifTags.TAGS.get(k, str(k)): v for k, v in exif.get_ifd(0x8769).items()})
    except Exception:
        pass
    for k in ("Make", "Model", "Software", "DateTime", "DateTimeOriginal", "LensModel", "ExposureTime", "FNumber", "ISOSpeedRatings"):
        if k in tags:
            fields[k] = str(tags[k]).strip("\x00 ")
    fields["Format"] = str(fmt)

    if not tags:
        score += 0.25
        flags.append(("warn", "No EXIF at all - normal for screenshots/social media, but also typical of AI or scrubbed images."))

    sw = fields.get("Software", "").lower()
    if any(t in sw for t in AI_TOOLS):
        score += 0.9
        flags.append(("bad", f"Software tag names an AI generator: '{fields['Software']}'."))
    elif any(t in sw for t in EDITORS):
        score += 0.4
        flags.append(("warn", f"Image was processed by an editor: '{fields['Software']}'."))

    for k, v in info.items():
        kl = str(k).lower()
        text = str(v).lower()
        if kl in AI_KEYS or "steps:" in text or any(t in text for t in AI_TOOLS):
            score += 0.9
            flags.append(("bad", f"Embedded generation metadata found in '{k}' chunk."))
            break

    dt, dto = fields.get("DateTime"), fields.get("DateTimeOriginal")
    if dt and dto and dt != dto:
        score += 0.2
        flags.append(("warn", f"Modified after capture ({dto} -> {dt})."))
    if bool(fields.get("Make")) != bool(fields.get("Model")):
        score += 0.1
        flags.append(("warn", "Camera Make/Model are inconsistent (one is missing)."))
    if b"c2pa" in data[:200000] or b"jumb" in data[:200000]:
        flags.append(("info", "Content Credentials (C2PA) marker present - inspect with a C2PA verifier for signed provenance."))
    if not flags:
        flags.append(("ok", "Metadata looks internally consistent. This proves nothing - metadata is trivially editable."))

    return {"name": "EXIF", "score": float(min(score, 1.0)), "fields": fields, "flags": flags}

# 🕵️ Fake vs Real Photo Forensics Lab

> Five independent forensic lenses + a CNN with Grad-CAM, fused into one verdict and one suspicion heatmap — **with a built-in robustness lab that shows when the detector breaks.**

![demo](assets/demo.gif)
<!-- Replace with a GIF: upload image -> verdict -> heatmap -> Robustness tab -->

**Live demo:** _add your Streamlit Cloud / Hugging Face Spaces link here_

---

## Why this project is different

Most "deepfake detector" repos print one confident number. This one:

- shows **per-lens evidence** (ELA, noise, FFT, EXIF, CNN) so you can see *why* it thinks something
- **localises** suspicious regions with a fused heatmap
- ships a **Robustness tab** that re-compresses / resizes / blurs your image and shows how fast each signal collapses
- is upfront about failure modes (see [Limitations](#honest-limitations))

## The lenses

| Lens | What it checks | Strong at | Weak at |
|------|----------------|-----------|---------|
| **ELA** | Re-saves as JPEG and diffs; different compression history lights up | Classic splices / retouching in JPEGs | Screenshots, social-media re-uploads |
| **Noise residual** | Block-wise sensor-noise consistency (median-filter residual) | Pasted regions, local denoising/smoothing | Flat skies, blown highlights, HDR |
| **FFT** | Periodic high-frequency peaks after removing the radial mean | Some up-sampling (GAN/diffusion) fingerprints | Resized or compressed images |
| **EXIF / provenance** | Editor tags, AI-generator tags, PNG prompt chunks, modified-after-capture, C2PA marker | Un-scrubbed AI/Photoshop files | Anything with metadata stripped |
| **CNN + Grad-CAM** | EfficientNet-B0 real-vs-fake classifier | Generators seen in training | New generators, domain shift |

## Pipeline

```
                 ┌─ ELA (texture-normalised, log-domain robust z) ─┐
                 ├─ Noise residual consistency ────────────────────┤
Upload ─▶ load ─▶├─ FFT peak detector ─────────────────────────────┼─▶ fusion ─▶ verdict + score
                 ├─ EXIF / provenance flags ───────────────────────┤        └▶ fused heatmap overlay
                 └─ EfficientNet-B0 + Grad-CAM (optional) ─────────┘
                                                   │
                                  Robustness lab: JPEG q95/75/50 · resize · crop · blur · noise
```

**Fusion:** overall score = weighted mean of the available lenses (weights renormalise if the CNN is off). Embedded AI-generation metadata is treated as hard evidence and is not diluted by the average. The heatmap weights each lens by its base weight × (0.25 + its own score), so a lens that found nothing doesn't wash out one that did.

**Scoring detail:** block statistics → median/MAD robust z-scores (with a scale floor so perfectly uniform inputs don't explode) → absolute-scale maps, so clean images stay cool instead of being min-max stretched into a fake "hotspot".

## Quick start

```bash
git clone https://github.com/<you>/forensics-lab && cd forensics-lab
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

No GPU or trained model needed — without `models/detector.pth` the app runs the four classical lenses and the CNN panel explains how to enable it.

Generate a tampered test image from any photo:

```bash
python scripts/make_demo.py my_photo.jpg --out demo_spliced.jpg
```

## Train the CNN (Kaggle, free GPU)

1. Open `notebooks/01_train_detector.ipynb` on Kaggle, attach **CIFAKE** (and optionally **140k Real and Fake Faces**), set accelerator to **GPU**, Internet **On**.
2. *Run All* (~15–25 min).
3. Download `detector.pth` from the Output tab → put it in `models/` **or** upload it in the app sidebar.

The notebook trains with robustness-aware augmentation (random JPEG / blur / down-up-scale), reports AUC + ROC + confusion matrix, produces a robustness table and Grad-CAM samples, and verifies that the checkpoint loads exactly as the app loads it.

### Results

_Fill these in from your notebook output — they are the most valuable part of your README._

| Test set | Accuracy | AUC |
|----------|---------:|----:|
| In-distribution (same dataset) | _ | _ |
| JPEG q70 | _ | _ |
| JPEG q50 | _ | _ |
| Resize 50% | _ | _ |
| **Cross-dataset (train A → test B)** | _ | _ |

## Project structure

```
forensics-lab/
├── app.py                      # Streamlit UI (8 tabs)
├── src/
│   ├── ela.py                  # Error Level Analysis
│   ├── noise.py                # noise-residual consistency
│   ├── fft_analysis.py         # frequency-domain peaks
│   ├── exif_analysis.py        # metadata / provenance
│   ├── cnn.py                  # EfficientNet-B0 + Grad-CAM (lazy torch import)
│   ├── fusion.py               # score + heatmap fusion
│   ├── pipeline.py             # runs every lens
│   ├── robustness.py           # laundering-transform lab
│   └── utils.py                # blocks, robust z, overlays
├── notebooks/01_train_detector.ipynb
├── scripts/make_demo.py        # builds a spliced test image
├── tests/test_pipeline.py      # pytest: localisation, no false alarm on clean, edge cases
├── models/                     # put detector.pth here (git-ignored)
└── requirements.txt
```

## Tests

```bash
pytest -q
```

Covers: output shapes and score ranges, splice localisation on a synthetic composite, a clean image staying below the "inconclusive" band, tiny-image safety, and fusion renormalisation.

## Deploy

- **Streamlit Community Cloud:** push to GitHub → New app → `app.py`. For a lighter build use CPU torch by adding `--extra-index-url https://download.pytorch.org/whl/cpu` as the first line of `requirements.txt`, or drop torch to run classical lenses only.
- **Hugging Face Spaces:** SDK = Streamlit, upload the repo; commit `detector.pth` with Git LFS.

## Honest limitations

- **Not proof.** Scores are heuristics, not calibrated probabilities. Do not use for legal, journalistic or moderation decisions.
- **Social media kills evidence.** WhatsApp/Instagram/X recompress and strip metadata; ELA and EXIF become near-useless. The Robustness tab demonstrates this on your own image.
- **Generalisation is the open problem.** The CNN learns its training generators' artefacts; new generators (Midjourney, SDXL, Flux…) often evade it. CIFAKE is also 32×32, so it teaches low-resolution artefacts — add higher-resolution data for real photos.
- **False positives exist.** Smooth backgrounds, HDR, denoising apps, beauty filters and upscaling all trigger noise/FFT lenses.
- **Adversarial robustness: none.** A motivated attacker can defeat every lens here.

## Roadmap ideas

- Copy-move detection (SIFT/ORB keypoint matching)
- JPEG ghost + double-quantisation lens
- PRNU camera fingerprinting against reference photos
- Calibrated fusion (logistic regression on labelled data instead of fixed weights)
- Batch mode + CSV export

## License

MIT — see `LICENSE`.

"""Forensics Lab - Streamlit app.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import pandas as pd
import streamlit as st

from src.cnn import MODEL_PATH, CNNDetector, torch_available
from src.pipeline import Settings, analyze
from src.robustness import run_robustness
from src.utils import colorize, load_image, overlay, pil_to_png_bytes

st.set_page_config(page_title="Forensics Lab", page_icon="🕵️", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.verdict {border-radius: 14px; padding: 18px 22px; margin-bottom: 8px; border: 1px solid rgba(128,128,128,.25);}
.verdict h2 {margin: 0; font-size: 1.7rem;}
.verdict p {margin: 4px 0 0 0; opacity: .8;}
.v-good {background: rgba(46,160,67,.14);} .v-mid {background: rgba(210,153,34,.16);}
.v-warn {background: rgba(219,109,40,.18);} .v-bad {background: rgba(218,54,51,.18);}
.flag {padding: 8px 12px; border-radius: 8px; margin: 6px 0; font-size: .95rem;}
.f-bad {background: rgba(218,54,51,.16);} .f-warn {background: rgba(210,153,34,.16);}
.f-info {background: rgba(56,139,253,.14);} .f-ok {background: rgba(46,160,67,.14);}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_detector(stamp: float) -> CNNDetector:
    """`stamp` (checkpoint mtime) is part of the cache key, so a new checkpoint reloads the model."""
    return CNNDetector()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🕵️ Forensics Lab")
    st.caption("Multi-lens image forensics: ELA · noise · frequency · metadata · CNN + Grad-CAM")

    st.subheader("Settings")
    ela_q = st.slider("ELA re-save quality", 60, 98, 90, help="Lower = stronger signal but more false alarms")
    block = st.select_slider("Analysis block size (px)", options=[16, 24, 32, 48, 64], value=32)
    tex_norm = st.toggle("Texture-normalise ELA", value=True, help="Reduces false alarms on edges and fine texture")
    alpha = st.slider("Heatmap opacity", 0.1, 1.0, 0.6, 0.05)

    st.subheader("CNN model")
    up = st.file_uploader("Upload detector.pth (from the Kaggle notebook)", type=["pth", "pt"])
    if up is not None:
        up_hash = hashlib.sha1(up.getbuffer()).hexdigest()
        if st.session_state.get("ckpt_hash") != up_hash:  # write once per new file, not on every rerun
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            with open(MODEL_PATH, "wb") as f:
                f.write(up.getbuffer())
            st.session_state["ckpt_hash"] = up_hash
            st.cache_resource.clear()

    stamp = os.path.getmtime(MODEL_PATH) if os.path.exists(MODEL_PATH) else 0.0
    detector = get_detector(stamp)
    use_cnn = st.toggle("Use CNN", value=detector.available, disabled=not detector.available)
    if detector.available:
        m = detector.meta
        st.success("Model loaded")
        if m.get("test_acc") is not None:
            st.caption(f"Trained on: {m.get('dataset', '?')} · test acc {m['test_acc']:.1%} · AUC {m.get('test_auc', 0):.3f}")
    else:
        st.info(detector.error or "CNN unavailable")
        if not torch_available():
            st.caption("Install torch + torchvision to enable the CNN lens.")

settings = Settings(ela_quality=ela_q, block=block, texture_norm=tex_norm, use_cnn=use_cnn)

# ------------------------------------------------------------------ main
st.title("Fake vs Real Photo Forensics Lab")
st.write("Upload an image. Five independent lenses vote, then get fused into one verdict and one suspicion heatmap.")

file = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp", "bmp", "tiff"], label_visibility="collapsed")

if file is None:
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1 · Upload**\n\nAny JPG/PNG/WebP. Original files work best - social media recompression destroys evidence.")
    c2.markdown("**2 · Inspect**\n\nELA, noise residuals, FFT spectrum, metadata and a CNN with Grad-CAM run side by side.")
    c3.markdown("**3 · Stress-test**\n\nThe Robustness tab re-compresses, resizes and blurs your image to show how fragile each signal is.")
    st.info("No image handy? Generate a tampered demo with `python scripts/make_demo.py your_photo.jpg`.")
    st.stop()

raw = file.getvalue()
img = load_image(raw)
key = (hashlib.sha256(raw).hexdigest(), str(settings), stamp)
if st.session_state.get("key") != key:
    with st.spinner("Running forensic lenses..."):
        t0 = time.time()
        st.session_state["out"] = analyze(img, raw, detector if use_cnn else None, settings)
        st.session_state["secs"] = time.time() - t0
        st.session_state["key"] = key
        st.session_state.pop("robust", None)
out = st.session_state["out"]
R, F = out["results"], out["fused"]

tabs = st.tabs(["Verdict", "ELA", "Noise", "Frequency", "Metadata", "CNN + Grad-CAM", "Robustness", "Limitations"])

# ---------------------------------------------------------------- verdict
with tabs[0]:
    o = F["overall"]
    cls = "v-good" if o < 0.30 else "v-mid" if o < 0.55 else "v-warn" if o < 0.75 else "v-bad"
    st.markdown(f'<div class="verdict {cls}"><h2>{F["label"]} · {o:.0%}</h2><p>{F["note"]}. This is a probability-style signal, not proof.</p></div>', unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Fused score", f"{o:.0%}")
    m2.metric("Lenses agreeing (≥50%)", f"{F['agreement']} / {F['n_methods']}")
    m3.metric("Analysis time", f"{st.session_state['secs']:.1f}s", help=f"Image analysed at {img.size[0]}×{img.size[1]}px")

    left, right = st.columns(2)
    heat_img = overlay(img, F["map"], alpha)
    left.image(img, caption="Original", width="stretch")
    right.image(heat_img, caption="Fused suspicion heatmap", width="stretch")

    rows = [{"Lens": k, "Score": (r["score"] if r.get("score") is not None else None), "Weight": F["weights"].get(k, 0)} for k, r in R.items()]
    df = pd.DataFrame(rows).set_index("Lens")
    st.subheader("Per-lens breakdown")
    st.bar_chart(df["Score"], height=240)
    st.dataframe(df.style.format({"Score": "{:.0%}", "Weight": "{:.0%}"}, na_rep="n/a"), width="stretch")

    report = {
        "sha256": key[0],
        "analysed_size": list(img.size),
        "overall": round(o, 4),
        "verdict": F["label"],
        "lens_scores": {k: (None if r.get("score") is None else round(float(r["score"]), 4)) for k, r in R.items()},
        "settings": settings.__dict__,
        "exif_flags": [m for _, m in R["EXIF"]["flags"]] if "EXIF" in R else [],
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "disclaimer": "Heuristic output, not forensic proof.",
    }
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("⬇ Heatmap PNG", pil_to_png_bytes(heat_img), "forensics_heatmap.png", "image/png")
    d2.download_button("⬇ Report JSON", json.dumps(report, indent=2), "forensics_report.json", "application/json")

# ---------------------------------------------------------------- ELA
with tabs[1]:
    r = R["ELA"]
    st.markdown(f"**How it works:** re-save at JPEG q={r['quality']} and amplify the difference. Regions with a different compression history respond differently. Score: **{r['score']:.0%}**")
    a, b = st.columns(2)
    a.image(r["vis"], caption="Amplified ELA image", width="stretch")
    b.image(overlay(img, r["map"], alpha), caption="Anomaly map (texture-normalised)" if tex_norm else "Anomaly map", width="stretch")
    st.caption("Reading it: uniform brightness = consistent history. Bright blobs with sharp edges = candidates for pasted/retouched regions. Bright edges alone are normal.")

# ---------------------------------------------------------------- Noise
with tabs[2]:
    r = R["Noise"]
    st.markdown(f"**How it works:** subtract a median-filtered copy to isolate sensor noise, then compare local noise variance block by block. Score: **{r['score']:.0%}**")
    a, b = st.columns(2)
    a.image(r["vis"], caption="Noise residual (amplified)", width="stretch")
    b.image(overlay(img, r["map"], alpha), caption="Noise inconsistency map", width="stretch")
    st.caption("Both too-noisy and too-clean regions are flagged. Flat skies and blown-out highlights can be false positives.")

# ---------------------------------------------------------------- FFT
with tabs[3]:
    r = R["FFT"]
    st.markdown(f"**How it works:** centred 2-D FFT of the image, radial average removed, then we look for isolated high-frequency peaks (typical of up-sampling artefacts). Score: **{r['score']:.0%}** · peak z = {r['peak_z']:.1f}")
    if r["vis"] is not None:
        a, _ = st.columns([1, 1])
        a.image(r["vis"], caption="Log-magnitude spectrum", width="stretch")
    st.caption("A regular grid of bright dots away from the centre is the classic generator fingerprint. Heuristic only - resizing and compression can create or remove it.")

# ---------------------------------------------------------------- EXIF
with tabs[4]:
    r = R["EXIF"]
    st.markdown(f"**Score: {r['score']:.0%}**")
    for sev, msg in r["flags"]:
        st.markdown(f'<div class="flag f-{sev}">{msg}</div>', unsafe_allow_html=True)
    if r["fields"]:
        st.dataframe(pd.DataFrame({"Field": list(r["fields"]), "Value": list(r["fields"].values())}), hide_index=True, width="stretch")
    st.caption("Metadata is trivially edited or stripped. Treat it as a hint, never as proof either way.")

# ---------------------------------------------------------------- CNN
with tabs[5]:
    r = R.get("CNN")
    if r is None or r.get("score") is None:
        st.warning("CNN lens is not active.")
        st.markdown(
            "1. Open `notebooks/01_train_detector.ipynb` on Kaggle (GPU on) and run all cells.\n"
            "2. Download `detector.pth` from the notebook output.\n"
            "3. Drop it into `models/` or upload it in the sidebar."
        )
    else:
        st.markdown(f"**P(fake) = {r['score']:.1%}** · EfficientNet-B0 fine-tuned as a real-vs-fake classifier.")
        a, b = st.columns(2)
        a.image(img, caption="Input", width="stretch")
        b.image(overlay(img, r["map"], alpha), caption="Grad-CAM: pixels that pushed the decision towards 'fake'", width="stretch")
        st.warning("A CNN trained on one dataset/generator often fails on new generators. Check the Robustness and Limitations tabs before trusting it.")

# ---------------------------------------------------------------- Robustness
with tabs[6]:
    st.markdown("Applies common 'laundering' operations and re-runs the lenses. Stable scores = trustworthy signal; scores that collapse = fragile signal. (EXIF is excluded because every transform strips metadata.)")
    if st.button("▶ Run robustness test", type="primary"):
        with st.spinner("Re-analysing 8 variants..."):
            st.session_state["robust"] = run_robustness(img, detector if use_cnn else None, settings)
    if "robust" in st.session_state:
        rb = st.session_state["robust"]
        st.dataframe(rb.style.format({c: "{:.0%}" for c in rb.columns if c != "Transform"}, na_rep="n/a"), hide_index=True, width="stretch")
        st.line_chart(rb.set_index("Transform")[[c for c in ["ELA", "Noise", "FFT", "CNN", "Overall"] if rb[c].notna().any()]], height=300)
        drop = rb.loc[rb.Transform == "JPEG q50", "Overall"]
        if len(drop) and rb.loc[0, "Overall"] - float(drop.iloc[0]) > 0.3:
            st.error("The verdict collapses after heavy JPEG compression - exactly what happens when an image is shared on social media.")

# ---------------------------------------------------------------- Limits
with tabs[7]:
    st.markdown(
        """
### What this tool can and cannot do
- **ELA** needs JPEG-ish originals. Screenshots, WhatsApp/Instagram re-uploads and heavy recompression wipe the signal.
- **Noise / FFT** are statistical heuristics. Smooth regions, HDR, denoising apps and upscaling cause false alarms.
- **EXIF** can be forged or stripped in seconds.
- **CNN** learns the artefacts of the generators in its training set. New generators (Midjourney, SDXL, Flux...) often evade it, and real photos that were heavily processed can fool it the other way.
- The fused score is a weighted average of heuristics - **not a calibrated probability** and **not evidence for court, journalism or moderation decisions**.

### How to use it well
Look at *which* lenses agree, check the heatmap location makes physical sense (faces, text, object edges), and run the Robustness tab. Use it to decide where to look closer, not to decide the truth.
"""
    )

"""EBSF-Net research workspace. The verified inference pipeline is unchanged."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import streamlit as st

from inference import read_image, load_model, predict, png_bytes

ROOT = Path(__file__).resolve().parent
st.set_page_config(
    page_title="EBSF-Net | Lesion segmentation studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown("<style>" + (ROOT / "studio.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="studio-topline">
        <div class="studio-brand"><span class="studio-mark">E</span><span>EBSF<span class="brand-accent">-Net</span></span></div>
        <div class="studio-top-status"><span class="status-dot"></span> Research prototype</div>
    </div>
    <div class="studio-hero">
      <div class="hero-copy">
        <div class="hero-context">EDGE-BIASED SKIP FUSION NETWORK</div>
        <h1>Skin lesion<br>segmentation.</h1>
        <p>Explore how a compact deep learning model delineates lesions in dermoscopic images — from upload to pixel-level mask.</p>
      </div>
      <div class="hero-facts">
        <div class="hero-fact"><span class="hero-label">MODEL PARAMETERS</span><span class="hero-value">1.27M</span></div>
        <div class="hero-fact"><span class="hero-label">INPUT RESOLUTION</span><span class="hero-value small">256 <span>×</span> 256</span></div>
        <div class="hero-foot">EPOCH 27 • CPU INFERENCE</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Model details")
    st.write("**Architecture:** EBSF-Net")
    st.write("**Checkpoint:** Best validation Dice, epoch 27")
    st.write("**Input:** RGB 256 × 256")
    st.write("**Threshold:** 0.50")
    st.divider()
    st.markdown("### Research protocol")
    st.write("Training-split RGB standardization; bicubic preprocessing; bilinear resizing of probabilities to original resolution; no TTA or post-processing.")
    st.caption("Normalization is rounded to four decimals from the executed notebook. Exact benchmark parity is not established.")
    st.link_button("View research repository", "https://github.com/samvegjain13/Skin-Lesion-Segmentation")

@st.cache_resource(show_spinner="Loading the trained EBSF-Net checkpoint...")
def get_model():
    try:
        file_id = st.secrets.get("CHECKPOINT_FILE_ID")
    except (FileNotFoundError, KeyError):
        file_id = None
    return load_model(file_id)


def overlay_at_opacity(original, mask, opacity):
    """Only the visual overlay changes; the predicted binary mask is fixed."""
    rgb = np.array(original.convert("RGB"))
    region = np.asarray(mask) > 127
    preview = rgb.copy()
    a = opacity / 100.0
    preview[region] = ((1.0 - a) * rgb[region] + a * np.array([0, 220, 155])).astype(np.uint8)
    return Image.fromarray(preview)


def section_label(title, sub=None):
    st.markdown(f"### {title}")
    if sub:
        st.caption(sub)


st.markdown('<div class="research-note"><span class="note-icon">i</span><span><strong>Research use only.</strong> Not a diagnostic tool. Upload only permitted, de-identified dermoscopic research images.</span></div>', unsafe_allow_html=True)

upload_col, benchmark_col = st.columns([1.62, 1], gap="large")
with upload_col:
    with st.container(border=True, key="upload_panel"):
        section_label("Image workspace", "Upload one dermoscopic image to generate a binary lesion mask.")
        upload = st.file_uploader(
            "Dermoscopic image",
            type=["jpg", "jpeg", "png"],
            help="JPG or PNG, up to 10 MB and 8 million pixels.",
            label_visibility="collapsed",
            max_upload_size=10,
            key="dermoscopy_upload",
        )
        if upload is None:
            st.caption("JPG / PNG  ·  10 MB maximum  ·  Research images only")
        else:
            st.caption("Image will be processed on the Streamlit server for this session.")
with benchmark_col:
    with st.container(border=True, key="benchmark_panel"):
        st.markdown(
            """
            <div class="benchmark-heading"><h3>Research benchmarks</h3><span>Reported test Dice</span></div>
            <div class="benchmark-row"><div><strong>ISIC 2016</strong><small>Mean Dice</small></div><strong class="score">88.68<small>%</small></strong></div>
            <div class="bench-track"><div style="width:88.68%"></div></div>
            <div class="benchmark-row"><div><strong>ISIC 2017</strong><small>Mean Dice</small></div><strong class="score">81.73<small>%</small></strong></div>
            <div class="bench-track"><div style="width:81.73%"></div></div>
            <div class="bench-caption">Reported mean Dice scores from the paper; not accuracy for the uploaded image.</div>
            """,
            unsafe_allow_html=True,
        )

st.markdown('<div class="section-rule"></div>', unsafe_allow_html=True)

if upload is None:
    st.session_state.pop("result", None)
    st.session_state.pop("image_key", None)
    st.markdown(
        """
        <div class="empty-results">
            <div class="empty-symbol"><span></span><span></span><span></span><span></span><i></i></div>
            <h3>Your segmentation results will appear here</h3>
            <p>Choose a dermoscopic image above. The model will return the original image, a binary mask and a color overlay for inspection and download.</p>
            <div class="result-format"><span class="sample original"></span> Original image <span class="sample mask"></span> Binary mask <span class="sample overlay"></span> Overlay</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

data = upload.getvalue()
image_key = hashlib.sha256(data).hexdigest()
if st.session_state.get("image_key") != image_key:
    st.session_state["image_key"] = image_key
    st.session_state.pop("result", None)
    st.session_state.pop("overlay_opacity", None)

try:
    image = read_image(data)
except ValueError as error:
    st.error(str(error))
    st.stop()

action, meta = st.columns([1, 2.5], vertical_alignment="center")
with action:
    run = st.button("Generate segmentation", type="primary", use_container_width=True)
with meta:
    st.caption(f"Image ready · {image.width} × {image.height} px · Threshold 0.50")

if run:
    st.session_state.pop("result", None)
    try:
        with st.spinner("Running EBSF-Net CPU inference..."):
            mask, original_overlay, latency = predict(get_model(), image)
        st.session_state["result"] = (mask, original_overlay, latency)
    except Exception:
        st.error("The trained model could not run. Check deployment dependencies and checkpoint integrity.")
        st.caption("Maintainers: check Streamlit logs and the checkpoint secret. Technical errors are hidden here to protect the checkpoint link.")

result = st.session_state.get("result")
if result is None:
    left, right = st.columns([1, 2], vertical_alignment="center")
    with left:
        with st.container(border=True, key="preview_panel"):
            section_label("Input preview")
            st.image(image, width="stretch", alt="Uploaded dermoscopic research image", output_format="PNG")
    with right:
        st.markdown(
            '<div class="empty-results compact"><div class="empty-symbol"><span></span><span></span><span></span><span></span><i></i></div><h3>Ready to segment</h3><p>Generate segmentation to see a pixel-level mask and overlay. The original image is preserved.</p></div>',
            unsafe_allow_html=True,
        )
else:
    mask, original_overlay, elapsed = result
    region = np.asarray(mask) > 127
    coverage = float(region.mean() * 100)
    st.markdown(
        '<div class="results-heading"><h2>Segmentation results</h2><span class="complete-label"><span class="status-dot"></span> Inference complete</span></div>',
        unsafe_allow_html=True,
    )
    timing, fraction, dimensions = st.columns(3)
    timing.metric("CPU forward pass", f"{elapsed:.0f} ms", border=True,
                  help="Model forward pass only. Excludes upload, checkpoint load and post-processing.")
    fraction.metric("Predicted mask coverage", f"{coverage:.1f}%", border=True,
                    help="Percentage of image pixels inside the predicted mask; not clinical lesion size.")
    dimensions.metric("Output resolution", f"{image.width} × {image.height}", border=True,
                      help="The probability map is resized to the uploaded image resolution before thresholding.")
    opacity = st.slider("Overlay opacity", 0, 100, 45, step=5, format="%d%%", key="overlay_opacity",
                        help="Changes the visualization only, not the prediction or mask.")
    overlay = original_overlay if opacity == 45 else overlay_at_opacity(image, mask, opacity)

    original_col, mask_col, overlay_col = st.columns(3, gap="medium")
    with original_col:
        with st.container(border=True, key="original_card"):
            st.markdown("**Original image**")
            st.caption("Input · unchanged source")
            st.image(image, width="stretch", alt="Original dermoscopic research image", output_format="PNG")
    with mask_col:
        with st.container(border=True, key="mask_card"):
            st.markdown("**Binary mask**")
            st.caption("White: predicted lesion region")
            st.image(mask, width="stretch", alt="Binary predicted lesion segmentation mask", output_format="PNG")
            st.download_button("Download mask", data=png_bytes(mask), file_name="ebsf-mask.png",
                               mime="image/png", use_container_width=True, key="mask_download", on_click="ignore")
    with overlay_col:
        with st.container(border=True, key="overlay_card"):
            st.markdown("**Lesion overlay**")
            st.caption("Teal: predicted lesion region")
            st.image(overlay, width="stretch", alt="Original image with predicted lesion overlay", output_format="PNG")
            st.download_button("Download overlay", data=png_bytes(overlay), file_name="ebsf-overlay.png",
                               mime="image/png", use_container_width=True, key="overlay_download", on_click="ignore")
    st.caption("The mask is a model prediction, not expert ground truth or a clinical diagnosis.")

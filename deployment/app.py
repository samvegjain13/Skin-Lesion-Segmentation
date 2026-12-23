"""EBSF-Net segmentation workspace; original inference pipeline retained."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import streamlit as st

from inference import read_image, load_model, predict, png_bytes

ROOT = Path(__file__).resolve().parent
st.set_page_config(
    page_title="EBSF-Net | Skin lesion segmentation",
    page_icon=":material/center_focus_strong:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown("<style>" + (ROOT / "studio.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="product-header">
      <div class="brand"><span class="brand-mark"><i></i></span>EBSF-Net</div>
      <a class="source-link" href="https://github.com/samvegjain13/Skin-Lesion-Segmentation" target="_blank" rel="noopener noreferrer">View source &#8599;</a>
    </div>
    <div class="page-intro">
      <div class="intro-copy">
        <h1>Skin lesion segmentation</h1>
        <p>Generate a lesion mask from a dermoscopic image and inspect the predicted boundary.</p>
      </div>
      <div class="intro-art" aria-hidden="true"><i></i><i></i><i></i><span></span></div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the trained model...")
def get_model():
    try:
        file_id = st.secrets.get("CHECKPOINT_FILE_ID")
    except (FileNotFoundError, KeyError):
        file_id = None
    return load_model(file_id)


def overlay_at_opacity(original, mask, opacity):
    """Change visualization only; the binary prediction is unchanged."""
    rgb = np.array(original.convert("RGB"))
    region = np.asarray(mask) > 127
    preview = rgb.copy()
    a = opacity / 100.0
    preview[region] = ((1.0 - a) * rgb[region] + a * np.array([0, 220, 155])).astype(np.uint8)
    return Image.fromarray(preview)


def empty_output():
    st.markdown(
        """
        <div class="empty-output output-preview">
          <h3>Results preview</h3>
          <p>Upload an image and generate segmentation to view your results.</p>
          <div class="preview-grid">
            <div class="preview-item"><div class="preview-tile preview-image" aria-hidden="true"><i></i></div><span>Original image</span></div>
            <div class="preview-item"><div class="preview-tile preview-mask" aria-hidden="true"><i></i></div><span>Binary mask</span></div>
            <div class="preview-item"><div class="preview-tile preview-overlay" aria-hidden="true"><i></i></div><span>Lesion overlay</span></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def workspace():
    with st.container(border=True, key="upload_panel"):
        st.markdown("### Upload image")
        left, right = st.columns([2.1, 1], gap="large", vertical_alignment="center")
        with left:
            upload = st.file_uploader(
                "Dermoscopic image",
                type=["jpg", "jpeg", "png"],
                help="JPG or PNG, up to 10 MB and 8 million pixels.",
                label_visibility="collapsed",
                max_upload_size=10,
                key="dermoscopy_upload",
            )
        with right:
            run = st.button("Generate segmentation", type="primary", width="stretch", disabled=upload is None)
        st.markdown(
            '<div class="research-note"><strong>Research use only.</strong> Not for diagnosis. Upload only permitted, de-identified dermoscopic images.</div>',
            unsafe_allow_html=True,
        )

    if upload is None:
        st.session_state.pop("result", None)
        st.session_state.pop("image_key", None)
        empty_output()
        return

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
        return

    if run:
        st.session_state.pop("result", None)
        try:
            with st.spinner("Generating segmentation..."):
                mask, original_overlay, latency = predict(get_model(), image)
            st.session_state["result"] = (mask, original_overlay, latency)
        except Exception:
            st.error("Segmentation failed. Please try again or contact the app maintainer.")

    result = st.session_state.get("result")
    if result is None:
        a, b = st.columns([1, 1.8], gap="large", vertical_alignment="center")
        with a:
            with st.container(border=True, key="preview_panel"):
                st.markdown("**Image preview**")
                st.image(image, width="stretch", alt="Uploaded dermoscopic research image", output_format="PNG")
        with b:
            st.markdown(
                '<div class="empty-output"><div class="focus-icon"><i></i></div><h3>Ready to segment</h3><p>Select Generate segmentation to create your mask and overlay.</p></div>',
                unsafe_allow_html=True,
            )
        return

    mask, original_overlay, elapsed = result
    st.markdown(
        '<div class="results-heading"><h2>Results</h2><span class="complete-label">Segmentation complete</span></div>',
        unsafe_allow_html=True,
    )
    opacity = st.slider("Overlay opacity", 0, 100, 45, step=5, format="%d%%", key="overlay_opacity",
                        help="Changes only the overlay, not the predicted mask.")
    overlay = original_overlay if opacity == 45 else overlay_at_opacity(image, mask, opacity)
    original_col, mask_col, overlay_col = st.columns(3, gap="medium")
    with original_col:
        with st.container(border=True, key="original_card"):
            st.markdown("**Original image**")
            st.image(image, width="stretch", alt="Original dermoscopic research image", output_format="PNG")
    with mask_col:
        with st.container(border=True, key="mask_card"):
            st.markdown("**Binary mask**")
            st.image(mask, width="stretch", alt="Binary predicted lesion segmentation mask", output_format="PNG")
            st.download_button("Download mask", data=png_bytes(mask), file_name="ebsf-mask.png",
                               mime="image/png", width="stretch", key="mask_download", on_click="ignore")
    with overlay_col:
        with st.container(border=True, key="overlay_card"):
            st.markdown("**Lesion overlay**")
            st.image(overlay, width="stretch", alt="Original image with predicted lesion overlay", output_format="PNG")
            st.download_button("Download overlay", data=png_bytes(overlay), file_name="ebsf-overlay.png",
                               mime="image/png", width="stretch", key="overlay_download", on_click="ignore")
    st.caption("Predicted mask, not expert ground truth.")
    with st.expander("Processing details", expanded=False):
        st.write(f"**Model forward pass:** {elapsed:.0f} ms (CPU; excludes upload, initialization and post-processing)")
        st.write(f"**Output resolution:** {image.width} x {image.height} pixels")


def about():
    with st.container(border=True, key="about_panel"):
        st.markdown(
            """
            <div class="about-summary">
                <h3>What we do</h3>
                <p>EBSF-Net is a lightweight deep learning model for skin lesion segmentation.</p>
                <p>It identifies the predicted lesion region in dermoscopic images and generates a binary mask and visual overlay.</p>
                <p>Designed for research and education, not clinical diagnosis.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown("#### Research evaluation")
        st.table(
            {"Dataset": ["ISIC 2016", "ISIC 2017"], "Reported mean Dice": ["88.68%", "81.73%"]},
            hide_index=True,
        )
        st.caption("These test-set Dice scores are reported in the research paper. They are not confidence scores for an uploaded image; exact benchmark parity with this deployment has not been established.")
        with st.expander("Model specifications"):
            st.write("**Trainable parameters:** 1.27 million")
            st.write("**Model input:** 256 x 256 RGB")
            st.write("**Checkpoint:** Epoch 27")
            st.write("**Mask threshold:** 0.50")
        st.link_button("Research repository", "https://github.com/samvegjain13/Skin-Lesion-Segmentation")


segmentation_tab, about_tab = st.tabs(["Segmentation", "About the model"])
with segmentation_tab:
    workspace()
with about_tab:
    about()

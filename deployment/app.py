"""Interactive EBSF-Net research demonstration."""
import hashlib

import streamlit as st

from inference import read_image, load_model, predict, png_bytes

st.set_page_config(page_title="EBSF-Net | Skin lesion segmentation", page_icon="🔬", layout="wide")
st.title("EBSF-Net")
st.subheader("Skin lesion segmentation")
st.caption("Lightweight edge-biased skip fusion network · Research prototype")
st.info("For research and education only. This tool outlines a predicted lesion region; it does not diagnose skin cancer. Use only non-identifiable research images you are permitted to upload.")

with st.sidebar:
    st.header("Model")
    st.write("EBSF-Net · checkpoint epoch 27")
    st.metric("Trainable parameters", "1.27M")
    st.write("**Input:** RGB, 256 × 256")
    st.write("**Mask threshold:** 0.50")
    st.divider()
    st.subheader("Reported test results")
    st.metric("ISIC 2016 · Dice", "88.68%")
    st.metric("ISIC 2017 · Dice", "81.73%")
    st.caption("From the original paper; not a score for the currently uploaded image.")
    with st.expander("Inference details"):
        st.write("CPU inference; training-split RGB normalization; bilinear output resizing; no test-time augmentation or post-processing.")
        st.caption("Normalization values are rounded to four decimals from the executed notebook. Exact benchmark parity is not established.")

@st.cache_resource(show_spinner="Loading the trained EBSF-Net checkpoint...")
def get_model():
    try:
        file_id = st.secrets.get("CHECKPOINT_FILE_ID")
    except (FileNotFoundError, KeyError):
        file_id = None
    return load_model(file_id)

upload = st.file_uploader("Upload a dermoscopic image", type=["jpg", "jpeg", "png"], help="Maximum 10 MB; up to 8 million pixels.")
if upload is None:
    st.session_state.pop("result", None)
    st.markdown("### How it works")
    cols = st.columns(3)
    for col, title, description in zip(cols, ["Upload", "Segment", "Download"], ["Select a dermoscopic photograph.", "Run the original EBSF-Net model.", "Save the predicted mask or overlay."]):
        with col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(description)
    st.stop()

data = upload.getvalue()
image_key = hashlib.sha256(data).hexdigest()
if st.session_state.get("image_key") != image_key:
    st.session_state["image_key"] = image_key
    st.session_state.pop("result", None)

try:
    image = read_image(data)
except ValueError as error:
    st.error(str(error))
    st.stop()

if st.button("Segment lesion", type="primary", use_container_width=True):
    st.session_state.pop("result", None)
    try:
        with st.spinner("Running CPU inference..."):
            mask, overlay, latency = predict(get_model(), image)
        st.session_state["result"] = (mask, overlay, latency)
    except Exception as error:
        st.error("Could not run the trained model. Check deployment dependencies and checkpoint integrity.")
        st.caption("If you maintain the app, check the configured checkpoint secret and deployment logs. Technical errors are hidden to avoid disclosing the checkpoint link.")

result = st.session_state.get("result")
if result is None:
    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Original image")
        st.image(image, use_container_width=True)
        st.caption(f"{image.width} × {image.height} pixels")
    with right:
        st.markdown("### Predicted mask")
        st.caption("Select Segment lesion to run the model.")
else:
    mask, overlay, elapsed = result
    st.markdown("### Segmentation results")
    a, b, c = st.columns(3)
    with a:
        st.markdown("**Original image**")
        st.image(image, use_container_width=True)
    with b:
        st.markdown("**Binary mask**")
        st.image(mask, use_container_width=True)
        st.download_button("Download mask (PNG)", data=png_bytes(mask), file_name="ebsf-mask.png", mime="image/png", use_container_width=True)
    with c:
        st.markdown("**Lesion overlay**")
        st.image(overlay, use_container_width=True)
        st.download_button("Download overlay (PNG)", data=png_bytes(overlay), file_name="ebsf-overlay.png", mime="image/png", use_container_width=True)
    st.metric("Model forward-pass time", f"{elapsed:.0f} ms")
    st.caption("Timing excludes uploads, checkpoint loading, and post-processing. A mask represents model output, not diagnosis or ground truth.")

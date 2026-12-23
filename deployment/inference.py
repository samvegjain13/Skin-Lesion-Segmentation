"""EBSF-Net inference - preprocessing and output protocol from the research notebook."""
import hashlib
import json
import time
import re
import tempfile
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "best_lesion_seg_model.pt"
CHECKPOINT_SHA256 = "29d295a814f32da5fc628761f223efb057dc0fcab6224173b9838d6a7b64bf9f"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 8_000_000


def read_image(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise ValueError("Choose a JPG or PNG smaller than 10 MB.")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ValueError("Only JPG and PNG files are supported.")
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Choose an image with at most 8 million pixels.")
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("This image could not be read.") from exc


def preprocess(image: Image.Image) -> np.ndarray:
    stats = json.loads((ROOT / "normalization.json").read_text(encoding="utf-8"))
    mean = np.asarray(stats["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(stats["std"], dtype=np.float32).reshape(3, 1, 1)
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("Invalid normalization statistics.")
    resized = image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
    x = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
    return np.ascontiguousarray(((x - mean) / std)[None, ...])


def verify_checkpoint(path: Path) -> None:
    if not path.is_file() or path.stat().st_size != 15_443_031:
        raise RuntimeError("Checkpoint is missing or has an unexpected size.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise RuntimeError("Checkpoint integrity check failed.")


def get_checkpoint(file_id: str | None, destination: Path) -> Path:
    """Use a local checkpoint if present, else download the approved Drive file."""
    if CHECKPOINT.exists():
        verify_checkpoint(CHECKPOINT)
        return CHECKPOINT
    if not file_id or not re.fullmatch(r"[A-Za-z0-9_-]{10,100}", file_id):
        raise RuntimeError("Set CHECKPOINT_FILE_ID in Streamlit secrets before running inference.")
    import gdown
    try:
        downloaded = gdown.download(id=file_id, output=str(destination), quiet=True)
    except Exception:
        raise RuntimeError("Checkpoint download failed. Check the Streamlit secret and Drive access.") from None
    if not downloaded:
        raise RuntimeError("Checkpoint download failed. Check the Streamlit secret and Drive access.")
    verify_checkpoint(destination)
    return destination


def load_model(file_id: str | None = None):
    import torch
    from model import SkinLesionSegmentationNet

    torch.set_num_threads(2)
    model = SkinLesionSegmentationNet(in_channels=3, num_classes=1)
    with tempfile.TemporaryDirectory(prefix="ebsf-checkpoint-") as directory:
        checkpoint_path = get_checkpoint(file_id, Path(directory) / "model.pt")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("epoch") != 27 or "model_state_dict" not in checkpoint:
            raise RuntimeError("Unexpected checkpoint metadata.")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        del checkpoint
    model.eval()
    if sum(p.numel() for p in model.parameters()) != 1_265_825:
        raise RuntimeError("Unexpected EBSF-Net parameter count.")
    return model, Lock()


def make_outputs(image: Image.Image, probability: np.ndarray):
    if probability.shape != (image.height, image.width):
        raise ValueError("Probability map must match the original image size.")
    if not np.all(np.isfinite(probability)):
        raise ValueError("Model returned non-finite values.")
    binary = probability > 0.5
    rgb = np.array(image.convert("RGB"))
    overlay = rgb.copy()
    overlay[binary] = (0.55 * rgb[binary] + 0.45 * np.array([0, 220, 155])).astype(np.uint8)
    return Image.fromarray(binary.astype(np.uint8) * 255), Image.fromarray(overlay)


def predict(model_and_lock, image: Image.Image):
    import torch
    import torch.nn.functional as F

    model, lock = model_and_lock
    x = torch.from_numpy(preprocess(image))
    with lock, torch.inference_mode():
        start = time.perf_counter()
        p = model(x)  # Sigmoid is already included in the original model.
        forward_ms = (time.perf_counter() - start) * 1000
        if tuple(p.shape) != (1, 1, 256, 256):
            raise RuntimeError("Unexpected model output shape.")
        p = F.interpolate(p, size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
        probability = p.numpy()
    mask, overlay = make_outputs(image, probability)
    return mask, overlay, forward_ms


def png_bytes(img: Image.Image) -> bytes:
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()

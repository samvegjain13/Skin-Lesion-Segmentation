"""Load the real model and check forward pass; does not establish accuracy."""
import os
from PIL import Image
from inference import load_model, predict
import numpy as np

image = Image.new("RGB", (400, 300), (150, 110, 95))
mask, overlay, elapsed = predict(load_model(os.getenv("CHECKPOINT_FILE_ID")), image)
assert mask.size == image.size == overlay.size
assert set(np.unique(np.asarray(mask))) <= {0, 255}
print(f"Real checkpoint smoke test passed; CPU forward {elapsed:.1f} ms.")

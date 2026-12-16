import numpy as np
import cv2
import sys
from pathlib import Path

mask_npy = sys.argv[1]

data = np.load(mask_npy, allow_pickle=True)

# Handle both Cellpose seg.npy and plain mask.npy
if isinstance(data, np.ndarray) and data.dtype == object:
    data = data.item()

if isinstance(data, dict):
    global_mask = data["masks"]
else:
    global_mask = data

out_base = Path(mask_npy).with_suffix("")

# =========================
# 1️⃣ Grayscale mask
# =========================
gray = (global_mask / global_mask.max() * 255).astype(np.uint8)
gray_png = f"{out_base}_gray.png"
cv2.imwrite(gray_png, gray)

# =========================
# 2️⃣ Colored mask (Cellpose-style)
# =========================
mask = global_mask.astype(np.int32)

np.random.seed(42)  # reproducible colors
colors = np.random.randint(0, 255, size=(mask.max() + 1, 3), dtype=np.uint8)
colors[0] = (0, 0, 0)  # background black

color = colors[mask]
color_png = f"{out_base}_color.png"
cv2.imwrite(color_png, color)

# =========================
# Info
# =========================
print(f"Saved:")
print(f"  {gray_png}")
print(f"  {color_png}")
print("Total cells:", int(global_mask.max()))

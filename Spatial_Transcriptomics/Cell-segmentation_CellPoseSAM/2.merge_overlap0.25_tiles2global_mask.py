#!/usr/bin/env python3
import numpy as np
import re
from pathlib import Path
import argparse


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge Cellpose tiled segmentation (.npy) with overlap cropping"
    )

    parser.add_argument("--tile_dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("Calco_full_mask.npy"))
    parser.add_argument("--tile_size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=256)

    return parser.parse_args()


def safe_load_seg(path):
    """Safely load a Cellpose *_seg.npy file."""
    try:
        return np.load(path, allow_pickle=True).item()
    except Exception as e:
        print(f"⚠️  Skipping corrupted file: {path.name} ({e})")
        return None


def main():
    args = parse_args()

    tile_dir = args.tile_dir
    tile_size = args.tile_size
    overlap = args.overlap
    crop = overlap // 2

    files = sorted(tile_dir.glob("*_seg.npy"))
    if not files:
        raise RuntimeError(f"No *_seg.npy files found in {tile_dir}")

    # -------------------------
    # infer global image size
    # -------------------------
    max_y = max_x = 0
    valid_files = []

    for f in files:
        m = re.search(r"_y(\d+)_x(\d+)", f.name)
        if m is None:
            continue

        y, x = map(int, m.groups())
        seg = safe_load_seg(f)
        if seg is None:
            continue

        masks = seg["masks"]
        h, w = masks.shape

        # effective contribution after cropping
        eff_h = h - 2 * crop
        eff_w = w - 2 * crop

        if eff_h <= 0 or eff_w <= 0:
            continue

        max_y = max(max_y, y + crop + eff_h)
        max_x = max(max_x, x + crop + eff_w)
        valid_files.append(f)

    print(f"ℹ️  Using {len(valid_files)} / {len(files)} tiles")

    global_mask = np.zeros((max_y, max_x), dtype=np.int32)
    current_max_label = 0

    # -------------------------
    # merge CROPPED tiles
    # -------------------------
    for f in valid_files:
        y, x = map(int, re.search(r"_y(\d+)_x(\d+)", f.name).groups())
        seg = safe_load_seg(f)
        if seg is None:
            continue

        masks = seg["masks"].astype(np.int32)

        # crop overlap
        masks = masks[crop:-crop, crop:-crop]
        if masks.size == 0:
            continue

        masks[masks > 0] += current_max_label
        h, w = masks.shape

        yy = y + crop
        xx = x + crop

        # -------------------------
        # EDGE-SAFE cropping
        # -------------------------
        region = global_mask[yy:yy + h, xx:xx + w]

        rh, rw = region.shape
        masks = masks[:rh, :rw]

        write_mask = (region == 0) & (masks > 0)
        region[write_mask] = masks[write_mask]
        global_mask[yy:yy + rh, xx:xx + rw] = region

        current_max_label = global_mask.max()

    print(f"✅ Total cells: {current_max_label}")
    np.save(args.output, global_mask)


if __name__ == "__main__":
    main()

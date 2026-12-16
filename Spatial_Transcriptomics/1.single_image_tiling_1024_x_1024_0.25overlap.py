#!/usr/bin/env python3
import cv2
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser(
        description="Tile ONE image with overlap for Cellpose"
    )
    p.add_argument("--image", required=True, help="Input image file")
    p.add_argument("--output_dir", required=True, help="Output directory")
    p.add_argument("--tile_size", type=int, default=1024)
    p.add_argument("--overlap", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tile_size = args.tile_size
    overlap = args.overlap
    stride = tile_size - overlap

    if stride <= 0:
        raise ValueError("overlap must be smaller than tile_size")

    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Could not read image {image_path}")

    h, w = img.shape[:2]
    base = image_path.stem

    for y in tqdm(range(0, h, stride), desc="Tiling"):
        for x in range(0, w, stride):
            tile = img[y:y+tile_size, x:x+tile_size]

            pad_y = tile_size - tile.shape[0]
            pad_x = tile_size - tile.shape[1]

            if pad_y > 0 or pad_x > 0:
                tile = np.pad(
                    tile,
                    ((0, pad_y), (0, pad_x), (0, 0)),
                    mode="constant"
                )

            outname = f"{base}_y{y}_x{x}.png"
            cv2.imwrite(str(out_dir / outname), tile)


if __name__ == "__main__":
    main()


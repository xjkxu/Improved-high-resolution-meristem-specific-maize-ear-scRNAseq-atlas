#!/usr/bin/env python3
import re
import zipfile
import argparse
from pathlib import Path

import numpy as np
from roifile import ImagejRoi
from shapely.geometry import Polygon, MultiPolygon
from shapely.strtree import STRtree


# ---------------------------
# Args
# ---------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Merge tiled Cellpose ROIs, remove border-touching cells, output clean global ROI ZIP"
    )
    p.add_argument(
        "-i", "--input_dir",
        required=True,
        help="Directory containing *_rois.zip files"
    )
    p.add_argument(
        "-o", "--output",
        default="global_unique_rois.zip",
        help="Output ROI zip"
    )
    p.add_argument(
        "--pattern",
        default=r"y(\d+)_x(\d+)",
        help="Regex to extract tile offsets from filename"
    )
    p.add_argument(
        "--tile-size",
        type=int,
        required=True,
        help="Tile size in pixels (e.g. 1024)"
    )
    p.add_argument(
        "--border-margin",
        type=int,
        default=2,
        help="Margin (px) to consider touching border"
    )
    p.add_argument(
        "--iou",
        type=float,
        default=0.4,
        help="IoU threshold for deduplication"
    )
    p.add_argument(
        "--min-area",
        type=float,
        default=30,
        help="Minimum polygon area to keep"
    )
    return p.parse_args()


# ---------------------------
# Geometry helpers
# ---------------------------
def roi_to_polygon_safe(roi: ImagejRoi):
    coords = roi.coordinates()
    if coords is None or len(coords) < 3:
        return None

    geom = Polygon(coords)

    if not geom.is_valid:
        geom = geom.buffer(0)

    if geom.is_empty or geom.area <= 0:
        return None

    return geom


def normalize_polygon(geom, min_area):
    if geom is None:
        return None

    if isinstance(geom, Polygon):
        return geom if geom.area >= min_area else None

    if isinstance(geom, MultiPolygon):
        polys = [p for p in geom.geoms if p.area >= min_area]
        if not polys:
            return None
        return max(polys, key=lambda p: p.area)

    return None


def touches_tile_border(poly, tile_size, margin):
    minx, miny, maxx, maxy = poly.bounds
    return (
        minx <= margin or
        miny <= margin or
        maxx >= tile_size - margin or
        maxy >= tile_size - margin
    )


def polygon_iou(p1: Polygon, p2: Polygon):
    inter = p1.intersection(p2).area
    if inter <= 0:
        return 0.0
    return inter / p1.union(p2).area


# ---------------------------
# Main
# ---------------------------
def main():
    args = parse_args()

    roi_files = sorted(Path(args.input_dir).glob("*_rois.zip"))
    if not roi_files:
        raise RuntimeError("❌ No *_rois.zip files found")

    polygons = []

    removed_border = 0
    removed_area = 0

    # ---------------------------
    # Load ROIs
    # ---------------------------
    for roi_zip in roi_files:
        m = re.search(args.pattern, roi_zip.name)
        if not m:
            print(f"⏩ Skipping (no offsets): {roi_zip.name}")
            continue

        off_y, off_x = map(int, m.groups())

        with zipfile.ZipFile(roi_zip, "r") as zf:
            for name in zf.namelist():
                if not name.endswith(".roi"):
                    continue

                roi = ImagejRoi.frombytes(zf.read(name))

                geom = roi_to_polygon_safe(roi)
                geom = normalize_polygon(geom, args.min_area)
                if geom is None:
                    removed_area += 1
                    continue

                # 🚫 REMOVE BORDER-TOUCHING CELLS (tile-local coords)
                if touches_tile_border(geom, args.tile_size, args.border_margin):
                    removed_border += 1
                    continue

                # Shift to global coordinates
                shifted = Polygon([
                    (x + off_x, y + off_y)
                    for x, y in geom.exterior.coords
                ])

                if not shifted.is_valid:
                    shifted = shifted.buffer(0)

                shifted = normalize_polygon(shifted, args.min_area)
                if shifted is None:
                    continue

                polygons.append(shifted)

    print(f"🔹 Loaded {len(polygons)} ROIs after border removal")
    print(f"🚫 Removed {removed_border} border-touching ROIs")
    print(f"🚫 Removed {removed_area} small/invalid ROIs")

    if not polygons:
        raise RuntimeError("❌ No valid ROIs left after filtering")

    # ---------------------------
    # Deduplicate overlaps
    # ---------------------------
    tree = STRtree(polygons)
    keep = np.ones(len(polygons), dtype=bool)

    for i, poly in enumerate(polygons):
        if not keep[i]:
            continue

        for j in tree.query(poly):
            j = int(j)
            if j <= i or not keep[j]:
                continue

            if polygon_iou(poly, polygons[j]) >= args.iou:
                if poly.area >= polygons[j].area:
                    keep[j] = False
                else:
                    keep[i] = False
                    break

    kept_idx = np.where(keep)[0]
    print(f"✅ Kept {len(kept_idx)} unique central cells")

    # ---------------------------
    # Write output ZIP
    # ---------------------------
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as outzip:
        for n, idx in enumerate(kept_idx):
            poly = polygons[idx]
            coords = list(poly.exterior.coords)

            roi = ImagejRoi.frompoints(coords)
            roi.name = f"cell_{n:07d}"

            outzip.writestr(f"{roi.name}.roi", roi.tobytes())

    print(f"📦 Saved CLEAN ROI ZIP: {args.output}")


if __name__ == "__main__":
    main()

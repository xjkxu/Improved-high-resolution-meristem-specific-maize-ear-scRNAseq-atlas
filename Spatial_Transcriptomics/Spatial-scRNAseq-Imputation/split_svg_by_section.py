#!/usr/bin/env python3
# split_svg_by_section.py
#
# Split a combined SVG into per-section SVGs based on polygon id prefix
# (everything before "_Cell_"), and compute a per-section viewBox from
# polygon points. Fixes the "Attribute xmlns redefined" error by NOT
# manually adding xmlns when a default namespace is already registered.

import os
import copy
import xml.etree.ElementTree as ET

INPUT_SVG = os.path.join("images", "combined_cells_clustered.svg")
OUT_DIR = os.path.join("images", "sections")
MARGIN = 50  # expand bbox slightly so borders aren't clipped

os.makedirs(OUT_DIR, exist_ok=True)


def get_ns(tag: str) -> str:
    # tag looks like "{http://www.w3.org/2000/svg}svg"
    if tag.startswith("{") and "}" in tag:
        return tag[1:].split("}")[0]
    return ""


def parse_points(points_str: str):
    # points like "504,12867 503,12866 ..."
    s = (points_str or "").replace(",", " ").strip()
    nums = s.split()
    if len(nums) < 2:
        return [], []
    if len(nums) % 2 != 0:
        # malformed points
        raise ValueError(f"Odd number of coordinates in points: {points_str[:80]}...")
    xs, ys = [], []
    for i in range(0, len(nums), 2):
        xs.append(float(nums[i]))
        ys.append(float(nums[i + 1]))
    return xs, ys


def update_bbox(bboxes, section, xs, ys):
    mnx, mny, mxx, mxy = bboxes.get(section, [None, None, None, None])
    mnx2, mny2 = min(xs), min(ys)
    mxx2, mxy2 = max(xs), max(ys)

    if mnx is None:
        bboxes[section] = [mnx2, mny2, mxx2, mxy2]
    else:
        bboxes[section] = [
            min(mnx, mnx2),
            min(mny, mny2),
            max(mxx, mxx2),
            max(mxy, mxy2),
        ]


def qname(ns_uri: str, local: str) -> str:
    return f"{{{ns_uri}}}{local}" if ns_uri else local


def main():
    if not os.path.exists(INPUT_SVG):
        raise FileNotFoundError(f"Input SVG not found: {INPUT_SVG}")

    tree = ET.parse(INPUT_SVG)
    root = tree.getroot()

    ns_uri = get_ns(root.tag)

    # If the input SVG uses a default namespace, register it so ET writes a single xmlns=""
    # IMPORTANT: do not also manually set the "xmlns" attribute later (that causes duplicates).
    if ns_uri:
        ET.register_namespace("", ns_uri)

    # Namespace map for findall
    NS = {"svg": ns_uri} if ns_uri else {}

    # Collect polygons grouped by section name
    groups = {}   # section -> list[Element]
    bboxes = {}   # section -> [minx, miny, maxx, maxy]

    # Find all polygons (namespace-aware)
    if ns_uri:
        polygons = root.findall(".//svg:polygon", NS)
    else:
        polygons = root.findall(".//polygon")

    if not polygons:
        raise RuntimeError("No <polygon> elements found. Check SVG structure or namespaces.")

    for p in polygons:
        pid = p.get("id", "")
        if "_Cell_" not in pid:
            continue

        section = pid.split("_Cell_")[0]  # e.g. "s1_A1-1"
        groups.setdefault(section, []).append(p)

        pts = p.get("points", "")
        if pts:
            xs, ys = parse_points(pts)
            if xs and ys:
                update_bbox(bboxes, section, xs, ys)

    # Copy defs if present (namespace-aware)
    defs = root.find("svg:defs", NS) if ns_uri else root.find("defs")
    defs_copy = copy.deepcopy(defs) if defs is not None else None

    # Write one SVG per section
    written = 0
    skipped_no_bbox = 0

    for section, plist in sorted(groups.items()):
        if section not in bboxes:
            skipped_no_bbox += 1
            continue

        minx, miny, maxx, maxy = bboxes[section]
        minx -= MARGIN
        miny -= MARGIN
        maxx += MARGIN
        maxy += MARGIN
        vb_w = maxx - minx
        vb_h = maxy - miny

        # Create new root:
        # - If ns_uri exists: create namespaced tag and DO NOT set "xmlns" attribute manually.
        # - If no ns_uri: create plain "svg" and explicitly set xmlns once.
        if ns_uri:
            new_root = ET.Element(
                qname(ns_uri, "svg"),
                {
                    "version": root.get("version", "1.1"),
                    "baseProfile": root.get("baseProfile", "full"),
                    "viewBox": f"{minx:.0f} {miny:.0f} {vb_w:.0f} {vb_h:.0f}",
                },
            )
        else:
            new_root = ET.Element(
                "svg",
                {
                    "xmlns": "http://www.w3.org/2000/svg",
                    "version": root.get("version", "1.1"),
                    "baseProfile": root.get("baseProfile", "full"),
                    "viewBox": f"{minx:.0f} {miny:.0f} {vb_w:.0f} {vb_h:.0f}",
                },
            )

        # keep defs
        if defs_copy is not None:
            new_root.append(copy.deepcopy(defs_copy))

        # put polygons under a <g id="cells">
        g = ET.SubElement(new_root, qname(ns_uri, "g"), {"id": "cells"})
        for p in plist:
            g.append(copy.deepcopy(p))

        out_path = os.path.join(OUT_DIR, f"{section}.svg")
        ET.ElementTree(new_root).write(out_path, encoding="utf-8", xml_declaration=True)
        written += 1

    print(f"Done. Wrote {written} section SVGs to: {OUT_DIR}")
    if skipped_no_bbox:
        print(f"Warning: skipped {skipped_no_bbox} sections that had no bbox (no valid points).")
    print("Example output:", os.path.join(OUT_DIR, "s1_A1-1.svg"))


if __name__ == "__main__":
    main()

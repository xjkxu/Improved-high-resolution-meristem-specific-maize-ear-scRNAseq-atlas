#!/usr/bin/env python3
import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd, desc=None):
    if desc:
        print(desc)
    print(" ".join(cmd))
    subprocess.check_call(cmd)


def main():
    p = argparse.ArgumentParser(
        description="End-to-end Cellpose pipeline for ONE image (GPU, tiled)"
    )

    p.add_argument("image", help="Path to input image (tif/png/jpg)")
    p.add_argument("--diameter", type=float, default=200)
    p.add_argument("--flow_threshold", type=float, default=1.0)
    p.add_argument("--cellprob_threshold", type=float, default=0.0)

    args = p.parse_args()

    image_path = Path(args.image).resolve()
    if not image_path.exists():
        sys.exit(f"❌ Image not found: {image_path}")

    image_stem = image_path.stem

    # ✅ OUTPUT IN CURRENT WORKING DIRECTORY
    out_dir = Path.cwd() / f"{image_stem}_cellpose"
    out_dir.mkdir(exist_ok=True)

    tiles_dir = out_dir
    final_mask = out_dir / f"{image_stem}_full_mask.npy"

    print("🔹 Tiling single image")
    run([
        "python3", "1.single_image_tiling_1024_x_1024_0.25overlap.py",
        "--image", str(image_path),
        "--output_dir", str(tiles_dir)
    ])

    # --- SLURM CELLPOSE SCRIPT ---
    slurm_script = out_dir / "run_cellpose.slurm"

    slurm_script.write_text(f"""#!/bin/bash
#SBATCH --job-name=cellpose_{image_stem}
#SBATCH --account=publicgrp
#SBATCH --partition=low
#SBATCH --qos=publicgrp-low-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output={out_dir}/cellpose_%j.log

export PATH="$HOME/.local/bin:$PATH"

cellpose \\
  --dir {tiles_dir} \\
  --pretrained_model cpsam \\
  --use_gpu \\
  --diameter {args.diameter} \\
  --flow_threshold {args.flow_threshold} \\
  --cellprob_threshold {args.cellprob_threshold} \\
  --save_png \\
  --save_rois \\
  --save_outlines \\
  --verbose
""")

    print("🚀 Submitting Cellpose job")
    result = subprocess.check_output(["sbatch", slurm_script]).decode().strip()
    job_id = result.split()[-1]
    print(f"   Cellpose JobID: {job_id}")

    # --- MERGE JOB (DEPENDENT) ---
    merge_script = out_dir / "run_merge.slurm"

    merge_script.write_text(f"""#!/bin/bash
#SBATCH --job-name=merge_{image_stem}
#SBATCH --account=publicgrp
#SBATCH --partition=low
#SBATCH --qos=publicgrp-low-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output={out_dir}/merge_%j.log

python3 2.merge_overlap0.25_tiles2global_mask.py \\
  --tile_dir {tiles_dir} \\
  --output {final_mask} \\
  --tile_size 1024 \\
  --overlap 256

python3 3.view_png.py {final_mask}
""")

    submit_merge = subprocess.check_output([
        "sbatch",
        f"--dependency=afterok:{job_id}",
        merge_script
    ]).decode().strip()

    print("✅ Pipeline submitted successfully")
    print(f"📁 Output folder: {out_dir}")
    print(submit_merge)


if __name__ == "__main__":
    main()

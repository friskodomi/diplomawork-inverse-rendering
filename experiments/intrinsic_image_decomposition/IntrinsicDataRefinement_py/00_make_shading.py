from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm

from utils_io import read_rgb, write_rgb, list_png_recursive

def rgb_to_luma(img: np.ndarray) -> np.ndarray:
    # Rec.709 luminance (works well for sRGB-like images)
    return (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)

def main():
    ap = argparse.ArgumentParser(
        description="Create stable grayscale shading from Sintel final+albedo using luminance ratio."
    )
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--final_dir", type=str, default="final")
    ap.add_argument("--albedo_dir", type=str, default="albedo")
    ap.add_argument("--shading_dir", type=str, default="shading")

    ap.add_argument("--eps", type=float, default=1e-4, help="Bigger eps = more stable in dark albedo regions.")
    ap.add_argument("--max_ratio", type=float, default=10.0, help="Clamp raw shading ratio before normalization.")
    ap.add_argument("--percentile", type=float, default=99.0, help="Normalize by this percentile to fit into [0,1].")
    ap.add_argument("--global_scale", type=float, default=0.0,
                    help="If >0, divide every image by this fixed value instead of its own percentile. "
                         "Per-image normalization makes the same grey level mean different illumination "
                         "in different frames, and crushes scenes with a very bright region (e.g. temple_2).")
    ap.add_argument("--min_denom", type=float, default=0.02, help="Floor for albedo luminance to prevent blowups.")
    args = ap.parse_args()

    root = Path(args.root)
    final_root = root / args.final_dir
    albedo_root = root / args.albedo_dir
    shading_root = root / args.shading_dir

    albedo_files = list_png_recursive(albedo_root)
    if not albedo_files:
        raise SystemExit(f"No PNG files found under: {albedo_root}")

    for a_path in tqdm(albedo_files, desc="make_shading_gray"):
        rel = a_path.relative_to(albedo_root)
        i_path = final_root / rel
        if not i_path.exists():
            print(f"[SKIP] missing final for {rel}")
            continue

        A = read_rgb(a_path).astype(np.float32)
        I = read_rgb(i_path).astype(np.float32)

        A_y = rgb_to_luma(A)
        I_y = rgb_to_luma(I)

        # Stabilize denominator (dark albedo -> ratio explosion)
        denom = np.maximum(A_y, args.min_denom) + args.eps

        S = I_y / denom
        S = np.clip(S, 0.0, args.max_ratio)

        # Normalize for PNG display/storage in [0,1]
        if args.global_scale > 0:
            scale = args.global_scale
        else:
            scale = max(float(np.percentile(S, args.percentile)), 1e-6)
        S01 = np.clip(S / scale, 0.0, 1.0)

        # Save as 3-channel grayscale PNG
        S_rgb = np.repeat(S01[..., None], 3, axis=2)
        write_rgb(shading_root / rel, S_rgb)

    print(f"Done. Grayscale shading PNGs written to: {shading_root}")

if __name__ == "__main__":
    main()
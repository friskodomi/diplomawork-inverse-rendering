#!/usr/bin/env python3
"""
Flatten and split intrinsic dataset into train/val/test folders (no subfolders).

INPUT (nested scenes):
  IN_ROOT/
    final/<scene>/*.png
    albedo/<scene>/*.png
    shading/<scene>/*.png   (must exist; create it first)

OUTPUT (flat):
  OUT_ROOT/
    train/final/*.png
    train/albedo/*.png
    train/shading/*.png
    val/final/*.png
    val/albedo/*.png
    val/shading/*.png
    test/final/*.png
    test/albedo/*.png
    test/shading/*.png

Split is scene-based to avoid leakage across frames.
Flattened filename: <scene>__<frame>.png

Example:
  python split_sintel_flat_run.py
"""

from __future__ import annotations
from pathlib import Path
import argparse
import random
import shutil


# -----------------------------
# DEFAULTS (EDIT THESE IF NEEDED)
# -----------------------------
DEFAULT_IN_ROOT = r"E:\_Onlab2_training_data\sintel_images\training_intrinsic_refined\step2_grayscale"
DEFAULT_OUT_ROOT = r"E:\_Onlab2_training_data\sintel_images\training_intrinsic_refined_flat"

DEFAULT_FINAL_DIR = "final"
DEFAULT_ALBEDO_DIR = "albedo"
DEFAULT_SHADING_DIR = "shading"

DEFAULT_VAL_SCENES = 2
DEFAULT_TEST_SCENES = 2
DEFAULT_SEED = 0
# -----------------------------


def list_pngs(root: Path) -> list[Path]:
    return sorted([p for p in root.rglob("*.png") if p.is_file()])


def ensure_dirs(out_root: Path):
    for split in ["train", "val", "test"]:
        for sub in ["final", "albedo", "shading"]:
            (out_root / split / sub).mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser(description="Flatten + scene-split intrinsic dataset into train/val/test.")
    ap.add_argument("--in_root", type=str, default=DEFAULT_IN_ROOT)
    ap.add_argument("--out_root", type=str, default=DEFAULT_OUT_ROOT)

    ap.add_argument("--final_dir", type=str, default=DEFAULT_FINAL_DIR)
    ap.add_argument("--albedo_dir", type=str, default=DEFAULT_ALBEDO_DIR)
    ap.add_argument("--shading_dir", type=str, default=DEFAULT_SHADING_DIR)

    ap.add_argument("--val_scenes", type=int, default=DEFAULT_VAL_SCENES)
    ap.add_argument("--test_scenes", type=int, default=DEFAULT_TEST_SCENES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)

    ap.add_argument("--overwrite", action="store_true",
                    help="If set, deletes OUT_ROOT first before writing.")
    args = ap.parse_args()

    in_root = Path(args.in_root)
    out_root = Path(args.out_root)

    final_root = in_root / args.final_dir
    albedo_root = in_root / args.albedo_dir
    shading_root = in_root / args.shading_dir

    if not final_root.exists():
        raise SystemExit(f"Missing: {final_root}")
    if not albedo_root.exists():
        raise SystemExit(f"Missing: {albedo_root}")
    if not shading_root.exists():
        raise SystemExit(f"Missing: {shading_root} (create shading first)")

    if args.overwrite and out_root.exists():
        shutil.rmtree(out_root)

    final_paths = list_pngs(final_root)
    if not final_paths:
        raise SystemExit(f"No PNGs found under: {final_root}")

    # Scene-based split
    scenes = sorted({p.parent.name for p in final_paths})
    if len(scenes) < (args.val_scenes + args.test_scenes + 1):
        raise SystemExit(
            f"Not enough scenes ({len(scenes)}) for val_scenes={args.val_scenes} and test_scenes={args.test_scenes}."
        )

    rng = random.Random(args.seed)
    rng.shuffle(scenes)

    test_scenes = set(scenes[:args.test_scenes])
    val_scenes = set(scenes[args.test_scenes:args.test_scenes + args.val_scenes])
    train_scenes = set(scenes[args.test_scenes + args.val_scenes:])

    def split_of(scene: str) -> str:
        if scene in test_scenes:
            return "test"
        if scene in val_scenes:
            return "val"
        return "train"

    ensure_dirs(out_root)

    counts = {"train": 0, "val": 0, "test": 0, "skipped": 0}

    for f in final_paths:
        scene = f.parent.name
        split = split_of(scene)

        rel = f.relative_to(final_root)
        a_path = albedo_root / rel
        s_path = shading_root / rel
        if (not a_path.exists()) or (not s_path.exists()):
            counts["skipped"] += 1
            continue

        flat_name = f"{scene}__{f.name}"
        out_f = out_root / split / "final" / flat_name
        out_a = out_root / split / "albedo" / flat_name
        out_s = out_root / split / "shading" / flat_name

        shutil.copy2(f, out_f)
        shutil.copy2(a_path, out_a)
        shutil.copy2(s_path, out_s)
        counts[split] += 1

    print("Done.")
    print(f"IN_ROOT:  {in_root}")
    print(f"OUT_ROOT: {out_root}")
    print("Train scenes:", len(train_scenes), "Val scenes:", len(val_scenes), "Test scenes:", len(test_scenes))
    print("Files copied:", counts)
    print("Example output:", out_root / "train" / "final")


if __name__ == "__main__":
    main()
from __future__ import annotations
from pathlib import Path
import numpy as np
import imageio.v2 as imageio

def im2float01(img: np.ndarray) -> np.ndarray:
    if np.issubdtype(img.dtype, np.integer):
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)

def read_rgb(path: str | Path) -> np.ndarray:
    img = imageio.imread(path)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.shape[-1] == 4:
        img = img[..., :3]
    return im2float01(img)

def write_rgb(path: str | Path, img01: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img01 = np.clip(img01, 0.0, 1.0)
    imageio.imwrite(path, (img01 * 255.0 + 0.5).astype(np.uint8))

def list_png_recursive(root: str | Path):
    p = Path(root)
    return sorted([x for x in p.rglob("*.png") if x.is_file()])

def ensure_dirs(root: str | Path, subdirs: list[str]) -> None:
    root = Path(root)
    for s in subdirs:
        (root / s).mkdir(parents=True, exist_ok=True)

"""
Train/val split and augmentation settings shared by training, evaluation, visualization and distillation.

The split depends only on the tile names, val_ratio and seed, so every script that uses the same values
sees the same validation tiles.

  <data_root>/images/*.png, labels/*.txt      made by data/*-tiling.py
      -> <dest_root>/images/{train,val}, labels/{train,val}      symlinks, or copies with copy=True
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import List, Tuple

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO / "data" / "dataset"        # <DATA_ROOT>/<circle|ellipse>/{images,labels}
SPLIT_ROOT = REPO / "train" / "datasets"     # splits are created here
VAL_RATIO = 0.1
SEED = 42

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# Augmentation for grayscale tiles (--gray-friendly): geometric only, no color jitter
GRAY_FRIENDLY = {
    "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
    "fliplr": 0.5, "flipud": 0.0, "degrees": 5.0, "translate": 0.1, "scale": 0.5,
    "mosaic": 1.0, "mixup": 0.0,
}


def _link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists():
        return
    if dst.is_symlink():  # dangling link: the dataset was moved
        dst.unlink()
    if not copy:
        try:
            dst.symlink_to(src)
            return
        except OSError:  # e.g. Windows without developer mode
            pass
    shutil.copy2(src, dst)


def _gather_items(data_root: Path) -> List[Tuple[Path, Path]]:
    """Return (image, label) paths. The label may not exist: tiles without craters have no label file."""
    img_dir, lbl_dir = data_root / "images", data_root / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Expected {img_dir} and {lbl_dir}. Build the dataset first (see README, Data).")
    items = [(p, lbl_dir / f"{p.stem}.txt") for p in sorted(img_dir.glob("*")) if p.suffix.lower() in IMG_EXTS]
    if not items:
        raise RuntimeError(f"No images found under {img_dir}")
    return items


def make_split(
    dataset: str,
    data_root: str | Path = DATA_ROOT,
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
    fast: bool = False,
    limit_train: int | None = None,
    limit_val: int | None = None,
    copy: bool = False,
) -> Path:
    """Create (or complete) the split of data_root/<dataset> and return its folder."""
    items = _gather_items(Path(data_root).resolve() / dataset)
    random.Random(seed).shuffle(items)
    n_val = max(1, int(round(len(items) * val_ratio)))
    splits = {"val": items[:n_val], "train": items[n_val:]}

    if fast:
        limit_train = 128 if limit_train is None else limit_train
        limit_val = 32 if limit_val is None else limit_val
    if limit_train is not None:
        splits["train"] = splits["train"][:max(0, limit_train)]
    if limit_val is not None:
        splits["val"] = splits["val"][:max(0, limit_val)]

    suffix = "_fast" if fast else "_subset" if (limit_train or limit_val) else ""
    dest = SPLIT_ROOT / f"{dataset}{suffix}"
    for name, pairs in splits.items():
        img_out, lbl_out = dest / "images" / name, dest / "labels" / name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for img, lbl in pairs:
            _link_or_copy(img, img_out / img.name, copy)
            if lbl.exists():
                _link_or_copy(lbl, lbl_out / lbl.name, copy)
            else:
                (lbl_out / lbl.name).touch()  # empty label file: background tile
        extra = sum(1 for _ in img_out.iterdir()) - len(pairs)
        if extra:  # left over from other settings; mixing splits would leak training tiles into val
            raise RuntimeError(f"{img_out} holds {extra} tiles of another split. Delete {dest} and run again.")

    print(f"Split '{dataset}' at {dest}: {len(splits['train'])} train, {len(splits['val'])} val")
    return dest


def write_data_yaml(split_dir: Path, channels: int = 3) -> Path:
    """Write the Ultralytics data YAML next to the split folder and return its path."""
    path = split_dir.parent / f"{split_dir.name}_{channels}ch.yaml"
    path.write_text(
        f"path: {split_dir}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n  0: crater\n\n"
        f"channels: {channels}\n"
    )
    return path

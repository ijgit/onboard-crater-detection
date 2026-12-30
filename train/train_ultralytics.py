"""
Train an Ultralytics detector (YOLO or RT-DETR) on the tiled crater dataset.

  python train/train_ultralytics.py --dataset ellipse --model yolo11x.pt --epochs 100 --batch 32 --gray-friendly

The train/val split is created on the first run (see utils_split.py).
Results are saved in train/runs/<dataset>-<model>-detect/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import RTDETR, YOLO

from utils_split import DATA_ROOT, GRAY_FRIENDLY, REPO, SEED, VAL_RATIO, make_split, write_data_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an Ultralytics detector on the crater dataset")
    parser.add_argument("--dataset", choices=["circle", "ellipse"], default="circle")
    parser.add_argument("--data-root", type=str, default=str(DATA_ROOT), help="Folder containing circle/ and ellipse/")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Weights (.pt) or model config (.yaml)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", type=str, default="0", help="GPU id(s), e.g. 0 or 0,1, or cpu")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--channels", type=int, default=3, help="Input channels (1=grayscale, 3=RGB)")
    parser.add_argument("--gray-friendly", action="store_true", help="Disable HSV and use grayscale-friendly augments")
    parser.add_argument("--optimizer", type=str, default="auto", help="auto ignores --lr0; use e.g. SGD to set it")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO, help="Validation ratio (0~1)")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for splitting")
    parser.add_argument("--fast", action="store_true", help="Use a tiny subset for quick smoke tests")
    parser.add_argument("--limit-train", type=int, default=None, help="Limit number of training images (after split)")
    parser.add_argument("--limit-val", type=int, default=None, help="Limit number of validation images (after split)")
    parser.add_argument("--copy", action="store_true", help="Copy tiles into the split instead of symlinking")
    args = parser.parse_args()

    split = make_split(
        args.dataset, args.data_root, args.val_ratio, args.seed,
        fast=args.fast, limit_train=args.limit_train, limit_val=args.limit_val, copy=args.copy,
    )
    data_yaml = write_data_yaml(split, args.channels)

    model = RTDETR(args.model) if "rtdetr" in args.model.lower() else YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        optimizer=args.optimizer,
        lr0=args.lr0,
        project=str(REPO / "train" / "runs"),
        name=f"{args.dataset}-{Path(args.model).stem}-detect{'-fast' if args.fast else ''}",
        exist_ok=True,
        **(GRAY_FRIENDLY if args.gray_friendly else {}),
    )


if __name__ == "__main__":
    main()

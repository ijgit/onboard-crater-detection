"""
Save side-by-side images of validation tiles: raw | ground truth | predictions.

  # 8 random validation tiles
  python train/visualize_predictions.py --dataset ellipse --weights train/runs/ellipse-yolo11x-detect/weights/best.pt

  # specific validation tiles
  python train/visualize_predictions.py --dataset ellipse --weights ... --tiles tile_00001.png tile_00021.png

Images are saved in train/runs/vis-<run>/.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle
from PIL import Image
from ultralytics import RTDETR, YOLO

from utils_split import DATA_ROOT, REPO, SEED, VAL_RATIO, make_split


def draw_ground_truth(ax, label_path: Path, dataset: str, W: int, H: int) -> int:
    lines = [line.split() for line in label_path.read_text().splitlines() if line.strip()]
    for _, xc, yc, w, h in lines:
        xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
        style = dict(edgecolor="yellow", facecolor="none", linewidth=1.5)
        if dataset == "circle":
            ax.add_patch(Circle((xc, yc), w / 2, **style))
        else:  # ellipse labels store the axis-aligned box of the ellipse
            ax.add_patch(Rectangle((xc - w / 2, yc - h / 2), w, h, **style))
    return len(lines)


def draw_predictions(ax, boxes) -> int:
    for (x1, y1, x2, y2), conf in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, edgecolor="lime", facecolor="none", linewidth=1.5))
        ax.text(x1, y1 - 2, f"{conf:.2f}", color="lime", fontsize=8, va="bottom")
    return len(boxes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize predictions vs ground truth")
    parser.add_argument("--dataset", choices=["circle", "ellipse"], default="circle")
    parser.add_argument("--data-root", type=str, default=str(DATA_ROOT), help="Folder containing circle/ and ellipse/")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--tiles", nargs="+", default=None, help="Validation tiles to draw; default: random picks")
    parser.add_argument("--num", type=int, default=8, help="Number of random tiles")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="0", help="GPU id or cpu")
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--fast", action="store_true", help="Pick from the --fast subset")
    args = parser.parse_args()

    split = make_split(args.dataset, args.data_root, args.val_ratio, args.seed, fast=args.fast)
    val_dir = split / "images" / "val"
    if args.tiles:
        picks = [val_dir / name for name in args.tiles]
        missing = [p.name for p in picks if not p.exists()]
        if missing:
            raise SystemExit(f"Not in the validation split: {', '.join(missing)}")
    else:
        tiles = sorted(val_dir.iterdir())
        picks = random.Random(args.seed).sample(tiles, min(args.num, len(tiles)))

    weights = Path(args.weights)
    model = RTDETR(args.weights) if "rtdetr" in args.weights.lower() else YOLO(args.weights)
    run = weights.parents[1].name if weights.resolve().parent.name == "weights" else weights.stem
    out_dir = REPO / "train" / "runs" / f"vis-{run}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in picks:
        img = np.array(Image.open(path).convert("L"))
        H, W = img.shape
        pred = model.predict(
            source=str(path), imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device, verbose=False
        )[0]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax in axes:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
        n_gt = draw_ground_truth(axes[1], split / "labels" / "val" / f"{path.stem}.txt", args.dataset, W, H)
        n_pred = draw_predictions(axes[2], pred.boxes)
        for ax, title in zip(axes, (path.name, f"Ground truth ({n_gt})", f"Predictions, conf >= {args.conf} ({n_pred})")):
            ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out_dir / f"{path.stem}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved {len(picks)} images to {out_dir}")


if __name__ == "__main__":
    main()

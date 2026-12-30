"""
Evaluate trained weights on the validation split and save the metrics as JSON.

  python train/eval_metrics.py --dataset ellipse --weights train/runs/ellipse-yolo11x-detect/weights/best.pt

The split is the one used for training, as long as --val-ratio and --seed match the training run.
Results are saved in train/runs/eval-<run>/metrics_eval.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import RTDETR, YOLO

from utils_split import DATA_ROOT, REPO, SEED, VAL_RATIO, make_split, write_data_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a detector on the crater validation split")
    parser.add_argument("--dataset", choices=["circle", "ellipse"], default="circle")
    parser.add_argument("--data-root", type=str, default=str(DATA_ROOT), help="Folder containing circle/ and ellipse/")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0", help="GPU id or cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--fast", action="store_true", help="Evaluate on the --fast subset")
    args = parser.parse_args()

    weights = Path(args.weights)
    model = RTDETR(args.weights) if "rtdetr" in args.weights.lower() else YOLO(args.weights)
    channels = model.model.yaml.get("channels", 3)
    split = make_split(args.dataset, args.data_root, args.val_ratio, args.seed, fast=args.fast)
    run = weights.parents[1].name if weights.resolve().parent.name == "weights" else weights.stem

    results = model.val(
        data=str(write_data_yaml(split, channels)),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(REPO / "train" / "runs"),
        name=f"eval-{run}",
    )

    d = results.results_dict
    metrics = {
        "weights": str(weights),
        "dataset": args.dataset,
        "precision": float(d["metrics/precision(B)"]),
        "recall": float(d["metrics/recall(B)"]),
        "map50": float(d["metrics/mAP50(B)"]),
        "map50_95": float(d["metrics/mAP50-95(B)"]),
    }
    text = json.dumps(metrics, indent=2)
    (Path(results.save_dir) / "metrics_eval.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

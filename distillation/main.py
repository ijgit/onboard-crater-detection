"""
Distill a trained teacher detector into a small YOLO11 student on the tiled crater dataset.

  python distillation/main.py --loss fgd+ld --gray-friendly \
      --teacher train/runs/ellipse-yolo11x-detect/weights/best.pt

Run distillation/setup.sh once before. The fork it creates is imported here in place of the installed ultralytics.
The student sees the same train/val split as the teacher (train/utils_split.py). Single GPU only.
Results are saved in distillation/runs/<dataset>-<student>-<loss>-distill-<layers>/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FORK = HERE / "yolo-distiller"
if not (FORK / "ultralytics").is_dir():
    raise SystemExit("distillation/yolo-distiller/ is missing. Run: bash distillation/setup.sh")
sys.path[:0] = [str(FORK), str(REPO / "train")]

from ultralytics import YOLO  # noqa: E402  (the fork)

from utils_split import DATA_ROOT, GRAY_FRIENDLY, SEED, VAL_RATIO, make_split, write_data_yaml  # noqa: E402

LOSSES = ["cwd", "fgd", "ld", "cwd+ld", "fgd+ld", "fgd+cwd", "fgd+cwd+ld"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Knowledge distillation on the crater dataset")
    parser.add_argument("--dataset", choices=["circle", "ellipse"], default="ellipse")
    parser.add_argument("--data-root", type=str, default=str(DATA_ROOT), help="Folder containing circle/ and ellipse/")
    parser.add_argument("--teacher", type=str, default=str(REPO / "train/runs/ellipse-yolo11x-detect/weights/best.pt"))
    parser.add_argument("--student", type=str, default=str(REPO / "configs/yolo-11-3ch-nn.yaml"),
                        help="Model config (.yaml, trained from scratch) or weights (.pt)")
    parser.add_argument("--loss", choices=LOSSES, required=True)
    parser.add_argument("--layers", type=str, nargs="+", default=["16", "19", "22"],
                        help="Layers for FGD, and for CWD when used without FGD")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", type=str, default="0", help="GPU id or cpu")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--gray-friendly", action="store_true", help="Disable HSV and use grayscale-friendly augments")
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO, help="Validation ratio (0~1)")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for splitting")
    parser.add_argument("--limit-train", type=int, default=None, help="Limit number of training images (after split)")
    parser.add_argument("--limit-val", type=int, default=None, help="Limit number of validation images (after split)")
    parser.add_argument("--copy", action="store_true", help="Copy tiles into the split instead of symlinking")
    args = parser.parse_args()

    split = make_split(
        args.dataset, args.data_root, args.val_ratio, args.seed,
        limit_train=args.limit_train, limit_val=args.limit_val, copy=args.copy,
    )

    teacher = YOLO(args.teacher)
    teacher.model.eval()
    for p in teacher.model.parameters():
        p.requires_grad = False

    student = YOLO(args.student)
    if args.student.lower().endswith((".yaml", ".yml")):
        # Keep the trainer from falling back to a default pretrained checkpoint
        student.overrides.update(model=args.student, cfg=args.student, pretrained=False)

    student.train(
        data=str(write_data_yaml(split)),
        teacher=teacher.model,
        distillation_loss=args.loss,
        distillation_layers=args.layers,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        amp="fgd" not in args.loss,
        project=str(HERE / "runs"),
        name=f"{args.dataset}-{Path(args.student).stem}-{args.loss}-distill-{'-'.join(args.layers)}",
        **(GRAY_FRIENDLY if args.gray_friendly else {}),
    )


if __name__ == "__main__":
    main()

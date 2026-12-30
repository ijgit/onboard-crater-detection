# Onboard Crater Detection

Lightweight lunar crater detection for onboard use. YOLO detectors are trained on the LROC WAC global mosaic with labels from the Robbins crater database. A large teacher (YOLO11x) is then distilled into a YOLO11 student with 1.15 million parameters.

## Project Structure

```
├── requirements.txt
├── configs/
│   ├── yolo-11-3ch-nn.yaml       # Student: YOLO11 with width 0.15 (1.15 M parameters)
│   └── my_yolov8.yaml            # YOLOv8 with 1-channel (grayscale) input
├── data/
│   ├── download.sh               # Step 1: download the mosaic and the crater database
│   ├── prepare_labels.py         # Step 2: crater positions and sizes in mosaic pixels
│   ├── ellipse-tiling.py         # Step 3: tiles with YOLO labels from the ellipse fits
│   ├── circle-tiling.py          #         the same from the circle fits
│   └── tile-320-example.ipynb    # Tiles with their labels drawn on top
├── train/
│   ├── train_ultralytics.py      # Train a detector
│   ├── eval_metrics.py           # Precision, recall and mAP on the validation split
│   ├── visualize_predictions.py  # Tile | ground truth | predictions
│   ├── bench.py                  # Inference time and peak GPU memory
│   └── utils_split.py            # Train/validation split used by all scripts
└── distillation/
    ├── setup.sh                  # Clone the distillation code and link the two files below into it
    ├── trainer.py                # Trainer with the CWD, FGD and LD losses
    ├── default.yaml              # Default settings, including the distillation options
    └── main.py                   # Distill a teacher into a student
```

## Requirements

Python 3.10 and an NVIDIA GPU. The download script also needs `curl` and `unzip`.

```bash
pip install -r requirements.txt
```

Run all commands below from the repository root.

## Data Preparation

The dataset is built from two public files distributed by the USGS Astrogeology Science Center:

| Source | File in `data/` | Size |
|---|---|---|
| [LROC WAC global morphology mosaic, 100 m/px](https://astrogeology.usgs.gov/search/map/moon_lro_lroc_wac_global_morphology_mosaic_100m) | `Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif` | 5.96 GB |
| [Robbins lunar crater database](https://astrogeology.usgs.gov/search/map/moon_crater_database_v1_robbins) | `lunar_crater_database_robbins_2018.csv` | 238 MB (96 MB zipped) |

### 1. Download

```bash
bash data/download.sh
```

The script skips files that are already in `data/` and resumes an interrupted mosaic download.

The mosaic link redirects to AWS S3, which some campus and company networks block; `curl` then stops with an SSL error. In that case, download [the mosaic](https://planetarymaps.usgs.gov/mosaic/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif) on another network and copy or link it into `data/` under the same name.

### 2. Build the tiles

```bash
python data/prepare_labels.py    # writes the circle and ellipse tables to data/
python data/ellipse-tiling.py    # writes data/dataset/ellipse/{images,labels}
python data/circle-tiling.py     # writes data/dataset/circle/{images,labels}
```

The mosaic between 60°S and 60°N is cut into 320 × 320 px tiles (32 km at the equator), each overlapping the next by 50%. Labels are in YOLO format with one class, `crater`. A crater is labelled in a tile only if its whole box fits inside. For ellipses, the box is the upright rectangle around the rotated ellipse. Tiles without craters have no label file.

The experiments use the ellipse set; the circle set is needed only for `--dataset circle` and for comparison in the notebook. Building one set takes about 20 minutes and 9 GB of disk space. The result should be:

| | Craters in the table | Tiles | Label files | Labels |
|---|---|---|---|---|
| Ellipse | 1,239,073 | 153,906 | 152,292 | 3,575,422 |
| Circle | 1,239,113 | 153,906 | 152,291 | 3,577,799 |

For another tile size, change `TILE_SIZE` in the tiling scripts.

## Training

```bash
# Teacher
python train/train_ultralytics.py --dataset ellipse --model yolo11x.pt --epochs 100 --batch 32 --gray-friendly

# Baseline
python train/train_ultralytics.py --dataset ellipse --model yolo11n.pt --epochs 100 --batch 64 --gray-friendly

# Student without distillation
python train/train_ultralytics.py --dataset ellipse --model configs/yolo-11-3ch-nn.yaml --epochs 100 --batch 64 --gray-friendly

# 1-channel YOLOv8n
python train/train_ultralytics.py --dataset ellipse --model configs/my_yolov8n.yaml --epochs 100 --batch 128 --gray-friendly --channels 1
```

- Results are saved in `train/runs/<dataset>-<model>-detect/`.
- Pretrained weights such as `yolo11x.pt` are downloaded on first use. A `.yaml` model starts from random weights.
- The letter before `.yaml` in `my_yolov8n.yaml` selects the model size (`n`, `s`, `m`, `l` or `x`); the file on disk is `my_yolov8.yaml`.
- `--gray-friendly` turns off color augmentation.
- `--device 0,1` trains on two GPUs.
- `--fast --epochs 1` is a quick test on 128 tiles.

The first run splits the tiles at random into 90% training and 10% validation (seed 42) under `train/datasets/`. Evaluation, visualization and distillation use the same split.

### Evaluation

```bash
W=train/runs/ellipse-yolo11x-detect/weights/best.pt

python train/eval_metrics.py --dataset ellipse --weights $W
python train/visualize_predictions.py --dataset ellipse --weights $W --num 8
python train/bench.py --models $W --batch_sizes 1 8 16 32 64 --imgsz 640 --out train/runs/bench.csv
```

These write `train/runs/eval-<run>/metrics_eval.json`, images in `train/runs/vis-<run>/`, and `train/runs/bench.csv`. To benchmark the 1-channel model, pass trained weights: loaded from its `.yaml` alone, it is built with 3 channels.

## Knowledge Distillation

Train the teacher first, then run:

```bash
bash distillation/setup.sh    # once
python distillation/main.py --dataset ellipse --loss fgd+ld --gray-friendly
python distillation/main.py --dataset ellipse --loss fgd+cwd+ld --gray-friendly
```

By default, the teacher is `train/runs/ellipse-yolo11x-detect/weights/best.pt` and the student is `configs/yolo-11-3ch-nn.yaml`, trained from random weights for 100 epochs with batch size 64. Use `--teacher` and `--student` to change them.

| `--loss` | Distillation |
|---|---|
| `cwd` | Channel-wise distillation of feature maps |
| `fgd` | Focal and global distillation of feature maps |
| `ld` | Localization distillation of the predicted box distributions |
| `cwd+ld`, `fgd+ld`, `fgd+cwd`, `fgd+cwd+ld` | Combinations |

Results are saved in `distillation/runs/<dataset>-<student>-<loss>-distill-16-19-22/`, where the numbers are the layers given by `--layers`. Evaluate them with the same script as above:

```bash
python train/eval_metrics.py --dataset ellipse --weights distillation/runs/ellipse-yolo-11-3ch-nn-fgd+ld-distill-16-19-22/weights/best.pt
```

With batch size 64, `fgd+ld` uses about 28 GB of GPU memory and `fgd+cwd+ld` about 33 GB. Use a smaller `--batch` on smaller GPUs. Distillation runs on a single GPU.

## Third-Party Code

| Code | Version | Installed by |
|---|---|---|
| [Ultralytics](https://github.com/ultralytics/ultralytics) | 8.3.223, commit `c74507a` | `requirements.txt` |
| [yolo-distiller](https://github.com/danielsyahputra/yolo-distiller), a fork of Ultralytics 8.3.24 | commit `a2f004c` | `distillation/setup.sh` |

Both are licensed under AGPL-3.0. `distillation/trainer.py`, `distillation/default.yaml` and the files in `configs/` are modified Ultralytics files under the same license.

## References

**Data**

- Mosaic: E. J. Speyerer et al., "Lunar Reconnaissance Orbiter Camera Global Morphological Map of the Moon," LPSC 42, abstract 2387, 2011.
- Mosaic: R. V. Wagner et al., "New Mosaicked Data Products from the LROC Team," LPSC 46, abstract 1473, 2015.
- Camera: M. S. Robinson et al., "Lunar Reconnaissance Orbiter Camera (LROC) Instrument Overview," *Space Science Reviews* 150, 81–124, 2010. [doi:10.1007/s11214-010-9634-2](https://doi.org/10.1007/s11214-010-9634-2)
- Crater database: S. J. Robbins, "A New Global Database of Lunar Impact Craters >1–2 km: 1. Crater Locations and Sizes, Comparisons With Published Databases, and Global Analysis," *JGR: Planets* 124(4), 871–892, 2019. [doi:10.1029/2018JE005592](https://doi.org/10.1029/2018JE005592)

**Distillation**

- CWD: C. Shu et al., "Channel-wise Knowledge Distillation for Dense Prediction," ICCV 2021. [arXiv:2011.13256](https://arxiv.org/abs/2011.13256)
- FGD: Z. Yang et al., "Focal and Global Knowledge Distillation for Detectors," CVPR 2022. [arXiv:2111.11837](https://arxiv.org/abs/2111.11837)
- LD: Z. Zheng et al., "Localization Distillation for Dense Object Detection," CVPR 2022. [arXiv:2102.12252](https://arxiv.org/abs/2102.12252)

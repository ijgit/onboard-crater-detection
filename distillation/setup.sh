#!/usr/bin/env bash
# Get the distillation code into distillation/yolo-distiller/: danielsyahputra/yolo-distiller, a fork of
# Ultralytics 8.3.24, at a fixed commit, with its trainer.py and default.yaml linked to the versions in this folder.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

COMMIT=a2f004c6227ffb9e3c8fe172c824f96e51c20999
[ -d yolo-distiller ] || git clone https://github.com/danielsyahputra/yolo-distiller.git yolo-distiller
git -C yolo-distiller checkout -q "$COMMIT"
ln -sf ../../../trainer.py yolo-distiller/ultralytics/engine/trainer.py
ln -sf ../../../default.yaml yolo-distiller/ultralytics/cfg/default.yaml
echo "distillation/yolo-distiller is ready"

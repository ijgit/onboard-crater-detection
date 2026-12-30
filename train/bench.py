#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ultralytics pure-forward benchmark:
- No predict(), no NMS, no postprocess.
- Measures per-batch forward-only time (ms) and peak VRAM (MB).
- Uses synthetic random images (no disk I/O).

CSV columns:
  model_name,batch_size,imgsz,num_batches,images_used,
  avg_time_ms,min_time_ms,max_time_ms,
  avg_peak_mem_mb,min_peak_mem_mb,max_peak_mem_mb

Example:
  python train/bench.py --models yolov8n.pt yolo11x.pt configs/yolo-11-3ch-nn.yaml \
      --batch_sizes 1 8 16 32 64 --imgsz 640 --device cuda:0 --out train/runs/bench.csv
"""

warmup = 10
run_n = 50

import argparse
import os
import random
import time
from typing import List, Tuple, Optional

import numpy as np
import torch

# Ultralytics (YOLO/RTDETR)
try:
    from ultralytics import YOLO, RTDETR
except Exception:
    print("Ultralytics 패키지를 불러오지 못했습니다. 설치 후 다시 시도하세요: pip install ultralytics")
    raise

# 안정적 피크 측정을 위해 cuDNN workspace 튐 방지
torch.backends.cudnn.benchmark = False


# ---------------------- Utils ---------------------- #
def load_model(model_path: str, device: str):
    """Try RTDETR first; fallback to YOLO. Move to device, fuse if possible, set eval()."""
    try:
        m = RTDETR(model_path)
    except Exception:
        m = YOLO(model_path)
    m.to(device)
    try:
        m.fuse()
    except Exception:
        pass
    m.eval()
    return m


def infer_input_channels(model) -> int:
    """Infer expected input channels from Ultralytics model wrappers.
    Tries common attributes, falls back to 3.
    """
    # Prefer explicit attribute on the inner torch model
    for obj in (getattr(model, "model", None), model):
        if obj is None:
            continue
        # 1) ch attribute (many Ultralytics modules expose this)
        ch = getattr(obj, "ch", None)
        if isinstance(ch, int) and ch in (1, 3):
            return ch
        # 2) YAML dict with channels
        yaml_dict = getattr(obj, "yaml", None)
        if isinstance(yaml_dict, dict):
            c = yaml_dict.get("channels")
            if isinstance(c, int) and c in (1, 3):
                return c
    return 3


def make_batches_synthetic(num_images: int, batch_size: int, num_batches: int, cycle: bool, shuffle: bool):
    """
    Create batches of synthetic 'indices' only; actual tensors are generated on-the-fly in the loop.
    Returns (batches, effective_num_batches, images_used)
    """
    idxs = list(range(num_images))
    if shuffle:
        random.shuffle(idxs)

    need = batch_size * num_batches
    if num_images >= need:
        chosen = idxs[:need]
    else:
        if cycle:
            rep = (need + num_images - 1) // num_images
            chosen = (idxs * rep)[:need]
        else:
            nb = max(1, min(num_batches, max(1, num_images // batch_size)))
            need = nb * batch_size
            chosen = idxs[:need]
            num_batches = nb
            print(f"[INFO] 이미지(가상) 부족으로 배치 수를 {num_batches}로 조정")

    return [chosen[i:i + batch_size] for i in range(0, len(chosen), batch_size)][:num_batches], num_batches, len(chosen)


# ---------------------- Core Benchmark ---------------------- #
@torch.no_grad()
def run_n_batches_forward_only(
    model,
    batch_size: int,
    imgsz: int,
    device: str,
    half: bool,
    num_batches: int = 10,
    cycle: bool = True,
    shuffle: bool = False,
    synth_pool: int = 64,
    channels: Optional[int] = None,  # None이면 모델에서 추론
    seed: Optional[int] = 1234,
) -> Tuple[
    float, float, float,   # avg_time_ms, min_time_ms, max_time_ms
    float, float, float,   # avg_peak_mb, min_peak_mb, max_peak_mb
    int, int               # ran_batches, images_used
]:
    """
    전처리/후처리 없이 순수 model.model() forward 동안의
    - 배치별 inference time(ms)
    - 배치별 GPU peak memory(MB)
    를 측정해 최소/평균/최대 반환.
    """
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev_index = 0
    if use_cuda and ":" in device:
        try:
            dev_index = int(device.split(":")[1])
        except Exception:
            dev_index = 0

    # 모델 기대 채널 수 추론
    expected_ch = channels if channels is not None else infer_input_channels(model)

    # stride 경고 (그대로 실행)
    try:
        stride = model.model.stride
        if isinstance(stride, (list, tuple)):
            stride = int(max(stride))
        else:
            stride = int(stride)
    except Exception:
        stride = 32
    if imgsz % stride != 0:
        print(f"[WARN] imgsz({imgsz})가 stride({stride})의 배수가 아닙니다. 그대로 진행합니다.")

    # 배치 인덱스 구성
    batches, num_batches, images_used = make_batches_synthetic(
        num_images=max(synth_pool, batch_size),
        batch_size=batch_size,
        num_batches=num_batches,
        cycle=cycle,
        shuffle=shuffle,
    )

    # 워밍업 (측정 제외)
    if use_cuda:
        torch.cuda.set_device(dev_index)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    dtype = torch.float16 if (half and use_cuda) else torch.float32
    randinput = torch.rand((batch_size, expected_ch, imgsz, imgsz), device=device, dtype=dtype)
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model.model(randinput)
    if use_cuda:
        torch.cuda.synchronize()

    # CUDA 타이머 준비
    use_events = use_cuda
    if use_events:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

    time_ms_list: List[float] = []
    peak_mb_alloc_list: List[float] = []
    peak_mb_reserved_list: List[float] = []

    # 본 측정 루프
    for i in range(run_n):
 
        # peak 메모리 초기화
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

        torch.cuda.synchronize()
        # 타이밍 시작
        start = time.perf_counter()

        # 순수 forward
        with torch.inference_mode():
            _ = model.model(randinput)

        torch.cuda.synchronize()
        end = time.perf_counter()

        elapsed_ms = (end - start) * 1000.0
        time_ms_list.append(elapsed_ms)

        peak_alloc = torch.cuda.max_memory_allocated(dev_index)
        peak_reserved = torch.cuda.max_memory_reserved(dev_index)

        peak_mb_alloc_list.append(peak_alloc / (1024 ** 2))
        peak_mb_reserved_list.append(peak_reserved / (1024 ** 2))

        torch.cuda.empty_cache()

    # 통계
    if time_ms_list:
        avg_time = float(np.mean(time_ms_list))
        std_time = float(np.std(time_ms_list))
    else:
        avg_time = min_time = max_time = float("nan")

    if peak_mb_alloc_list:
        avg_peak_alloc = float(np.nanmean(peak_mb_alloc_list))
        std_peak_alloc = float(np.nanstd(peak_mb_alloc_list))
    else:
        avg_peak_alloc = min_peak_alloc = max_peak_alloc = float("nan")

    if peak_mb_reserved_list:
        avg_peak_reserved = float(np.nanmean(peak_mb_reserved_list))
        std_peak_reserved = float(np.nanstd(peak_mb_reserved_list))
    else:
        avg_peak_reserved = min_peak_reserved = max_peak_reserved = float("nan")

    return avg_time, std_time, avg_peak_alloc, std_peak_alloc, avg_peak_reserved, std_peak_reserved


# ---------------------- CLI ---------------------- #
def main():
    parser = argparse.ArgumentParser(description="Ultralytics pure-forward benchmark (time + peak VRAM)")
    parser.add_argument("--models", nargs="+", required=True, help="모델 가중치(.pt) 경로들 (예: rtdetr-l.pt yolov8n.pt)")
    parser.add_argument("--batch_sizes", nargs="+", type=int, required=True, help="배치 크기 목록 (예: 1 8 16)")
    parser.add_argument("--imgsz", "--imgszs", dest="imgszs", nargs="+", type=int, required=True, help="이미지 크기 목록 (예: 320 640)")
    parser.add_argument("--device", type=str, default="cuda:0", help="디바이스 (예: cuda:0 또는 cpu)")
    parser.add_argument("--out", type=str, default="benchmark_peak_forward.csv", help="출력 CSV 파일 경로")
    parser.add_argument("--num_batches", type=int, default=10, help="배치 forward 횟수 (기본 10)")
    parser.add_argument("--half", action="store_true", help="FP16 추론 사용 (CUDA 전용; 기본은 FP32)")
    parser.add_argument("--no_cycle", action="store_true", help="이미지 부족 시 순환 사용 안 함")
    parser.add_argument("--shuffle", action="store_true", help="배치 구성용 인덱스 셔플")
    parser.add_argument("--synth-pool", type=int, default=64, help="가상 이미지 인덱스 풀 크기")
    parser.add_argument("--channels", type=int, default=None, help="랜덤 이미지 채널 수 (기본: 자동 추론)")
    parser.add_argument("--seed", type=int, default=1234, help="난수 시드")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(
            "model_name,batch_size,imgsz,"
            "avg_time_ms,std_time_ms,"
            "avg_peak_mem_mb,std_peak_mem_mb,"
            "avg_peak_reserved_mb,std_peak_reserved_mb\n"
        )

    for model_path in args.models:
        model_name = os.path.basename(model_path)
        print(f"\n[Load] {model_name}")
        model = load_model(model_path, args.device)
        auto_ch = infer_input_channels(model)
        print(f"[Info] inferred input channels = {auto_ch}")

        for bs in args.batch_sizes:
            for size in args.imgszs:
                ch_used = args.channels if args.channels is not None else auto_ch
                print(f"[Run] model={model_name} | batch={bs} | imgsz={size} | half={args.half} | num_batches={args.num_batches} | channels={ch_used}")
                try:
                    (
                        avg_time, std_time,
                        avg_peak_alloc, std_peak_alloc,
                        avg_peak_reserved, std_peak_reserved,
                    ) = run_n_batches_forward_only(
                        model=model,
                        batch_size=bs,
                        imgsz=size,
                        device=args.device,
                        half=args.half,
                        num_batches=args.num_batches,
                        cycle=not args.no_cycle,
                        shuffle=args.shuffle,
                        synth_pool=args.synth_pool,
                        channels=ch_used,
                        seed=args.seed,
                    )
                except Exception as e:
                    print(f"  ! 실패: {e}")
                    avg_time = min_time = max_time = float("nan")
                    avg_peak = min_peak = max_peak = float("nan")
                    ran_batches = 0
                    images_used = 0

                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(
                        f"{model_name},{bs},{size},"
                        f"{avg_time:.3f},{std_time:.3f},"
                        f"{avg_peak_alloc:.2f},{std_peak_alloc:.2f},"
                        f"{avg_peak_reserved:.2f},{std_peak_reserved:.2f}\n"
                    )

        # 메모리 정리
        try:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    print(f"\n완료! 결과 CSV: {args.out}")


if __name__ == "__main__":
    main()


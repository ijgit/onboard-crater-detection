#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pathlib, numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
from PIL import Image
from tqdm import tqdm

# ---- 정밀 투영을 위한 pyproj (없으면 선형 폴백) ----
try:
    from pyproj import CRS, Transformer
    _HAS_PYPROJ = True
except Exception:
    _HAS_PYPROJ = False

# ───────── 파라미터 및 상수 ─────────────────────────────────────────
HERE = pathlib.Path(__file__).resolve().parent
IMG = HERE / "Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif"
CIRCLE_CSV = HERE / "lunar_crater_database_robbins_2018_circle.csv"  # circle용 CSV (없으면 원본 컬럼 사용)
CLS_ID = 0  # YOLO class id

def wrap180(lon_deg):
    """Convert 0–360° to –180–+180°"""
    return ((lon_deg + 180) % 360) - 180

# 320x320 pixel sliding window tiling (Circle)
TILE_SIZE = 320
OVERLAP = 0.5
STEP_SIZE = int(TILE_SIZE * (1 - OVERLAP))  # 160 px
LAT_LIMIT = 60.0  # |lat| <= 60deg

# Output folders (circle)
OUT_CIRCLE_I = HERE / "dataset/circle/images"; OUT_CIRCLE_I.mkdir(parents=True, exist_ok=True)
OUT_CIRCLE_L = HERE / "dataset/circle/labels"; OUT_CIRCLE_L.mkdir(parents=True, exist_ok=True)

# ========= 정밀 변환 유틸 =========
def _infer_geographic_crs_for_moon(ds_crs):
    """
    래스터 CRS에서 반경을 추정해 동일 반경의 longlat(Moon) CRS를 구성.
    ds_crs가 없거나 파싱 실패 시 Moon mean radius(1737400 m)를 사용.
    """
    if not _HAS_PYPROJ or ds_crs is None:
        return None
    R = 1737400.0  # moon mean radius [m] default
    try:
        proj_str = ds_crs.to_proj4() if hasattr(ds_crs, "to_proj4") else str(ds_crs)
        for token in str(proj_str).split():
            if token.startswith("+R=") or token.startswith("+a="):
                R = float(token.split("=")[1])
                break
        return CRS.from_proj4(f"+proj=longlat +R={R} +no_defs")
    except Exception:
        return CRS.from_proj4(f"+proj=longlat +R={R} +no_defs")

def _build_transformer(ds):
    """(lon,lat) -> ds.crs 로 변환하는 Transformer (없으면 None)."""
    if not _HAS_PYPROJ or ds.crs is None:
        return None
    try:
        geog = _infer_geographic_crs_for_moon(ds.crs)
        return Transformer.from_crs(geog, ds.crs, always_xy=True)
    except Exception:
        return None

def lonlat_to_pixel(lon_deg_arr, lat_deg_arr, ds, transformer=None):
    """
    (lon,lat) [deg] 배열 -> (col,row) [px]
    transformer가 있으면: (lon,lat)->(x,y in ds.crs) -> Affine inverse -> (col,row)
    없으면: 전구 equirectangular 선형 폴백.
    """
    H, W = ds.height, ds.width
    lon = np.asarray(lon_deg_arr, dtype=float)
    lat = np.asarray(lat_deg_arr, dtype=float)

    if transformer is not None:
        x, y = transformer.transform(lon, lat)   # to ds.crs
        inv = ~ds.transform                     # Affine inverse
        col, row = inv * (x, y)                 # vectorized affine multiply
        return col, row
    else:
        # 폴백: 전구 단순 원통(등간격) 가정
        col = (lon + 180.0) / 360.0 * W
        row = (90.0 - lat) / 180.0 * H
        return col, row

def lat_to_row(lat_deg, ds, transformer=None, ref_lon=0.0):
    """
    특정 위도(lat_deg)에 해당하는 전역 row(픽셀)를 반환.
    transformer가 있으면 투영 기반, 없으면 선형 폴백.
    """
    if transformer is None:
        H = ds.height
        return (90.0 - float(lat_deg)) / 180.0 * H
    col, row = lonlat_to_pixel(np.array([ref_lon]), np.array([lat_deg]), ds, transformer)
    return float(row[0])

# ========= 사이즈 해석기 (circle) =========
def _circle_size_to_pixels(row, mpp):
    """
    한 개 레코드에서 원의 '지름(px)'을 반환.
    우선순위: r(px) -> w/h(px) -> diam_km(km) -> DIAM_CIRC_IMG(km)
    반환: (diam_px)  [float or np.nan]
    """
    # r(px)
    if "r" in row and pd.notna(row["r"]):
        r = float(row["r"])
        if r > 0:
            return 2.0 * r

    # w/h(px)
    has_w = ("w" in row and pd.notna(row["w"]))
    has_h = ("h" in row and pd.notna(row["h"]))
    if has_w or has_h:
        w = float(row["w"]) if has_w else np.inf
        h = float(row["h"]) if has_h else np.inf
        mn = min(w, h)
        if np.isfinite(mn) and mn > 0:
            return float(mn)

    # diam_km (km) -> px
    if "diam_km" in row and pd.notna(row["diam_km"]):
        diam_km = float(row["diam_km"])
        if diam_km > 0:
            return (diam_km * 1000.0) / mpp

    # DIAM_CIRC_IMG (km) -> px (원본 Robbins 컬럼)
    if "DIAM_CIRC_IMG" in row and pd.notna(row["DIAM_CIRC_IMG"]):
        diam_km = float(row["DIAM_CIRC_IMG"])
        if diam_km > 0:
            return (diam_km * 1000.0) / mpp

    return np.nan

# ========= 메인 =========
def main():
    print("=== Circle Tiling Program Started ===")
    required = [IMG, CIRCLE_CSV]
    missing = [f for f in required if not pathlib.Path(f).exists()]
    if missing:
        print("Missing files:")
        for f in missing: print("  -", f)
        return

    try:
        df_circle = pd.read_csv(CIRCLE_CSV)
        print(f"Circle data: {len(df_circle)}")
    except Exception as e:
        print(f"Error loading circle csv: {e}")
        return

    tiles = create_circle_dataset(df_circle, OUT_CIRCLE_I, OUT_CIRCLE_L)

    print("\n=== Tiling Completed ===")
    print(f"Circle dataset: {tiles} tiles")
    print(f"  Images: {OUT_CIRCLE_I}")
    print(f"  Labels: {OUT_CIRCLE_L}")

def create_circle_dataset(df_data, output_img_dir, output_label_dir):
    print("\n=== CIRCLE Dataset Creation Started ===")
    with rasterio.open(IMG) as ds:
        H, W = ds.height, ds.width
        mpp = abs(float(ds.transform.a))  # meters per pixel (x 방향)
        print(f"Original image size: {W} x {H}")
        print(f"Tile size: {TILE_SIZE} x {TILE_SIZE}")
        print(f"Step size: {STEP_SIZE} (overlap {OVERLAP*100}%)")
        print(f"Latitude range: ±{LAT_LIMIT} degrees")
        print(f"Raster resolution: {mpp:.3f} m/pixel")

        # |lat|<=LAT_LIMIT 범위만 타일링 (전역 row로 변환)
        try:
            geog = _infer_geographic_crs_for_moon(ds.crs) if ds.crs else None
            transformer = Transformer.from_crs(geog, ds.crs, always_xy=True) if (_HAS_PYPROJ and geog) else None
        except Exception:
            transformer = None

        row_top    = int(np.floor(lat_to_row(+LAT_LIMIT, ds, transformer)))
        row_bottom = int(np.ceil (lat_to_row(-LAT_LIMIT, ds, transformer)))
        y_start = max(0, min(row_top, row_bottom))
        y_end   = min(H, max(row_top, row_bottom))
        print(f"Tiling area y range: {y_start} ~ {y_end} (height: {y_end - y_start})")

        # 좌표 원천: 우선 x,y → 없으면 LON_CIRC_IMG/LAT_CIRC_IMG
        has_xy = {'x','y'}.issubset(df_data.columns)
        if not has_xy:
            if not {'LON_CIRC_IMG','LAT_CIRC_IMG'}.issubset(df_data.columns):
                raise RuntimeError("x,y가 없고 LON_CIRC_IMG/LAT_CIRC_IMG도 없어 좌표를 얻을 수 없습니다.")
            lon_deg = df_data["LON_CIRC_IMG"].apply(wrap180).to_numpy(float)
            lat_deg = df_data["LAT_CIRC_IMG"].to_numpy(float)
            col_px_all, row_px_all = lonlat_to_pixel(lon_deg, lat_deg, ds, transformer)
        else:
            col_px_all = df_data['x'].to_numpy(float)
            row_px_all = df_data['y'].to_numpy(float)

        tile_id = 0
        for y in tqdm(range(y_start, y_end - TILE_SIZE + 1, STEP_SIZE), desc="circle Y tiles"):
            for x in range(0, W - TILE_SIZE + 1, STEP_SIZE):
                x_min, y_min = x, y
                x_max, y_max = x + TILE_SIZE, y + TILE_SIZE

                tile_img = ds.read(1, window=Window(x, y, TILE_SIZE, TILE_SIZE))
                if np.all(tile_img == 0):
                    continue

                # 중심 위치로 1차 필터
                mask = (col_px_all >= x_min) & (col_px_all <= x_max) & \
                       (row_px_all >= y_min) & (row_px_all <= y_max)
                if not np.any(mask):
                    Image.fromarray(tile_img).save(output_img_dir / f"tile_{tile_id:05d}.png")
                    tile_id += 1
                    continue

                sub  = df_data[mask].copy()
                cols = col_px_all[mask] - x_min
                rows = row_px_all[mask] - y_min

                yolo_rows = []
                for i, (_, cr) in enumerate(sub.iterrows()):
                    col = float(cols[i]); row = float(rows[i])

                    # 원의 지름(px) 계산
                    diam_px = _circle_size_to_pixels(cr, mpp)
                    if not np.isfinite(diam_px) or diam_px <= 0:
                        continue

                    radius = diam_px / 2.0

                    # 타일 경계 내 완전 포함 검사(원 bbox 기준)
                    x1, y1 = col - radius, row - radius
                    x2, y2 = col + radius, row + radius
                    if x1 < 0 or y1 < 0 or x2 >= TILE_SIZE or y2 >= TILE_SIZE:
                        continue

                    # YOLO 정규화 (bw = bh = 직경/TILE_SIZE)
                    cx = col / TILE_SIZE
                    cy = row / TILE_SIZE
                    bw = diam_px / TILE_SIZE
                    bh = bw

                    yolo_rows.append(f"{CLS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                # 저장
                Image.fromarray(tile_img).save(output_img_dir / f"tile_{tile_id:05d}.png")
                if yolo_rows:
                    with open(output_label_dir / f"tile_{tile_id:05d}.txt", "w") as f:
                        f.write("\n".join(yolo_rows) + "\n")
                tile_id += 1

    return tile_id


if __name__ == "__main__":
    main()

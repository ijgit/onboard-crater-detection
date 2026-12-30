#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert the Robbins (2018) crater database into the pixel-space tables read by the tiling scripts.

Input  (in this folder)
    lunar_crater_database_robbins_2018.csv
    Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif   (only the georeferencing header is read)
Output (in this folder)
    lunar_crater_database_robbins_2018_circle.csv    x, y, w, h, r, diam_km, cls
    lunar_crater_database_robbins_2018_ellipse.csv   original columns + x, y, w, h, cls, theta

x, y, w, h and r are in mosaic pixels; theta is the ellipse angle in degrees, copied from the database.
"""

import pathlib

import pandas as pd
import rasterio
from pyproj import CRS, Transformer

HERE = pathlib.Path(__file__).resolve().parent
IMG = HERE / "Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif"
CSV = HERE / "lunar_crater_database_robbins_2018.csv"
OUT_CIRCLE = HERE / "lunar_crater_database_robbins_2018_circle.csv"
OUT_ELLIPSE = HERE / "lunar_crater_database_robbins_2018_ellipse.csv"

LAT_MAX = 77.5  # keep |lat| <= 77.5 deg
CLS_ID = 0      # YOLO class id


def wrap180(lon_deg):
    """0-360 deg -> -180-+180 deg"""
    return ((lon_deg + 180) % 360) - 180


def make_lonlat_to_pixel(ds):
    """Return a function (lon, lat) [deg] -> (col, row) [px] for the open mosaic."""
    radius = 1737400.0  # mean lunar radius [m], replaced by the mosaic's own value when present
    for token in ds.crs.to_proj4().split():
        if token.startswith(("+R=", "+a=")):
            radius = float(token.split("=")[1])
            break
    moon_lonlat = CRS.from_proj4(f"+proj=longlat +R={radius} +no_defs")
    transformer = Transformer.from_crs(moon_lonlat, ds.crs, always_xy=True)
    to_pixel = ~ds.transform

    def lonlat_to_pixel(lon_deg, lat_deg):
        return to_pixel * transformer.transform(wrap180(lon_deg).to_numpy(float), lat_deg.to_numpy(float))

    return lonlat_to_pixel


def circle_table(df, lonlat_to_pixel, mpp):
    cols = ["LON_CIRC_IMG", "LAT_CIRC_IMG", "DIAM_CIRC_IMG"]
    df = df[df[cols].notna().all(axis=1) & (df["LAT_CIRC_IMG"].abs() <= LAT_MAX) & (df["DIAM_CIRC_IMG"] > 0)]
    x, y = lonlat_to_pixel(df["LON_CIRC_IMG"], df["LAT_CIRC_IMG"])
    diam_px = df["DIAM_CIRC_IMG"] * 1000.0 / mpp
    return pd.DataFrame({
        "x": x, "y": y, "w": diam_px, "h": diam_px, "r": diam_px / 2.0,
        "diam_km": df["DIAM_CIRC_IMG"], "cls": CLS_ID,
    })


def ellipse_table(df, lonlat_to_pixel, mpp):
    cols = ["LON_ELLI_IMG", "LAT_ELLI_IMG", "DIAM_ELLI_MAJOR_IMG", "DIAM_ELLI_MINOR_IMG", "DIAM_ELLI_ANGLE_IMG"]
    df = df[df[cols].notna().all(axis=1) & (df["LAT_ELLI_IMG"].abs() <= LAT_MAX)].copy()
    df["x"], df["y"] = lonlat_to_pixel(df["LON_ELLI_IMG"], df["LAT_ELLI_IMG"])
    df["w"] = df["DIAM_ELLI_MAJOR_IMG"] * 1000.0 / mpp
    df["h"] = df["DIAM_ELLI_MINOR_IMG"] * 1000.0 / mpp
    df["cls"] = CLS_ID
    df["theta"] = df["DIAM_ELLI_ANGLE_IMG"]
    return df


def main():
    missing = [p.name for p in (IMG, CSV) if not p.exists()]
    if missing:
        raise SystemExit("Missing files in data/ (run data/download.sh first): " + ", ".join(missing))

    df = pd.read_csv(CSV)
    with rasterio.open(IMG) as ds:
        mpp = float(ds.transform.a)  # meters per pixel
        lonlat_to_pixel = make_lonlat_to_pixel(ds)
        for table, out in ((circle_table, OUT_CIRCLE), (ellipse_table, OUT_ELLIPSE)):
            result = table(df, lonlat_to_pixel, mpp)
            result.to_csv(out, index=False)
            print(f"{out.name}: {len(result)} craters")


if __name__ == "__main__":
    main()

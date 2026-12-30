#!/usr/bin/env bash
# Download the two public inputs of the dataset into data/:
#   lunar_crater_database_robbins_2018.csv               238 MB (96 MB zipped)
#   Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif   5.96 GB
# Safe to re-run: files that are already here are skipped, and an interrupted mosaic download resumes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

CSV=lunar_crater_database_robbins_2018.csv
CSV_BYTES=238483500
ZIP_URL=https://astrogeology.usgs.gov/ckan/dataset/f89f5478-b69a-486c-b9b5-30d7b0c5ad2b/resource/c4f25cc2-4f8a-4207-a845-5e176da3ac5a/download/lunar_crater_database_robbins_2018

MOSAIC=Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif
MOSAIC_BYTES=5959263751
MOSAIC_URL=https://planetarymaps.usgs.gov/mosaic/$MOSAIC

die() { echo "error: $*" >&2; exit 1; }

# True if the file is already here. Stops if a file of that name has another size, so nothing gets overwritten.
present() {
    [ -e "$1" ] || return 1
    local n; n=$(wc -c < "$1")
    [ "$n" -eq "$2" ] || die "data/$1 is $n bytes, expected $2. Move it away and run this script again."
    echo "[skip] data/$1 is already here"
}

# Move a finished download into place after checking its size.
finish() {
    local n; n=$(wc -c < "$1")
    [ "$n" -eq "$3" ] || die "data/$1 is $n bytes, expected $3. The download is incomplete or the source has changed."
    mv "$1" "$2"
    echo "[done] data/$2"
}

if ! present "$CSV" "$CSV_BYTES"; then
    curl -fL --retry 3 -o robbins_2018.zip.part "$ZIP_URL" || die "crater database download failed"
    unzip -p robbins_2018.zip.part "*/data/$CSV" > "$CSV.part"
    finish "$CSV.part" "$CSV" "$CSV_BYTES"
    rm robbins_2018.zip.part
fi

if ! present "$MOSAIC" "$MOSAIC_BYTES"; then
    curl -fL --retry 3 -C - -o "$MOSAIC.part" "$MOSAIC_URL" || die "mosaic download failed.
The USGS link redirects to AWS S3 (asc-pds-services.s3.us-west-2.amazonaws.com), which some campus and company
networks block; an SSL error right after the redirect is the usual sign. In that case download
  $MOSAIC_URL
on another network and copy it into data/."
    finish "$MOSAIC.part" "$MOSAIC" "$MOSAIC_BYTES"
fi

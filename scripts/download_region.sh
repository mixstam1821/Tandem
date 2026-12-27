#!/usr/bin/env bash
# Download every DR4 product Tandem needs for one sky region, verifying MD5 sums.
# usage: scripts/download_region.sh 0010
set -euo pipefail
R=${1:?region, e.g. 0010}; ROOT=$(cd "$(dirname "$0")/.." && pwd); B=https://cdn.gea.esac.esa.int/Gaia/gdr4
OUT=$ROOT/data/raw/$R; mkdir -p "$OUT"; cd "$OUT"; : > want.md5; : > want.urls
for P in Golden_sample/EpochAstrometryGoldenSample Spectroscopy/RvsEpochParametersSingle GaiaSourceWithRv \
         Non-single_stars/NssTwoBodyOrbit Non-single_stars/NssTwoBodyOrbitSupp Non-single_stars/NssAccelerationAstroSupp Non-single_stars/NssAccelerationAstro Non-single_stars/NssNonLinearSpectro \
         Spectroscopy/RvsTwoBodyOrbit; do
  curl -sf --retry 3 "$B/$P/_MD5SUM.txt" | grep "region=$R/" | while read -r sum path; do
    path=${path#\*}; path=${path#./}
    echo "$sum  $(basename "$path")" >> want.md5; echo "$B/$P/$path" >> want.urls
  done
done
xargs -P 4 -I{} sh -c 'f=$(basename "$1"); [ -s "$f" ] || { curl -sf --retry 5 -o "$f.part" "$1" && mv "$f.part" "$f"; }' _ {} < want.urls
md5sum -c want.md5

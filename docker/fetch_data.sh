#!/usr/bin/env bash
# Download the two Git LFS rosbags (complex.bag 153 MB, experiment.bag 260 MB)
# through GitHub's LFS batch API, for checkouts made without git-lfs.
# Usage: docker/fetch_data.sh <output dir> [complex|experiment|all]
set -euo pipefail
OUT="${1:?usage: fetch_data.sh <output dir> [complex|experiment|all]}"
WHICH="${2:-all}"
REPO_URL="https://github.com/JuyeopHan/dsk3dom_public.git"
mkdir -p "$OUT"

fetch() {
  local name="$1" oid="$2" size="$3" href
  if [ -f "$OUT/$name.bag" ] && [ "$(stat -c %s "$OUT/$name.bag")" = "$size" ]; then
    echo "[fetch] $name.bag already present"; return
  fi
  href=$(curl -fsSL -X POST \
      -H "Accept: application/vnd.git-lfs+json" \
      -H "Content-Type: application/vnd.git-lfs+json" \
      -d "{\"operation\":\"download\",\"transfers\":[\"basic\"],\"objects\":[{\"oid\":\"$oid\",\"size\":$size}]}" \
      "$REPO_URL/info/lfs/objects/batch" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["objects"][0]["actions"]["download"]["href"])')
  echo "[fetch] downloading $name.bag ($size bytes)"
  curl -fsSL --retry 3 -o "$OUT/$name.bag.part" "$href"
  echo "$oid  $OUT/$name.bag.part" | sha256sum -c -
  mv "$OUT/$name.bag.part" "$OUT/$name.bag"
}

case "$WHICH" in
  complex|all) fetch complex 50aae24b2b182868c3bfafad5030537d4fa292af77e1cdf347fce1074def5f9b 153491521 ;;
esac
case "$WHICH" in
  experiment|all) fetch experiment c778588986e0efea9f7b99889b56fa7dacb71d3a2df0c6afdb9f1a5e36816d04 259736988 ;;
esac

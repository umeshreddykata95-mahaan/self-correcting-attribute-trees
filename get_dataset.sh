#!/usr/bin/env bash
# Downloads the Oxford-IIIT Pet dataset (~800 MB) into part1/data/oxford_pets.
# Public, no account or login needed. Safe to re-run: it resumes and skips
# work that is already done.
set -euo pipefail

DEST="$(cd "$(dirname "$0")" && pwd)/part1/data/oxford_pets"
mkdir -p "$DEST"
cd "$DEST"

BASE="https://thor.robots.ox.ac.uk/~vgg/data/pets"

fetch () {           # fetch <file>
  if [ -f "$1" ]; then
    echo "[skip] $1 already downloaded"
  else
    echo "[get ] $1"
    curl -L -C - -o "$1" "$BASE/$1"
  fi
}

fetch images.tar.gz
fetch annotations.tar.gz

[ -d images ]      || { echo "[untar] images";      tar xzf images.tar.gz; }
[ -d annotations ] || { echo "[untar] annotations"; tar xzf annotations.tar.gz; }

# Some mirrors nest the folders one level deeper; flatten if so.
[ -d images/images ]           && mv images/images/* images/           && rmdir images/images
[ -d annotations/annotations ] && mv annotations/annotations/* annotations/ && rmdir annotations/annotations

echo
echo "images:      $(ls images/*.jpg 2>/dev/null | wc -l | tr -d ' ')  (expected 7390)"
echo "annotations: $(ls annotations/ | tr '\n' ' ')"
echo
echo "Done. Dataset is at: $DEST"
echo "Now run:  cd part1 && python3 pets_pipeline.py"

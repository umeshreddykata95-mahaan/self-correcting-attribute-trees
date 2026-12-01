#!/usr/bin/env bash
# One command: verify the package, install what is missing, fetch the dataset,
# and run the whole Part 1 pipeline. Works on Colab, Linux and macOS.
#
#     bash run_all.sh
#
# Already have the dataset?   PETS_DATA=/path/to/oxford_pets bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

step () { echo; echo "=================================================================="; echo "  $1"; echo "=================================================================="; }

step "1/4  Verifying the package (no dataset or GPU needed)"
"$PY" verify.py

step "2/4  Installing missing Python packages"
need=""
has () { "$PY" -c "import $1" >/dev/null 2>&1; }
has torch        || need="$need torch torchvision"
has numpy        || need="$need numpy"
has pandas       || need="$need pandas"
has sklearn      || need="$need scikit-learn"
has scipy        || need="$need scipy"
has PIL          || need="$need pillow"
has transformers || need="$need transformers"
has open_clip    || need="$need open_clip_torch ftfy regex"
if [ -n "$need" ]; then
  echo "installing:$need"
  "$PY" -m pip install -q $need
else
  echo "everything already installed"
fi
"$PY" - <<'PYEOF'
import torch
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"torch {torch.__version__}  |  running on: {dev}")
if dev == "cpu":
    print("NOTE: no GPU found. It will still run, only slower (CPU: roughly 30-60 min).")
    print("      On Colab: Runtime -> Change runtime type -> T4 GPU, then run again.")
PYEOF

step "3/4  Oxford-IIIT Pet dataset"
DATA="${PETS_DATA:-$PWD/part1/data/oxford_pets}"
if [ -f "$DATA/annotations/trainval.txt" ] && [ -d "$DATA/images" ]; then
  echo "found at $DATA"
else
  bash get_dataset.sh
fi

step "4/4  Running the Part 1 pipeline"
cd part1
PETS_DATA="$DATA" "$PY" pets_pipeline.py 2>&1 | tee ../part1_output.log

echo
echo "Finished. Full output saved to part1_output.log"

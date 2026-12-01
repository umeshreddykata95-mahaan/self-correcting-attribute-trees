#!/usr/bin/env bash
# Part 2: clone TAP, apply my changes, and train on one of the two trees.
#
#     bash run_part2.sh              # cleaned tree (367) -- the proposed method
#     TREE=original bash run_part2.sh   # TAP's tree (651) -- the baseline
#
# One run is 60 epochs and takes roughly 1.5 h on an Apple M2 and under an hour
# on a T4. Reproducing the full head-to-head means running it twice.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
TREE="${TREE:-cleaned}"
WORK="${WORK:-$HERE/part2/TAP}"

step () { echo; echo "=================================================================="; echo "  $1"; echo "=================================================================="; }

case "$TREE" in
  cleaned)  TREE_FILE=descriptions_bag_cleaned_367.json;  OUT=pets_run ;;
  original) TREE_FILE=descriptions_bag_original_651.json; OUT=pets_run_651 ;;
  *) echo "TREE must be 'cleaned' or 'original'"; exit 1 ;;
esac

step "1/5  Cloning TAP at the exact upstream commit"
if [ -d "$WORK/.git" ]; then
  echo "already cloned at $WORK"
else
  git clone -q https://github.com/HHenryD/TAP.git "$WORK"
  git -C "$WORK" checkout -q ef70c4c
  echo "cloned and pinned to ef70c4c"
fi

step "2/5  Dassl.pytorch, with the patches current PyTorch needs"
if [ -d "$WORK/Dassl.pytorch" ]; then
  echo "already present"
else
  git clone -q https://github.com/KaiyangZhou/Dassl.pytorch.git "$WORK/Dassl.pytorch"
fi
"$PY" - "$WORK/Dassl.pytorch" <<'PYEOF'
import re, sys, pathlib
root = pathlib.Path(sys.argv[1])

# (a) TensorBoard is optional -- substitute a no-op writer if it is absent.
p = root / "dassl/engine/trainer.py"
t = p.read_text()
if "except ImportError:  # patched" not in t:
    t = t.replace(
        "from torch.utils.tensorboard import SummaryWriter",
        "try:\n"
        "    from torch.utils.tensorboard import SummaryWriter\n"
        "except ImportError:  # patched: TensorBoard not installed\n"
        "    class SummaryWriter:\n"
        "        def __init__(self, *a, **k): pass\n"
        "        def add_scalar(self, *a, **k): pass\n"
        "        def close(self, *a, **k): pass", 1)
    p.write_text(t); print("patched trainer.py (TensorBoard optional)")
else:
    print("trainer.py already patched")

# (b) `verbose` was removed from _LRScheduler in newer PyTorch.
p = root / "dassl/optim/lr_scheduler.py"
t = p.read_text()
n = t.count("verbose")
if n:
    t = re.sub(r",\s*verbose\s*=\s*[A-Za-z0-9_\.]+", "", t)
    t = re.sub(r"\bverbose\s*=\s*[A-Za-z0-9_\.]+\s*,\s*", "", t)
    # also the bare positional `verbose` passed on to super().__init__(...)
    t = re.sub(r",\s*verbose\s*(?=[,)])", "", t)
    p.write_text(t); print(f"patched lr_scheduler.py (removed {n} 'verbose' reference(s))")
else:
    print("lr_scheduler.py already patched")

# (c) torch.load now defaults to weights_only=True.
p = root / "dassl/utils/torchtools.py"
t = p.read_text()
if "weights_only=False" not in t:
    t = t.replace("torch.load(fpath, map_location=map_location)",
                  "torch.load(fpath, map_location=map_location, weights_only=False)")
    p.write_text(t); print("patched torchtools.py (weights_only=False)")
else:
    print("torchtools.py already patched")

# (d) Dassl imports the WILDS datasets unconditionally. They are unrelated to
# Oxford-IIIT Pet, and the `wilds` package is a heavy dependency, so make the
# import optional rather than installing it.
p = root / "dassl/data/datasets/dg/__init__.py"
t = p.read_text()
if "except ImportError:  # patched" not in t:
    t = t.replace("from .wilds import *",
                  "try:\n    from .wilds import *\n"
                  "except ImportError:  # patched -- wilds not installed\n    pass")
    p.write_text(t); print("patched dg/__init__.py (wilds import optional)")
else:
    print("dg/__init__.py already patched")
PYEOF
# Dassl's setup.py does not build on Python 3.12+ (distutils was removed), and
# it does not need to: it is pure Python, so putting it on PYTHONPATH is enough.
# No pip install is attempted: on Python 3.12+ it fails, and it buys nothing.
export PYTHONPATH="$WORK/Dassl.pytorch:${PYTHONPATH:-}"
echo "Dassl on PYTHONPATH (no install needed -- pure Python)"

# Dependencies TAP and Dassl import at runtime. Installed individually rather
# than from Dassl's requirements.txt, which pins versions that conflict with
# current torch.
"$PY" -m pip install -q yacs gdown tabulate einops ftfy regex tqdm wilds 2>/dev/null || true
"$PY" - <<'PYCHECK'
import importlib
missing = [m for m in ("yacs", "gdown", "tabulate", "einops", "ftfy", "regex",
                       "dassl", "torch", "torchvision")
           if importlib.util.find_spec(m) is None]
print("imports missing:", missing if missing else "none")
PYCHECK

step "3/5  Applying my two commits to TAP"
cp "$HERE/part2/TAP.py" "$WORK/trainers/TAP.py"
cp "$HERE/part2/trees/$TREE_FILE" "$WORK/descriptions/OxfordPets/descriptions_bag.json"
echo "trainers/TAP.py        <- part2/TAP.py  (gradient checkpointing + TAP_DEVICE)"
echo "descriptions_bag.json  <- $TREE_FILE"
"$PY" - "$WORK/descriptions/OxfordPets/descriptions_bag.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"tree in place: {len(d)} classes, "
      f"{sum(len(v) for c in d.values() for v in c.values())} descriptions")
PYEOF

step "4/5  Dataset"
DATA="${PETS_DATA:-$HERE/part1/data/oxford_pets}"
if [ ! -f "$DATA/annotations/trainval.txt" ]; then
  echo "Oxford-IIIT Pet not found -- fetching it"
  bash "$HERE/get_dataset.sh"
  DATA="$HERE/part1/data/oxford_pets"
fi
mkdir -p "$WORK/data"
[ -e "$WORK/data/oxford_pets" ] || ln -s "$DATA" "$WORK/data/oxford_pets"

SPLIT="$WORK/data/oxford_pets/split_zhou_OxfordPets.json"
if [ ! -f "$SPLIT" ]; then
  if [ -f "$HERE/part2/split_zhou_OxfordPets.json" ]; then
    cp "$HERE/part2/split_zhou_OxfordPets.json" "$SPLIT"
    echo "split file copied from part2/"
  else
    cat <<MSG

------------------------------------------------------------------
  Missing: split_zhou_OxfordPets.json
------------------------------------------------------------------
TAP uses CoOp's published train/val/test split, which is not part of
the TAP repository and not part of the Oxford-IIIT Pet download.

Put a copy at either of these paths and run this script again:

    $SPLIT
    $HERE/part2/split_zhou_OxfordPets.json

It is linked from CoOp's DATASETS.md (Oxford Pets section):
    https://github.com/KaiyangZhou/CoOp/blob/main/DATASETS.md
------------------------------------------------------------------
MSG
    exit 1
  fi
fi
echo "dataset ready at $WORK/data/oxford_pets"

step "5/5  Training ($TREE tree, 60 epochs) -- this is the long part"
cd "$WORK"
export PYTHONPATH="$WORK/Dassl.pytorch:${PYTHONPATH:-}"
"$PY" train.py --root "$WORK/data" --seed 1 --trainer TAP \
  --dataset-config-file configs/datasets/oxford_pets.yaml \
  --config-file configs/trainers/TAP/TAP.yaml \
  --output-dir "output/$OUT" \
  OPTIM.VISION_MAX_EPOCH 50 OPTIM.TEXT_MAX_EPOCH 10 OPTIM.NAME adamw \
  OPTIM.VISION_LR 0.004 OPTIM.TEXT_LR 0.004 \
  DATASET.NUM_SHOTS 16 DATASET.SUBSAMPLE_CLASSES base \
  DATALOADER.TRAIN_X.BATCH_SIZE 32 \
  MODEL.TAP.U3 1.5 MODEL.TAP.MAX_LEN_QUANTILE 1.0 \
  2>&1 | tee "$HERE/part2_${TREE}_train.log"

echo
echo "Per-class evaluation"
"$PY" train.py --root "$WORK/data" --seed 1 --trainer TAP \
  --dataset-config-file configs/datasets/oxford_pets.yaml \
  --config-file configs/trainers/TAP/TAP.yaml \
  --output-dir "output/eval_$OUT" --model-dir "output/$OUT" \
  --load-epoch 60 --eval-only \
  OPTIM.VISION_MAX_EPOCH 50 OPTIM.TEXT_MAX_EPOCH 10 OPTIM.NAME adamw \
  OPTIM.VISION_LR 0.004 OPTIM.TEXT_LR 0.004 \
  DATASET.NUM_SHOTS 16 DATASET.SUBSAMPLE_CLASSES base \
  DATALOADER.TRAIN_X.BATCH_SIZE 32 \
  MODEL.TAP.U3 1.5 MODEL.TAP.MAX_LEN_QUANTILE 1.0 \
  TEST.PER_CLASS_RESULT True \
  2>&1 | tee "$HERE/part2_${TREE}_eval.log"

echo
echo "Done. Compare against part2/logs/train_${TREE}_*.log"
echo "Expected: cleaned 95.7% (1,801/1,881)   original 95.9% (1,803/1,881)"

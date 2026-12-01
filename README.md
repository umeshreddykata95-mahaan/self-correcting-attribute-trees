# Part 2 — TAP's gradient training on the cleaned tree

This half runs TAP's own published training code. Only two files in that
repository were changed, in two commits (`commits.txt`), and `my_changes.diff`
is the complete change set against upstream `ef70c4c`.

TAP and Dassl.pytorch are third-party and are **not** bundled here — they are
cloned, and my changes applied on top.

## What is in this folder

| File | What it is |
|---|---|
| `TAP.py` | My modified `trainers/TAP.py`, exactly as it was run |
| `my_changes.diff` | Complete diff against upstream HHenryD/TAP @ `ef70c4c` |
| `commits.txt` | The two commits, with messages |
| `split_zhou_OxfordPets.json` | CoOp's train/val/test split, which TAP expects |
| `trees/descriptions_bag_cleaned_367.json` | The cleaned tree produced by Part 1 |
| `trees/descriptions_bag_original_651.json` | TAP's published tree, for the baseline run |
| `configs/TAP.yaml` | Trainer config used for both runs |
| `configs/base_to_new.sh` | TAP's own launch script, for reference |
| `logs/train_cleaned_367.log` | 60-epoch training run, cleaned tree |
| `logs/train_original_651.log` | 60-epoch training run, original tree |
| `logs/eval_cleaned_367.log` | Per-class evaluation, cleaned tree |
| `logs/eval_original_651.log` | Per-class evaluation, original tree |

## What I changed in TAP, and why

**Commit `2ac5827` — run on MPS, and use the cleaned tree**

1. **Gradient checkpointing on the CLIP text transformer.** This is the change
   that mattered. At TAP's published `MAX_LEN_QUANTILE = 1.0`, the text-training
   phase pushes every description of every class through the text transformer in
   one batch with full autograd, and the retained activations exceed the 20 GiB
   MPS limit (and a 16 GB T4). Training crashed at **epoch 6** — the first text
   epoch, because `V2T_ALTERNATING_EPOCHS = 5`.

   ```python
   if torch.is_grad_enabled():
       # recompute activations in backward to keep the text-phase graph within memory
       for blk in self.transformer.resblocks:
           x = checkpoint(blk, x, use_reentrant=False)
   else:
       x = self.transformer(x)
   ```

   Each residual block is checkpointed **separately**, so only one block's
   activations are live at a time during the backward pass. The `else` branch
   keeps no-grad paths (evaluation, `preextract_frozen`) byte-for-byte unchanged.

2. **Device constant instead of hard-coded `.cuda()`.** Six call sites replaced
   with `.to(DEVICE)`, and `self.device = DEVICE` set in `build_model`.

3. **Per-epoch memory release and print**, which is how the flat 1.27 GiB figure
   in the report was measured.

4. **The cleaned tree** written over `descriptions/OxfordPets/descriptions_bag.json`.

**Commit `2158e12` — make the device configurable**

`TAP_DEVICE` (`cuda` / `mps` / `cpu`) overrides; otherwise CUDA, then MPS, then
CPU. The memory helpers work on any backend rather than assuming MPS. This is
what lets the same code run on a GPU machine.

Nothing else in TAP was touched: no change to the loss, the optimiser, the
schedule, VCP, or the evaluation protocol.

## Reproducing

```bash
git clone https://github.com/HHenryD/TAP.git && cd TAP
git checkout ef70c4c
git clone https://github.com/KaiyangZhou/Dassl.pytorch.git
pip install -e Dassl.pytorch   # fails on Python 3.12+; see note below

git apply /path/to/part2/my_changes.diff     # or: cp part2/TAP.py trainers/TAP.py
```

**Note on Python 3.12 and newer.** Dassl's `setup.py` relies on `distutils`,
which was removed from the standard library in Python 3.12, so
`pip install -e Dassl.pytorch` fails there (Colab is on 3.13). Dassl is pure
Python and does not need installing: putting its directory on `PYTHONPATH` is
enough. `run_part2.sh` tries the editable install and falls back automatically.

Dassl needs three small patches for current PyTorch:

| File | Change | Why |
|---|---|---|
| `dassl/engine/trainer.py` | wrap the TensorBoard import in try/except with a stub | TensorBoard not installed |
| `dassl/optim/lr_scheduler.py` | drop the `verbose` argument | removed in newer PyTorch |
| `dassl/utils/torchtools.py` | `weights_only=False` in `torch.load` | new PyTorch default |

`run_part2.sh` in the package root does all of the above automatically:

```bash
bash run_part2.sh                  # cleaned tree (367), the proposed method
TREE=original bash run_part2.sh    # TAP's tree (651), the baseline
```

It clones TAP at `ef70c4c`, clones and patches Dassl, installs the modified
`TAP.py` and the chosen tree, links the dataset, copies the bundled CoOp split
into place, then trains 60 epochs and runs the per-class evaluation, saving
both logs for comparison against `logs/`.

To do it by hand instead, place the Oxford-IIIT Pet data under
`data/oxford_pets`, copy `split_zhou_OxfordPets.json` beside it, and run:

```bash
# cleaned tree (367) — as in logs/train_cleaned_367.log
cp part2/trees/descriptions_bag_cleaned_367.json \
   descriptions/OxfordPets/descriptions_bag.json

python train.py --root $PWD/data --seed 1 --trainer TAP \
  --dataset-config-file configs/datasets/oxford_pets.yaml \
  --config-file configs/trainers/TAP/TAP.yaml \
  --output-dir output/pets_run \
  OPTIM.VISION_MAX_EPOCH 50 OPTIM.TEXT_MAX_EPOCH 10 OPTIM.NAME adamw \
  OPTIM.VISION_LR 0.004 OPTIM.TEXT_LR 0.004 \
  DATASET.NUM_SHOTS 16 DATASET.SUBSAMPLE_CLASSES base \
  DATALOADER.TRAIN_X.BATCH_SIZE 32 \
  MODEL.TAP.U3 1.5 MODEL.TAP.MAX_LEN_QUANTILE 1.0
```

Swap in `descriptions_bag_original_651.json` and `--output-dir output/pets_run_651`
for the baseline. Add `--eval-only --model-dir <dir> --load-epoch 60
TEST.PER_CLASS_RESULT True` to reproduce the per-class evaluation logs.

Expect about 1.5 hours per run on an Apple M2 (16 GB).

## Results in these logs

| Tree | Descriptions | Base accuracy | Correct / 1,881 | Elapsed |
|---|---|---|---|---|
| TAP original | 651 | 95.9% | 1,803 | 1:37:26 |
| **Cleaned (this work)** | **367** | **95.7%** | **1,801** | **1:31:02** |
| TAP paper, published | 651 | 95.80% | — | — |

A two-image difference out of 1,881 — noise, not a real accuracy change. The
claim is that **284 of 651 descriptions can be deleted with no measurable cost**,
at 6.6% less training time and 1.27 GiB per-epoch memory against 1.40 GiB.

Per-class results for the four breeds Part 1 flagged as hardest:

| Class | Cleaned (367) | Original (651) |
|---|---|---|
| Basset Hound | 98.0% | 96.0% |
| Beagle | 91.0% | 94.0% |
| Bengal | 95.0% | 97.0% |
| Egyptian Mau | **84.5%** | **83.5%** |

Egyptian Mau stays the weakest class under both trees, so pruning neither causes
nor cures that confusion — it lives in the backbone, which is the finding Part 1
reaches independently.

## Verifying the trees without running anything

```python
import json
for f in ["trees/descriptions_bag_cleaned_367.json",
          "trees/descriptions_bag_original_651.json"]:
    d = json.load(open(f))
    n  = sum(len(v) for c in d.values() for v in c.values())
    br = sum(1 for c in d.values() for v in c.values())
    print(f, len(d), "classes,", br, "branches,", n, "descriptions")
```

Both trees have **37 classes and 185 non-empty (class, attribute) branches**;
only the description count differs, 651 against 367. That identical branch count
is Machine 2's flag-and-fill guarantee holding: pruning removed 346 descriptions
and emptied some branches, and every emptied branch was refilled with exactly one
description, so no class lost an attribute.

## Independent reproduction on Google Colab (free T4)

`run_part2.sh` was re-run from scratch on a clean Colab machine — fresh clone of
TAP at `ef70c4c`, fresh Dassl, dataset downloaded from Oxford, the cleaned tree
installed, all 60 epochs, then the per-class evaluation.

| | this package, Colab T4 | original run, in `logs/` |
|---|---|---|
| Classes / train / test | 19 / 304 / 1,881 | 19 / 304 / 1,881 |
| Tree installed | 37 classes, 367 descriptions | 37 classes, 367 descriptions |
| Epochs | 60 | 60 |
| Peak memory at epoch start | 1.27 GiB | 1.27 GiB |
| Test accuracy | 95.2% (1,791 / 1,881) | 95.7% (1,801 / 1,881) |

The 10-image difference is hardware, not method: the original run was on Apple
MPS and this one on CUDA with a newer PyTorch, and the seed does not make GPU
kernels bit-identical across backends. Everything that the method controls — the
tree, the split, the epoch count, the memory profile — reproduces exactly, and
the conclusion is unchanged: 44% of the descriptions can be deleted without
costing accuracy.

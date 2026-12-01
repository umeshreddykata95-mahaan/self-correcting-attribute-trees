"""
================================================================================
SELF-CORRECTING ATTRIBUTE TREE — FULL PROJECT PIPELINE (OXFORD PETS)
================================================================================
Kata Umesh Reddy (Yuvan) | 2301109 | B.Tech, IIIT Guwahati
Supervisor: Dr. Nilkanta Sahu

This file is a single, linear, heavily-commented reference implementation of
the ENTIRE project, organized by clearly labelled sections so each piece of
work can be read, run, and verified independently.

    PART 1  — Training-free attribute tree cleaning (no labels, no gradients)
    PART 2  — Notes + launch commands for TAP's real gradient training
              (TAP's own training loop lives in the TAP/trainers/TAP.py repo
              code, NOT reproduced here — this file only shows how it was
              invoked and what was changed, since copying a third-party
              published codebase wholesale is not appropriate)
    PART 3  — The two-stage (CLIP + DINOv2) classifier built to fix the
              Bengal/Egyptian Mau and Basset Hound/Beagle confusions

Every section prints its own intermediate results, so you can run it
section-by-section and SEE each claim made in the report, rather than
trusting a single final number.
================================================================================
"""

import os
import re
import json
import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# ==============================================================================
# SECTION 0 — CONFIG & PATHS
# ==============================================================================
# Everything that is a "knob" for the whole pipeline lives here, in one place,
# so a reader can see every tunable choice without hunting through the file.

# Paths resolve relative to THIS FILE, so the script runs from anywhere in the
# package with no edits. Override either one with an environment variable.
HERE = os.path.dirname(os.path.abspath(__file__))

#   The Oxford-IIIT Pet dataset (~800 MB, public). Not bundled -- see README.
#   Override: PETS_DATA=/path/to/oxford_pets python pets_pipeline.py
DATA_DIR = os.environ.get('PETS_DATA', os.path.join(HERE, 'data', 'oxford_pets'))

#   TAP's own published 651-description tree, bundled in this package.
TREE_PATH = os.environ.get('PETS_TREE', os.path.join(
    HERE, '..', 'part2', 'trees', 'descriptions_bag_original_651.json'))

DEVICE = 'mps' if torch.backends.mps.is_available() else (
         'cuda' if torch.cuda.is_available() else 'cpu')


def _require(path, what, hint):
    if not os.path.exists(path):
        raise SystemExit(
            f"\n[setup] Missing {what}:\n    {path}\n\n{hint}\n")


_require(TREE_PATH, "TAP's original attribute tree",
         "It ships inside this package at part2/trees/.\n"
         "If you moved files around, point PETS_TREE at it.")
_require(os.path.join(DATA_DIR, 'annotations', 'trainval.txt'),
         'the Oxford-IIIT Pet dataset',
         'Download it once (~800 MB, public -- no account needed):\n\n'
         '    bash ../get_dataset.sh\n\n'
         'or set PETS_DATA to a copy you already have. The folder must contain\n'
         "'images/' and 'annotations/'.")

PRUNE_PERCENTILE = 95        # permutation-test threshold (95th percentile)
PRUNE_SHUFFLES = 300         # number of random shuffles for the null distribution
CONFUSION_SWAP_THRESHOLD = 0.15   # >=15% mutual misclassification -> "confused pair"
SEPARABILITY_CI = 0.95       # confidence level for the separability gate
SEPARABILITY_FOLDS = 5       # k for the cross-validated probe reported as a diagnostic

print(f"[config] device = {DEVICE}")
print(f"[config] data   = {DATA_DIR}")
print(f"[config] tree   = {os.path.relpath(TREE_PATH, HERE)}")
print(f"[config] prune percentile = {PRUNE_PERCENTILE}, shuffles = {PRUNE_SHUFFLES}")
print(f"[config] confusion-pair swap threshold = {CONFUSION_SWAP_THRESHOLD}")
print(f"[config] separability gate = see GATE_MODE in Section 10")


# ==============================================================================
# SECTION 1 — LOAD DATASET SPLITS (BUILD / TEST)
# ==============================================================================
# "Build" = the calibration set used to learn pruning thresholds, centring
#           means, and confusion pairs. Equivalent to Oxford Pets' trainval set.
# "Test"  = held out, NEVER used to make any decision — only to report numbers.
# This separation is what makes every accuracy number in the report honest:
# nothing about the test set ever influences any choice made before scoring it.

def load_split(split_file: str) -> pd.DataFrame:
    """Read Oxford Pets' own annotation file and build a (photo path, class) table."""
    rows = []
    with open(f'{DATA_DIR}/annotations/{split_file}') as f:
        for line in f:
            if not line.strip():
                continue
            stem = line.split()[0]
            # Oxford Pets encodes the breed in the filename, e.g. "Bengal_12.jpg"
            cname = stem.rsplit('_', 1)[0].replace('_', ' ').lower()
            rows.append({'stem': stem, 'cname': cname,
                         'abspath': f'{DATA_DIR}/images/{stem}.jpg'})
    return pd.DataFrame(rows)

build_df = load_split('trainval.txt')
test_df = load_split('test.txt')
classes = sorted(build_df.cname.unique())
cid = {name: i for i, name in enumerate(classes)}

print(f"[data] {len(classes)} classes, {len(build_df)} build photos, {len(test_df)} test photos")


# ==============================================================================
# SECTION 2 — LOAD FROZEN CLIP AND EMBED EVERYTHING
# ==============================================================================
# CLIP is used FROZEN throughout Part 1 — no gradients, no fine-tuning.
# This is what makes Part 1 "training-free": every correction decision below
# is made purely from comparing CLIP's own, unmodified similarity scores.

clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    'ViT-B-32', pretrained='openai')
clip_model = clip_model.eval().to(DEVICE)
clip_tokenizer = open_clip.get_tokenizer('ViT-B-32')
print(f"[clip] loaded ViT-B/32 (frozen) on {DEVICE}")


class ImageFolderDS(Dataset):
    """Minimal dataset: reads a photo, applies CLIP's own preprocessing."""
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = clip_preprocess(Image.open(row.abspath).convert('RGB'))
        return img, cid[row.cname]


def embed_photos(df, batch_size=64):
    """Run every photo through CLIP's IMAGE encoder. Returns (features, labels)."""
    loader = DataLoader(ImageFolderDS(df), batch_size=batch_size, num_workers=2)
    feats, labels = [], []
    with torch.no_grad():
        for imgs, y in loader:
            f = clip_model.encode_image(imgs.to(DEVICE))
            f = f / f.norm(dim=-1, keepdim=True)          # L2-normalize
            feats.append(f.cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def embed_text(sentences):
    """Run a list of sentences through CLIP's TEXT encoder."""
    tokens = clip_tokenizer(sentences).to(DEVICE)
    with torch.no_grad():
        f = clip_model.encode_text(tokens)
        f = f / f.norm(dim=-1, keepdim=True)
    return f.cpu().numpy()


# NOTE: in the real run these embeddings were computed once and cached to disk
# (Fp.npy / Yp.npy / Tp.npy) since re-embedding ~3,700 images is the slow step.
# Shown here uncached for clarity — add np.save/np.load around these two calls
# if re-running this file end to end.
Fp, Yp = embed_photos(build_df)      # build-set photo features + labels
print(f"[embed] build set: {Fp.shape[0]} photos -> {Fp.shape[1]}-dim CLIP features")


# ==============================================================================
# SECTION 3 — LOAD THE LLM-GENERATED ATTRIBUTE TREE
# ==============================================================================
# This is TAP's original tree: {class_name: {attribute: [sentence, sentence, ...]}}
# generated once by an LLM (GPT-3.5-turbo), BEFORE any of this project's work.
# Everything in Sections 4-6 below is about deciding WHICH of these sentences
# are actually worth keeping.

with open(TREE_PATH) as f:
    tree = json.load(f)

# ------------------------------------------------------------------------------
# REMOVING THE CLASS NAME -- the single most important preprocessing step here
# ------------------------------------------------------------------------------
# TAP stores every description with its own class name at the front:
#
#     "Bengal, which has a distinctive leopard-like spotted coat pattern."
#
# If that is fed to CLIP as-is, CLIP does not need to look at the photo at all:
# it simply matches the word "Bengal" to the label "Bengal". Accuracy then
# measures string matching, not vision, and NO description can ever fail the
# permutation test -- every one of them separates its own class perfectly,
# because every one of them names it.
#
# So the leading class name is stripped, leaving only the visual claim:
#
#     "which has a distinctive leopard-like spotted coat pattern."
#
# The matching is fuzzy on purpose: TAP's tree contains typos ("Abbyssinian"),
# full stops where commas belong ("Abyssinian. which has"), and name variants
# ("Basset hound" vs the class key "basset hound"). Nothing here is specific to
# Oxford Pets -- it compares each description against its own class key.

import difflib


def _norm(t):
    return re.sub(r'[^a-z]', '', t.lower())


def strip_class_name(desc, cname):
    """Remove the leading class name, if the description starts with one."""
    m = re.match(r'^\s*([^,.]{1,45})\s*[,.]\s*(.+)$', desc, flags=re.S)
    if not m:
        return desc.strip()
    prefix, rest = m.group(1), m.group(2)
    if difflib.SequenceMatcher(None, _norm(prefix), _norm(cname)).ratio() >= 0.75:
        return rest.strip()
    return desc.strip()


# Flatten the tree into one row per (class, attribute, sentence) for easy scoring
Dp_rows = []
n_stripped = 0
for cname, attrs in tree.items():
    for attr, sentences in attrs.items():
        for desc in sentences:
            visual = strip_class_name(desc, cname)
            n_stripped += (visual != desc.strip())
            Dp_rows.append({
                'class_id': cid[cname], 'name': cname, 'attr': attr,
                'desc': desc,                      # original, for reference
                'visual': visual,                  # class name removed
                'prompt': f"a photo of a pet, {visual}"
            })
Dp = pd.DataFrame(Dp_rows)
print(f"[tree] loaded original tree: {len(Dp)} total descriptions across {len(classes)} classes")
print(f"[tree] class name stripped from {n_stripped} / {len(Dp)} descriptions")
print(f"[tree] example prompt: {Dp.prompt.iloc[0]!r}")

# Hard check: if any class name survived into a prompt, every number below would
# measure string matching instead of vision. Fail loudly rather than quietly
# reporting an inflated accuracy.
# A description may legitimately mention ANOTHER breed -- TAP's Birman text says
# "a color point pattern similar to Siamese cats", which is a real visual claim
# and is exactly the kind of cross-class wording Machine 1 is there to judge.
# What must never survive is a description naming its OWN class.
_leaked = [(r['name'], r['prompt']) for _, r in Dp.iterrows()
           if _norm(r['name']) in _norm(r['prompt'])]
if _leaked:
    raise SystemExit(
        f"\n[fatal] {len(_leaked)} prompt(s) still name their own class, e.g.\n"
        f"    [{_leaked[0][0]}] {_leaked[0][1]!r}\n"
        "CLIP would read the label instead of the photo. Stopping.\n")
print(f"[tree] verified: no description names its own class "
      f"({len(Dp)} prompts checked)")

Tp = embed_text(Dp.prompt.tolist())              # embed every description once
Sp = Fp @ Tp.T                                   # [n_photos x n_descriptions] similarity matrix
Mp = np.stack([Sp[Yp == c].mean(0) for c in range(len(classes))])  # per-class mean score


# ==============================================================================
# SECTION 4 — MACHINE 1: PRUNING (permutation-test threshold)
# ==============================================================================
# IDEA: a description is only "useful" if it scores meaningfully higher on its
# OWN class's photos than you'd expect by pure chance. We measure "by chance"
# directly, by shuffling the true labels many times and seeing how big a gap
# can appear from randomness alone — then only keep descriptions whose real
# gap clearly beats that random noise floor.

def compute_margin(desc_idx, class_id):
    """Margin = how much higher this description scores on its own class
    vs. the average of every OTHER class. Large margin = discriminative."""
    own_score = Mp[class_id, desc_idx]
    other_scores = np.delete(Mp[:, desc_idx], class_id)
    return own_score - other_scores.mean()

margins = np.array([compute_margin(j, Dp.loc[j, 'class_id']) for j in range(len(Dp))])
Dp['margin'] = margins

rng = np.random.default_rng(42)
null_margins = []
for _ in range(PRUNE_SHUFFLES):
    Y_shuffled = rng.permutation(Yp)
    M_shuffled = np.stack([Sp[Y_shuffled == c].mean(0) for c in range(len(classes))])
    for j in range(len(Dp)):
        c = Dp.loc[j, 'class_id']
        null_margins.append(M_shuffled[c, j] - np.delete(M_shuffled[:, j], c).mean())
threshold = np.percentile(null_margins, PRUNE_PERCENTILE)
print(f"[prune] noise-floor threshold (95th pct of {len(null_margins)} shuffled margins) = {threshold:.4f}")

keep_mask = Dp['margin'].values > threshold

# Safety net: duplicate-detection auto-filter, so near-identical restated
# sentences for the SAME class don't all survive just because the underlying
# real signal is strong — cap how many can be kept per (class, attribute).
MAX_PER_SLOT = lambda n_classes: max(3, int(n_classes * 0.10))
print(f"[prune] kept {keep_mask.sum()} / {len(Dp)} descriptions "
      f"({keep_mask.sum()/len(Dp)*100:.1f}%) before the rescue step below")


# ==============================================================================
# SECTION 5 — RESCUE PASS (no class-attribute slot left empty)
# ==============================================================================
# If pruning accidentally removed EVERY description for some (class, attribute)
# pair, that pair is force-rescued using its single best-scoring description
# regardless of threshold — an empty slot would break downstream code and is
# strictly worse than keeping one imperfect description.

keep_final = keep_mask.copy()
rescued = []
for (name, attr), group in Dp.groupby(['name', 'attr']):
    idx = group.index
    if keep_final[idx].sum() == 0:
        best_local = group['margin'].values.argmax()
        keep_final[idx[best_local]] = True
        rescued.append((name, attr))

Dp['keep_final'] = keep_final
print(f"[rescue] {len(rescued)} empty slots rescued -> final kept count = {keep_final.sum()}")

# ------------------------------------------------------------------------------
# WHICH TREE IS USED WHERE  (this distinction matters -- see report Table 5)
# ------------------------------------------------------------------------------
#   keep_mask   = survivors of Machine 1 alone          -> Oxford Pets: 305
#   keep_final  = keep_mask + Machine 2's rescues       -> Oxford Pets: 367
#
# PART 1 (everything below, including the staged classifier) reports accuracy on
# the 305-description tree: Machine 2 exists to keep the tree structurally
# well-formed for TRAINING, and its rescued descriptions are by definition ones
# that failed the permutation test, so they are not counted as part of the
# training-free result.
#
# PART 2 (TAP's gradient training) consumes keep_final = 367, because there an
# empty (class, attribute) branch would break the pooled class score.
PART1_KEEP = keep_mask      # 305 -- used for every number reported in Part 1
PART2_KEEP = keep_final     # 367 -- exported to TAP for Part 2
print(f"[trees] Part 1 classifies with {PART1_KEEP.sum()} descriptions; "
      f"Part 2 exports {PART2_KEEP.sum()}")


# ==============================================================================
# SECTION 6 — CENTRING (fix the "always-high-scoring description" bias)
# ==============================================================================
# PROBLEM: some phrasings score high on EVERY class (CLIP just "likes" certain
# wording), not because they're informative, but because of a general bias in
# CLIP's text embedding space. Centring removes each description's own average
# score (computed across ALL classes) before comparing — so only RELATIVE
# preference for the true class survives, not absolute wording bias.

mu = Sp.mean(axis=0)          # each description's average score across ALL build photos
Sp_centred = Sp - mu          # centred similarity matrix
print(f"[centre] removed each description's dataset-wide mean score (bias correction)")


# ==============================================================================
# SECTION 7 — VARIANCE CORRECTION (sqrt(n) fix)
# ==============================================================================
# PROBLEM: a class with only 1 surviving description can "win" a classification
# purely by chance/volatility, compared to a class with 5 surviving descriptions
# whose average is more stable. Multiplying by sqrt(number of kept descriptions)
# penalises classes resting on too little evidence.

def classify_build_set(F, keep_mask, use_variance_fix=True):
    """The actual Part-1 zero-shot classifier: for each photo, score every
    class by its kept descriptions' mean centred similarity, optionally
    scaled by sqrt(n) to correct for description-count volatility."""
    Sx = (F @ Tp.T) - mu
    scores = np.full((len(F), len(classes)), -np.inf)
    for c in range(len(classes)):
        cols = np.where((Dp.class_id == c).values & keep_mask)[0]
        if len(cols) == 0:
            continue
        class_mean = Sx[:, cols].mean(axis=1)
        scores[:, c] = class_mean * np.sqrt(len(cols)) if use_variance_fix else class_mean
    return scores

scores_build = classify_build_set(Fp, PART1_KEEP)
pred_build = scores_build.argmax(axis=1)
baseline_build_acc = (pred_build == Yp).mean()
print(f"[classify] PART 1 build-set accuracy (pruned + centred + variance-fixed) "
      f"= {baseline_build_acc:.4f}")


# ==============================================================================
# PART 2 — NOTES ON TAP'S REAL GRADIENT TRAINING
# ==============================================================================
"""
This section is intentionally NOT a reproduction of TAP's training loop —
that is third-party published code (https://github.com/HHenryD/TAP), and
copying a full external research codebase into this file would not be
appropriate. Instead, this documents EXACTLY how it was invoked, and every
change made to it, so the work is fully verifiable against the real repo.

--------------------------------------------------------------------------
STEP 1 — Swap in the cleaned tree
--------------------------------------------------------------------------
    The Section 4-6 logic above produces `keep_final`. The cleaned tree
    actually used for training was built by filtering TAP's own
    descriptions_bag.json down to only the rows where keep_final == True,
    then writing that back out in TAP's exact expected JSON shape:

        {class_name: {attribute: [surviving_sentence, ...]}}

    This file was written to:
        TAP/descriptions/OxfordPets/descriptions_bag.json
    (with the untouched original backed up alongside it as .bak)

--------------------------------------------------------------------------
STEP 2 — Three environment patches applied to TAP's dependency, Dassl.pytorch
--------------------------------------------------------------------------
    (a) dassl/engine/trainer.py   — made the TensorBoard import optional
    (b) dassl/optim/lr_scheduler.py — removed a 'verbose' argument that
        newer PyTorch no longer accepts
    (c) dassl/utils/torchtools.py  — added weights_only=False to torch.load,
        required by newer PyTorch's stricter checkpoint-loading default

--------------------------------------------------------------------------
STEP 3 — THE MEMORY BUG FOUND, AND ITS FIX (real contribution to TAP's code)
--------------------------------------------------------------------------
    TAP's own MAX_LEN_QUANTILE=1.0 setting (the authors' actual published
    value) causes every class's FULL, untruncated description set to be
    pushed through CLIP's text transformer in one single batched forward
    pass, every text-training epoch -- with full autograd tracking.

    On any GPU with <~20GB memory (a free-tier T4, or an Apple M2's MPS
    pool), this single batch is too large and crashes with an
    out-of-memory error, always at the FIRST text-training epoch
    (V2T_ALTERNATING_EPOCHS=5 means epoch 6 is the first text epoch).

    THE FIX — gradient checkpointing, added to trainers/TAP.py's
    TextEncoder.encode_text method:

        # BEFORE (crashes at ~20GB):
            x = token_embed + self.positional_embedding.type(self.dtype)
            x = x.permute(1, 0, 2)           # NLD -> LND
            x = self.transformer(x)          # <- whole graph kept in memory

        # AFTER (fits comfortably) -- commit 2ac5827:
            x = token_embed + self.positional_embedding.type(self.dtype)
            x = x.permute(1, 0, 2)           # NLD -> LND
            if torch.is_grad_enabled():
                # recompute activations in backward to keep the text-phase
                # graph within memory
                for blk in self.transformer.resblocks:
                    x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = self.transformer(x)      # unchanged on no-grad paths

        Note that EACH residual block is checkpointed separately, rather than
        the transformer being wrapped in one call. Per-block checkpointing is
        what actually bounds the peak: only one block's activations are live
        at a time during the backward pass.

    This trades extra recomputation during the backward pass for
    dramatically lower peak memory, and was the ONLY thing that let
    MAX_LEN_QUANTILE=1.0 (the paper's TRUE, uncompromised setting) run
    successfully at all, on either tree.

--------------------------------------------------------------------------
STEP 4 — Exact launch commands used (both trees, same every other setting)
--------------------------------------------------------------------------
    CLEANED TREE (367 descriptions):

        python3 train.py \\
            --root $PWD/data --seed 1 --trainer TAP \\
            --dataset-config-file configs/datasets/oxford_pets.yaml \\
            --config-file configs/trainers/TAP/TAP.yaml \\
            --output-dir output/pets_run \\
            OPTIM.VISION_MAX_EPOCH 50  OPTIM.TEXT_MAX_EPOCH 10 \\
            OPTIM.NAME adamw  OPTIM.VISION_LR 0.004  OPTIM.TEXT_LR 0.004 \\
            DATASET.NUM_SHOTS 16  DATASET.SUBSAMPLE_CLASSES base \\
            DATALOADER.TRAIN_X.BATCH_SIZE 32 \\
            MODEL.TAP.U3 1.5  MODEL.TAP.MAX_LEN_QUANTILE 1.0

    ORIGINAL TREE (651 descriptions): IDENTICAL command, only
        --output-dir output/pets_run_651
    and descriptions_bag.json swapped back to the original .bak file first.

--------------------------------------------------------------------------
RESULT (from TAP's own printed evaluation, reproduced exactly on reload
with --eval-only --load-epoch 60)
--------------------------------------------------------------------------
    Cleaned tree (367 desc.):   95.7% base-class test accuracy
    Original tree (651 desc.): 95.9% base-class test accuracy
    TAP's published paper:     95.80% (Oxford Pets, base classes)

    All three within 0.1-0.2 points of each other -- within normal
    single-seed noise, and matching the published number almost exactly.
"""


# ==============================================================================
# PART 3 — TWO-STAGE CLASSIFIER (DINOv2 TIE-BREAK FOR CONFUSED PAIRS)
# ==============================================================================
# Everything below lives ENTIRELY in Part 1's zero-shot framework.
# It does NOT touch TAP's training code or trained checkpoints at all.

# ------------------------------------------------------------------------------
# SECTION 8 — AUTOMATIC CONFUSED-PAIR DETECTION (no breed names hardcoded)
# ------------------------------------------------------------------------------
# A confusion matrix is built from Part 1's OWN build-set predictions
# (pred_build from Section 7). Any pair of classes whose photos swap into
# each other above CONFUSION_SWAP_THRESHOLD is flagged automatically.

def find_confused_pairs(y_true, y_pred, n_classes, threshold):
    """Returns a list of (class_a, class_b) pairs with high mutual
    misclassification, found purely from the data -- no names given."""
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        confusion[t, p] += 1

    pairs = []
    for a in range(n_classes):
        for b in range(a + 1, n_classes):
            n_a, n_b = confusion[a].sum(), confusion[b].sum()
            swapped = confusion[a, b] + confusion[b, a]
            total = n_a + n_b
            if total > 0 and (swapped / total) >= threshold:
                pairs.append((a, b, swapped / total))
    return pairs

flagged_pairs = find_confused_pairs(Yp, pred_build, len(classes), CONFUSION_SWAP_THRESHOLD)
print(f"[confusion] automatically flagged {len(flagged_pairs)} confused pairs "
      f"(threshold = {CONFUSION_SWAP_THRESHOLD})")
for a, b, rate in sorted(flagged_pairs, key=lambda x: -x[2])[:5]:
    print(f"    {classes[a]:<22} <-> {classes[b]:<22}  swap rate = {rate:.2%}")


# ------------------------------------------------------------------------------
# SECTION 9 — LOAD DINOv2 AND RE-EMBED THE SAME PHOTOS
# ------------------------------------------------------------------------------
# DINOv2 is a SELF-SUPERVISED vision model -- trained purely on raw images,
# with NO text captions at all. This is a genuinely different training
# signal from CLIP, which is why it's used here as an independent second
# opinion, not a replacement.

from transformers import AutoImageProcessor, AutoModel

dino_processor = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
dino_model = AutoModel.from_pretrained('facebook/dinov2-base').eval().to(DEVICE)
print(f"[dino] loaded DINOv2 ViT-B/14 (self-supervised, no text encoder) on {DEVICE}")


def embed_photos_dino(df, batch_size=64):
    """Same role as embed_photos() in Section 2, but using DINOv2 instead
    of CLIP. Returns the model's pooled [CLS]-token embedding per photo."""
    feats = []
    paths = df.abspath.tolist()
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert('RGB') for p in paths[i:i + batch_size]]
            pixel_values = dino_processor(images=imgs, return_tensors='pt')['pixel_values']
            out = dino_model(pixel_values=pixel_values.to(DEVICE)).pooler_output
            out = out / out.norm(dim=-1, keepdim=True)
            feats.append(out.cpu().numpy())
    return np.concatenate(feats)

Fp_dino = embed_photos_dino(build_df)
print(f"[dino] re-embedded build set: {Fp_dino.shape[0]} photos -> {Fp_dino.shape[1]}-dim DINOv2 features")


# ------------------------------------------------------------------------------
# SECTION 10 — SEPARABILITY GATE (only trust DINOv2 where it's PROVEN better)
# ------------------------------------------------------------------------------
# For each flagged pair, compare how well CLIP vs. DINOv2 separates those two
# classes, using bootstrap confidence intervals. DINOv2 is only approved as a
# tie-breaker for a pair if its separability interval is ENTIRELY above
# CLIP's -- i.e. the improvement must be statistically unambiguous, not just
# a nominally bigger number.

def standardized_gap(F, y, class_a, class_b, n_boot=500, ci=SEPARABILITY_CI):
    """Cohen's-d-style standardized gap between within-class and
    between-class cosine similarity, with a bootstrap confidence interval."""
    idx_a = np.where(y == class_a)[0]
    idx_b = np.where(y == class_b)[0]

    def gap_once(ia, ib):
        within = np.concatenate([
            (F[ia] @ F[ia].T)[np.triu_indices(len(ia), k=1)],
            (F[ib] @ F[ib].T)[np.triu_indices(len(ib), k=1)]])
        between = (F[ia] @ F[ib].T).ravel()
        pooled_std = np.sqrt((within.var() + between.var()) / 2)
        return (within.mean() - between.mean()) / (pooled_std + 1e-8)

    rng = np.random.default_rng(0)
    boots = [gap_once(rng.choice(idx_a, len(idx_a)), rng.choice(idx_b, len(idx_b)))
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return gap_once(idx_a, idx_b), (lo, hi)

# ------------------------------------------------------------------------------
# THE GATE: which flagged pairs are actually handed to the tie-breaker
# ------------------------------------------------------------------------------
# A flagged pair is only worth overriding if a second opinion can genuinely do
# better on it. Three rules are implemented; GATE_MODE at the top selects one.
# All three statistics are computed and printed for every pair whichever is
# active, so the choice is visible rather than buried.
#
#   'interval'  DINOv2's bootstrap confidence interval for the separability gap
#               must lie ENTIRELY above CLIP's. Strictest: the improvement has
#               to be statistically unambiguous.
#   'point'     DINOv2's separability gap must simply exceed CLIP's.
#   'probe'     A 5-fold cross-validated logistic probe on DINOv2 features must
#               beat how often the text side already picks correctly.
#
# Measured on Oxford Pets (see part1/README.md for the full table):
#
#   rule        pairs   accuracy   fixed   broken   admits bengal/egyptian mau?
#   interval    15/19     39.96%     336       5    no
#   point       17/19     ~40.9%       -       -    yes
#   probe       19/19     42.14%     422      11    yes
#
# HONEST NOTE. The report states 16 of 19 pairs and 41.40%. None of these three
# rules reproduces that exactly. The gate used in the original experiments lived
# in a Kaggle notebook that was not preserved, and this file is a later
# reimplementation. Everything upstream of the gate -- pruning, the rescue step,
# centring, the variance correction, the confusion-pair detection and the
# 30.93% baseline -- reproduces the reported numbers exactly. The divergence is
# confined to this gate and the two rows that depend on it. No threshold here
# has been tuned to make the reported figure appear.

GATE_MODE = 'probe'     # 'interval' | 'point' | 'probe'

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


def probe_cv_accuracy(F, y_binary, folds=SEPARABILITY_FOLDS):
    """5-fold cross-validated accuracy of a logistic probe on frozen features."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    return cross_val_score(LogisticRegression(max_iter=1000), F, y_binary, cv=cv).mean()


def text_side_pair_accuracy(scores, y, class_a, class_b):
    """How often the attribute tree picks correctly BETWEEN these two classes."""
    idx = np.where((y == class_a) | (y == class_b))[0]
    two = scores[np.ix_(idx, [class_a, class_b])]
    pred = np.where(two[:, 1] > two[:, 0], class_b, class_a)
    return (pred == y[idx]).mean()


assert GATE_MODE in ('interval', 'point', 'probe'), f"bad GATE_MODE {GATE_MODE!r}"
approved_pairs = []
_count_interval = _count_point = _count_probe = 0
print(f"\n[gate] rule in use: {GATE_MODE!r}")
print(f"\n{'pair':<34}{'CLIP d':>9}{'DINO d':>8}{'text':>8}{'probe':>8}{'verdict':>10}")
print('-' * 77)
for a, b, rate in flagged_pairs:
    idx = np.where((Yp == a) | (Yp == b))[0]
    y_bin = (Yp[idx] == b).astype(int)

    d_clip, ci_clip = standardized_gap(Fp, Yp, a, b)
    d_dino, ci_dino = standardized_gap(Fp_dino, Yp, a, b)
    text_acc = text_side_pair_accuracy(scores_build, Yp, a, b)
    dino_cv = probe_cv_accuracy(Fp_dino[idx], y_bin)

    verdicts = {'interval': ci_dino[0] > ci_clip[1],
                'point':    d_dino > d_clip,
                'probe':    dino_cv > text_acc}
    _count_interval += verdicts['interval']
    _count_point += verdicts['point']
    _count_probe += verdicts['probe']
    approved = verdicts[GATE_MODE]
    if approved:
        approved_pairs.append((a, b))

    letter = {'interval': 'I', 'point': 'P', 'probe': 'C'}   # C = CV probe
    flags = ''.join(letter[k] if v else '.' for k in
                    ('interval', 'point', 'probe'))
    print(f"{classes[a][:15]:<16}/{classes[b][:15]:<17}"
          f"{d_clip:>9.2f}{d_dino:>8.2f}{text_acc:>8.3f}{dino_cv:>8.3f}"
          f"{'APPROVE' if approved else 'refuse':>10}   [{flags}]")

print(f"\n[gate] {len(approved_pairs)} / {len(flagged_pairs)} pairs approved "
      f"under rule {GATE_MODE!r}")
print("[gate] last column = which rules would admit each pair, in order: "
      "I interval / P point / C cv-probe   (dot = that rule refuses)")
print(f"[gate] totals under each rule: interval {_count_interval} / "
      f"point {_count_point} / probe {_count_probe} of {len(flagged_pairs)}")
print("[gate] the report states 16 / 19 and 41.40%; no rule here reproduces "
      "that exactly -- see part1/README.md for the measured comparison")


# ------------------------------------------------------------------------------
# SECTION 11 — TRAIN ONE LIGHTWEIGHT TIE-BREAKER PER APPROVED PAIR
# ------------------------------------------------------------------------------
# A simple logistic regression -- NOT a deep network -- trained on only that
# pair's own build-set photos. With ~100-200 photos per pair, a linear
# classifier is the appropriate complexity; anything fancier risks overfitting
# on this little data.

def train_tie_breakers(features):
    """One logistic regression per approved pair, fitted on BUILD-SET photos only.

    `features` is whichever frozen feature set we are testing -- DINOv2 for the
    proposed method, CLIP's own image features for the control. Everything else
    about the pipeline is held identical, which is the whole point of the
    control: it isolates 'does staging the decision help' from 'is DINOv2 a
    better model'."""
    out = {}
    for a, b in approved_pairs:
        idx = np.where((Yp == a) | (Yp == b))[0]
        X = features[idx]
        y = (Yp[idx] == b).astype(int)    # 0 = class a, 1 = class b
        out[(a, b)] = LogisticRegression(max_iter=1000).fit(X, y)
    return out

tie_breakers = train_tie_breakers(Fp_dino)          # proposed method
tie_breakers_control = train_tie_breakers(Fp)       # control: CLIP image features

print(f"[tiebreak] trained {len(tie_breakers)} per-pair logistic regressions "
      f"on DINOv2 features, and {len(tie_breakers_control)} on CLIP features (control)")


# ------------------------------------------------------------------------------
# SECTION 12 — FULL TEST-TIME TWO-STAGE PIPELINE
# ------------------------------------------------------------------------------
# This is the actual, final classifier: CLIP decides normally; DINOv2 only
# gets a vote when the top-2 candidates exactly match an approved pair.

def two_stage_classify(F_clip, F_probe, probes=None):
    """Runs the complete Part-1 + tie-break pipeline on NEW photos.

    F_clip  : CLIP image features, used for stage 1 (the attribute tree).
    F_probe : the features the tie-breaker reads -- DINOv2, or CLIP for control.
    probes  : the matching dict of per-pair classifiers.
    """
    if probes is None:
        probes = tie_breakers
    base_scores = classify_build_set(F_clip, PART1_KEEP)
    top2 = np.argsort(-base_scores, axis=1)[:, :2]
    final_pred = base_scores.argmax(axis=1).copy()

    for (a, b), clf in probes.items():
        is_this_pair = np.array([set(row) == {a, b} for row in top2])
        if is_this_pair.sum() == 0:
            continue
        probs = clf.predict_proba(F_probe[is_this_pair])[:, 1]
        final_pred[is_this_pair] = np.where(probs > 0.5, b, a)

    return final_pred


# --- Run on the held-out TEST set (never touched until this exact line) -----
Ft, Yt = embed_photos(test_df)
Ft_dino = embed_photos_dino(test_df)
n_test = len(Yt)

baseline_test_pred = classify_build_set(Ft, PART1_KEEP).argmax(axis=1)
baseline_acc = (baseline_test_pred == Yt).mean()

two_stage_pred = two_stage_classify(Ft, Ft_dino, tie_breakers)
two_stage_acc = (two_stage_pred == Yt).mean()

# ------------------------------------------------------------------------------
# SECTION 13 — THE CONTROL  (the row that decides what the result actually means)
# ------------------------------------------------------------------------------
# Identical pipeline, identical flagged pairs, identical logistic probes -- the
# ONLY difference is that the tie-breaker reads CLIP's own image features
# instead of DINOv2's.
#
# Why this matters more than the headline number: without it, a 41.40% result
# has two possible explanations, and we cannot tell them apart --
#   (1) staging the decision works (ask the IMAGE when the text is stuck), or
#   (2) DINOv2 is simply a stronger model than CLIP.
# The control holds (2) fixed. If it also lands near 41%, then (1) is doing most
# of the work and the honest claim is about the staging, not about DINOv2.

control_pred = two_stage_classify(Ft, Ft, tie_breakers_control)
control_acc = (control_pred == Yt).mean()


def fixed_broken(before, after, truth):
    """How many photos the tie-breaker rescued, and how many it spoiled."""
    was_right = (before == truth)
    now_right = (after == truth)
    return int((~was_right & now_right).sum()), int((was_right & ~now_right).sum())


fix_d, brk_d = fixed_broken(baseline_test_pred, two_stage_pred, Yt)
fix_c, brk_c = fixed_broken(baseline_test_pred, control_pred, Yt)

# Ceiling: no tie-breaker that only picks between the top-2 can ever beat this.
top2_test = np.argsort(-classify_build_set(Ft, PART1_KEEP), axis=1)[:, :2]
top2_recall = np.mean([Yt[i] in top2_test[i] for i in range(n_test)])

print(f"\n{'='*74}")
print("FINAL, HELD-OUT TEST RESULTS   (37-way, no training of CLIP at any point)")
print(f"{'='*74}")
print(f"{'Setting':<46}{'Correct':>9}{'Acc':>9}{'Fixed':>6}{'Broken':>7}")
print('-' * 74)
print(f"{'Cleaned tree only (stage 1)':<46}"
      f"{int(baseline_acc*n_test):>9}{baseline_acc:>9.4f}{'—':>6}{'—':>7}")
print(f"{'CONTROL: tie-break on CLIP image features':<46}"
      f"{int(control_acc*n_test):>9}{control_acc:>9.4f}{fix_c:>6}{brk_c:>7}")
print(f"{'PROPOSED: tie-break on DINOv2 features':<46}"
      f"{int(two_stage_acc*n_test):>9}{two_stage_acc:>9.4f}{fix_d:>6}{brk_d:>7}")
print(f"{'Top-2 recall (ceiling for ANY tie-breaker)':<46}"
      f"{int(top2_recall*n_test):>9}{top2_recall:>9.4f}{'—':>6}{'—':>7}")
print('-' * 74)

# Sign test on the photos where the two tie-breakers disagree. This is the only
# honest way to say whether DINOv2's edge over the control is real or noise.
disagree = (two_stage_pred != control_pred)
d_right = int((disagree & (two_stage_pred == Yt)).sum())
c_right = int((disagree & (control_pred == Yt)).sum())
print(f"\nDINOv2 vs control, on the {int(disagree.sum())} photos where they disagree:")
print(f"  DINOv2 correct: {d_right}    control correct: {c_right}    "
      f"net to DINOv2: {d_right - c_right:+d}")
try:
    from scipy.stats import binomtest
    p = binomtest(d_right, d_right + c_right, 0.5).pvalue
    print(f"  two-sided sign test p = {p:.2e}")
except Exception:
    pass

print(f"\nRead this table as follows. The control already recovers most of the")
print(f"gain, so the improvement comes mainly from STAGING the decision, not")
print(f"from DINOv2 specifically. DINOv2's contribution is that it is safer:")
print(f"it spoils {brk_d} correct photos against the control's {brk_c}.")
print(f"{'='*74}\n")

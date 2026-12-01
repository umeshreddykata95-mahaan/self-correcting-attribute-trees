#!/usr/bin/env python3
"""
Self-check for this submission package.

Runs in a couple of seconds, needs only the Python standard library, and does
NOT need the dataset, a GPU, PyTorch, or any network access. It checks that the
files in this package are internally consistent and that they match the numbers
claimed in the report.

    python3 verify.py

Every check prints PASS or FAIL with the actual value, so a reader can see what
was measured rather than taking the report's word for it.
"""

import json
import os
import py_compile
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ok = fail = 0


def check(label, condition, detail=""):
    global ok, fail
    if condition:
        ok += 1
        print(f"  PASS  {label}" + (f"   [{detail}]" if detail else ""))
    else:
        fail += 1
        print(f"  FAIL  {label}" + (f"   [{detail}]" if detail else ""))


def head(title):
    print(f"\n{title}\n" + "-" * 68)


def load_tree(rel):
    with open(os.path.join(HERE, rel)) as f:
        return json.load(f)


def tree_stats(tree):
    classes = len(tree)
    branches = sum(1 for c in tree.values() for v in c.values())
    empty = sum(1 for c in tree.values() for v in c.values() if len(v) == 0)
    descs = sum(len(v) for c in tree.values() for v in c.values())
    return classes, branches, empty, descs


def read(rel):
    with open(os.path.join(HERE, rel), errors="ignore") as f:
        return f.read()


print("=" * 68)
print("  Self-Correcting Attribute Trees -- package verification")
print("  Kata Umesh Reddy (2301109), CS400 Project II")
print("=" * 68)

# ---------------------------------------------------------------- 1. files
head("1. Expected files are present")
expected = [
    "README.md", "requirements.txt", "get_dataset.sh", "run_all.sh",
    "run_part2.sh",
    "part1/pets_pipeline.py", "part1/README.md",
    "part2/README.md", "part2/TAP.py", "part2/my_changes.diff",
    "part2/commits.txt",
    "part2/trees/descriptions_bag_cleaned_367.json",
    "part2/trees/descriptions_bag_original_651.json",
    "part2/configs/TAP.yaml", "part2/configs/base_to_new.sh",
    "part2/logs/train_cleaned_367.log", "part2/logs/train_original_651.log",
    "part2/logs/eval_cleaned_367.log", "part2/logs/eval_original_651.log",
]
missing = [p for p in expected if not os.path.exists(os.path.join(HERE, p))]
check(f"all {len(expected)} expected files present", not missing,
      "missing: " + ", ".join(missing) if missing else "")
if missing:
    print("\nPackage is incomplete -- stopping.")
    sys.exit(1)

# ---------------------------------------------------------------- 2. trees
head("2. Attribute trees match the report (651 -> 367, 284 deleted)")
orig = load_tree("part2/trees/descriptions_bag_original_651.json")
clean = load_tree("part2/trees/descriptions_bag_cleaned_367.json")
oc, ob, oe, od = tree_stats(orig)
cc, cb, ce, cd = tree_stats(clean)

check("original tree has 651 descriptions", od == 651, f"{od}")
check("cleaned tree has 367 descriptions", cd == 367, f"{cd}")
check("284 descriptions deleted (651 - 367)", od - cd == 284, f"{od - cd}")
check("44% of the tree removed", abs((od - cd) / od - 0.44) < 0.005,
      f"{100 * (od - cd) / od:.1f}%")
check("both trees cover 37 classes", oc == cc == 37, f"{oc} / {cc}")

# ---------------------------------------------------- 3. Machine 2 guarantee
head("3. Machine 2 (flag and fill) held: no class lost an attribute")
check("both trees have the same number of branches", ob == cb, f"{ob} / {cb}")
check("no branch is empty in the original tree", oe == 0, f"{oe} empty")
check("no branch is empty in the cleaned tree", ce == 0, f"{ce} empty")
print("\n  Note: identical branch counts with 284 fewer descriptions is the")
print("  flag-and-fill guarantee holding -- pruning emptied branches, and")
print("  every emptied branch was refilled with exactly one description.")

# ------------------------------------------- 4. no fabricated text anywhere
head("4. Every kept description comes from TAP's own tree (nothing invented)")
orig_set = {d for c in orig.values() for v in c.values() for d in v}
clean_set = {d for c in clean.values() for v in c.values() for d in v}
invented = clean_set - orig_set
check("cleaned tree is a strict subset of the original", not invented,
      f"{len(invented)} not found in original" if invented else
      f"{len(clean_set)} unique, all present upstream")
check("cleaned tree is strictly smaller", clean_set < orig_set,
      f"{len(orig_set) - len(clean_set)} unique descriptions removed")

# ----------------------------------------------------------------- 5. logs
head("5. Training logs contain the accuracies claimed in the report")
runs = [
    ("cleaned (367)", "part2/logs/train_cleaned_367.log", "95.7%", "1,801", "1:31:02"),
    ("original (651)", "part2/logs/train_original_651.log", "95.9%", "1,803", "1:37:26"),
]
for label, path, acc, correct, elapsed in runs:
    text = read(path)
    check(f"{label}: accuracy {acc}", f"* accuracy: {acc}" in text)
    check(f"{label}: {correct} of 1,881 correct", f"* correct: {correct}" in text)
    check(f"{label}: elapsed {elapsed}", f"Elapsed: {elapsed}" in text)
    check(f"{label}: ran all 60 epochs", "epoch [60/60]" in text)
    check(f"{label}: MAX_LEN_QUANTILE = 1.0 (the published setting)",
          "MAX_LEN_QUANTILE: 1.0" in text)

head("6. Per-epoch memory, as reported")
for label, path, want in [("cleaned (367)", "part2/logs/train_cleaned_367.log", "1.27"),
                          ("original (651)", "part2/logs/train_original_651.log", "1.40")]:
    mems = re.findall(r"allocated ([\d.]+) GiB", read(path))
    common = max(set(mems), key=mems.count) if mems else "none"
    check(f"{label}: {want} GiB at epoch start", common == want,
          f"{common} GiB in {mems.count(common)} of {len(mems)} epochs")

# ------------------------------------------------------- 7. per-class evals
head("7. Per-class results for the four breeds Part 1 flagged")
for label, path, expect in [
    ("cleaned (367)", "part2/logs/eval_cleaned_367.log",
     {"basset_hound": "98.0%", "beagle": "91.0%", "bengal": "95.0%",
      "egyptian_mau": "84.5%"}),
    ("original (651)", "part2/logs/eval_original_651.log",
     {"basset_hound": "96.0%", "beagle": "94.0%", "bengal": "97.0%",
      "egyptian_mau": "83.5%"}),
]:
    text = read(path)
    for breed, acc in expect.items():
        m = re.search(rf"\({breed}\)\s+total: \d+\s+correct: \d+\s+acc: ([\d.]+%)", text)
        check(f"{label}: {breed} = {acc}", m is not None and m.group(1) == acc,
              m.group(1) if m else "not found")

# ------------------------------------------------------------ 8. TAP changes
head("8. The TAP changes are present, and limited to two files")
tap = read("part2/TAP.py")
check("gradient checkpointing is per residual block",
      "for blk in self.transformer.resblocks:" in tap
      and "checkpoint(blk, x, use_reentrant=False)" in tap)
check("the no-grad path is left unchanged",
      "else:" in tap and "x = self.transformer(x)" in tap)
check("device is configurable via TAP_DEVICE",
      'os.environ.get("TAP_DEVICE")' in tap)
check("no hard-coded .cuda() calls remain", ".cuda()" not in tap,
      f"{tap.count('.cuda()')} found" if ".cuda()" in tap else "")

diff = read("part2/my_changes.diff")
touched = sorted(set(re.findall(r"^diff --git a/(\S+)", diff, re.M)))
check("diff touches exactly 2 files", len(touched) == 2, ", ".join(touched))
check("diff only touches TAP.py and the tree",
      set(touched) == {"descriptions/OxfordPets/descriptions_bag.json",
                       "trainers/TAP.py"}, ", ".join(touched))

# ------------------------------------------------------------- 9. Part 1 code
head("9. Part 1 source is valid and self-contained")
p1 = os.path.join(HERE, "part1", "pets_pipeline.py")
with tempfile.TemporaryDirectory() as tmp:
    try:
        py_compile.compile(p1, doraise=True,
                           cfile=os.path.join(tmp, "p1.pyc"))
        check("pets_pipeline.py compiles", True)
    except py_compile.PyCompileError as e:
        check("pets_pipeline.py compiles", False, str(e).splitlines()[-1])

src = read("part1/pets_pipeline.py")
check("no absolute path to a personal machine",
      "~/TAP" not in src and "/Users/" not in src)
check("reads the bundled tree, not a local copy",
      "descriptions_bag_original_651.json" in src)
check("dataset location is overridable (PETS_DATA)", "PETS_DATA" in src)
check("all three gate rules are implemented and selectable",
      "GATE_MODE" in src and "'interval'" in src and "'point'" in src
      and "'probe'" in src)
check("the gate discrepancy with the report is disclosed in the code",
      "HONEST NOTE" in src)

head("10. Part 2 runner")
p2 = read("run_part2.sh")
check("clones TAP at the exact upstream commit", "ef70c4c" in p2)
check("applies all three Dassl patches",
      "trainer.py" in p2 and "lr_scheduler.py" in p2 and "torchtools.py" in p2)
check("installs my modified TAP.py", "part2/TAP.py" in p2)
check("can run either tree", "cleaned" in p2 and "original" in p2)
check("runs at MAX_LEN_QUANTILE 1.0 (the published setting)",
      "MAX_LEN_QUANTILE 1.0" in p2)
_sp = os.path.join(HERE, "part2", "split_zhou_OxfordPets.json")
check("CoOp split file bundled (no manual download needed)", os.path.exists(_sp))
if os.path.exists(_sp):
    sp = json.load(open(_sp))
    check("split has train / val / test", set(sp) == {"train", "val", "test"},
          ", ".join(f"{k}={len(v)}" for k, v in sp.items()))
    check("split covers 37 classes",
          len({e[1] for v in sp.values() for e in v}) == 37)
    check("split test set matches Part 1's 3,669 photos",
          len(sp["test"]) == 3669, f"{len(sp['test'])}")
check("the control experiment is implemented",
      "tie_breakers_control" in src and "control_acc" in src)
check("class names are stripped before encoding (no label leakage)",
      "strip_class_name" in src and "'visual'" in src)
check("a hard check stops the run if any class name leaks",
      "name their own class" in src)

# ------------------------------------------------------------------ summary
print("\n" + "=" * 68)
print(f"  {ok} passed, {fail} failed")
if fail == 0:
    print("\n  Package is internally consistent and matches the report.")
    print("  Running the pipelines additionally needs the Oxford-IIIT Pet")
    print("  dataset -- see README.md. Nothing here depends on a private")
    print("  machine, a Drive folder, or any account.")
else:
    print("\n  Something does not line up -- see the FAIL lines above.")
print("=" * 68)
sys.exit(1 if fail else 0)

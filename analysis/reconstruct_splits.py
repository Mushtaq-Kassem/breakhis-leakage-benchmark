"""Rebuild the exact image membership of every training / validation / test subset, for every protocol and fold.

Validation and test images are read from the saved per-image predictions (runs/*.csv); training images follow from
the official BreakHis Folds.csv. Usage:
    python reconstruct_splits.py --folds-csv /path/to/Folds.csv --runs results/runs --out splits.csv
"""
import argparse, glob, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--folds-csv", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--out", default="splits.csv")
ap.add_argument("--mags", default="200,400")
a = ap.parse_args()

folds = pd.read_csv(a.folds_csv)
folds["name"] = folds["filename"].map(os.path.basename)
folds = folds[folds["mag"].isin([int(m) for m in a.mags.split(",")])]
runs = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(a.runs, "leakage__*__fold*.csv"))
                  if not p.endswith("_history.csv")], ignore_index=True)

rows = []
for (protocol, fold), r in runs.groupby(["protocol", "fold"]):
    f = folds[folds["fold"] == fold]
    val = set(r.loc[r["split"] == "val", "name"]); test = set(r.loc[r["split"] == "test", "name"])
    official_train = set(f.loc[f["grp"] == "train", "name"])
    if protocol == "image_split":
        train = set(f["name"]) - val - test
    elif protocol == "test_selection":
        train = official_train
    elif protocol == "clean":
        train = official_train - val
    elif protocol == "patient_overlap":
        clean = runs[(runs["protocol"] == "clean") & (runs["fold"] == fold)]
        clean_test = set(clean.loc[clean["split"] == "test", "name"])
        train = (official_train - val) | (clean_test - test)
    else:
        continue
    for subset, names in [("train", train), ("val", val), ("test", test)]:
        rows += [{"fold": fold, "protocol": protocol, "subset": subset, "name": n} for n in sorted(names)]
    if protocol != "test_selection":
        assert not (train & test) and not (train & val), f"overlap in {protocol} fold {fold}"

out = pd.DataFrame(rows)
out.to_csv(a.out, index=False)
print(out.groupby(["protocol", "subset", "fold"]).size().unstack())

#!/usr/bin/env python3
"""Find exact and near-duplicate images in an image dataset and check whether they cross data splits.

Three levels, as in the BreakHis audit of the paper:
  1. byte duplicates      - identical files (MD5 of the file);
  2. pixel duplicates     - identical decoded 8-bit RGB arrays, even if the files differ (re-encoding, metadata);
  3. near duplicates      - images whose 16x16 grey thumbnails differ by < (MAX_MAD + 1) grey levels on average,
                            confirmed by a full-resolution mean absolute difference (MAD, 0-255 scale) <= MAX_MAD.

Optional checks:
  --splits FILE   CSV with columns `name` and `split` (e.g. train/val/test), or the BreakHis Folds.csv
                  (columns filename, fold, grp): reports duplicate pairs whose members are in different splits.
  --group REGEX   regular expression whose first group extracts the patient / subject / scene ID from the file
                  name: reports duplicate pairs that link *different* IDs (these break any group-wise split).

Example (BreakHis):
  python find_duplicates.py --images /data/BreaKHis_v1 --splits /data/Folds.csv \
         --group "SOB_[BM]_[A-Z]+-(.+)-\\d+-\\d+\\.\\w+$" --out duplicates.csv

Requirements: numpy, pandas, pillow. Runs on CPU (7,909 BreakHis images: about 5-10 minutes).
"""
import argparse, hashlib, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from PIL import Image

EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

def describe(path):
    raw = open(path, "rb").read()
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    thumb = np.asarray(Image.fromarray(arr).convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel()
    return path, hashlib.md5(raw).hexdigest(), hashlib.md5(arr.tobytes()).hexdigest(), arr.shape, thumb

def full_mad(a, b):
    A = np.asarray(Image.open(a).convert("RGB"), dtype=np.int16); B = np.asarray(Image.open(b).convert("RGB"), dtype=np.int16)
    return float(np.abs(A - B).mean()) if A.shape == B.shape else np.inf

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder searched recursively for images")
    ap.add_argument("--splits", help="CSV: name,split  or  BreakHis Folds.csv")
    ap.add_argument("--group", help="regex with one capture group: subject/patient ID from the file name")
    ap.add_argument("--max-mad", type=float, default=2.0, help="near-duplicate threshold (mean abs. difference, 0-255)")
    ap.add_argument("--out", default="duplicates.csv")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)

    paths = sorted(os.path.join(r, f) for r, _, fs in os.walk(a.images) for f in fs if f.lower().endswith(EXT))
    if not paths: sys.exit("no images found")
    with ThreadPoolExecutor(a.workers) as ex:
        info = list(ex.map(describe, paths))
    df = pd.DataFrame([{"path": p, "name": os.path.basename(p), "md5_file": f, "md5_pixels": px, "shape": "x".join(map(str, s))}
                       for p, f, px, s, _ in info])
    thumbs = np.stack([t for *_, t in info])
    print(f"{len(df):,} images read")

    pairs = {}
    # exact pixel duplicates (includes byte duplicates)
    for _, g in df.groupby("md5_pixels"):
        idx = list(g.index)
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                pairs[(idx[i], idx[j])] = 0.0
    # near duplicates: thumbnail pre-filter within images of the same shape, then full-resolution confirmation
    for _, g in df.groupby("shape"):
        idx = g.index.values; T = thumbs[idx]
        for s in range(0, len(idx), 64):
            d = np.abs(T[s:s + 64, None, :] - T[None, :, :]).mean(-1)
            for r, c in zip(*np.where(d < a.max_mad + 1.0)):
                i, j = idx[s + r], idx[c]
                if i < j and (i, j) not in pairs:
                    mad = full_mad(df.path[i], df.path[j])
                    if mad <= a.max_mad: pairs[(i, j)] = mad
    rows = [{"file_a": df.name[i], "file_b": df.name[j], "mean_abs_diff": mad,
             "byte_identical": df.md5_file[i] == df.md5_file[j], "pixel_identical": df.md5_pixels[i] == df.md5_pixels[j]}
            for (i, j), mad in sorted(pairs.items())]
    out = pd.DataFrame(rows, columns=["file_a", "file_b", "mean_abs_diff", "byte_identical", "pixel_identical"])

    if a.group:
        rx = re.compile(a.group)
        gid = lambda n: (rx.search(n).group(1) if rx.search(n) else None)
        out["id_a"] = out.file_a.map(gid); out["id_b"] = out.file_b.map(gid)
        out["different_ids"] = out.id_a != out.id_b
    if a.splits:
        sp = pd.read_csv(a.splits)
        if {"filename", "fold", "grp"} <= set(sp.columns):            # BreakHis Folds.csv
            sp["name"] = sp.filename.map(os.path.basename)
            look = {(r.fold, r.name): r.grp for r in sp.itertuples()}
            folds = sorted(sp.fold.unique())
            out["splits_crossed"] = [",".join(str(f) for f in folds if look.get((f, x)) and look.get((f, y)) and look[(f, x)] != look[(f, y)])
                                     for x, y in zip(out.file_a, out.file_b)]
        else:
            look = dict(zip(sp.name, sp.split))
            out["split_a"] = out.file_a.map(look); out["split_b"] = out.file_b.map(look)
            out["splits_crossed"] = np.where(out.split_a.notna() & out.split_b.notna() & (out.split_a != out.split_b),
                                             out.split_a + "/" + out.split_b, "")
    out.to_csv(a.out, index=False)
    print(f"byte-identical pairs: {int(out.byte_identical.sum())} | pixel-identical pairs: {int(out.pixel_identical.sum())} | "
          f"near-identical (MAD <= {a.max_mad}) pairs: {int((~out.pixel_identical).sum())}")
    if a.group: print(f"pairs linking different IDs: {int(out.different_ids.sum())}")
    if a.splits: print(f"pairs crossing a split: {int((out.splits_crossed != '').sum())}")
    print("->", a.out)
    return out

if __name__ == "__main__":
    main()

"""Numbers for the revision (Access-2026-53682): training variance, 5-fold external validation, leakage at 40x/100x,
nested threshold selection and additional pathology foundation models.

Inputs: RES = original results folder (runs/, external/), REV = revision results folder (runs/, external/).
Output: revision_numbers.json (+ per-instance CSVs) in OUT_DIR.
"""
import glob, json, os, re
import numpy as np, pandas as pd
from scipy import stats
from sklearn import metrics

RES = os.environ.get("RES", "/root/results2"); REV = os.environ.get("REV", "/root/results_rev")
OUT_DIR = os.environ.get("OUT_DIR", "/root/paper/revision"); os.makedirs(OUT_DIR, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 1000)); SEED = 51432
TRAINED = ["Baseline CNN", "ResNet-50", "EfficientNetV2-B0", "ConvNeXt-T", "ViT-S/16", "Swin-T"]
PHIKON = "Phikon (linear probe)"
FMS = [PHIKON, "Phikon-v2 (linear probe)", "UNI (linear probe)", "CONCH (linear probe)"]
LM = "EfficientNetV2-B0"
R = {}

def load_runs(folder, pattern):
    fs = [f for f in glob.glob(os.path.join(folder, "runs", pattern)) if not f.endswith("_history.csv")]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()

def fast_auc(y, p):
    r = stats.rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def bal(y, p, t=0.5):
    pr = p >= t
    return 0.5 * ((pr & (y == 1)).sum() / (y == 1).sum() + ((~pr) & (y == 0)).sum() / (y == 0).sum())

def ci(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
def p2(a): return float(min(1.0, 2 * min((a <= 0).mean(), (a >= 0).mean())))

def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()

def boot_instances(arms, stat, n=N_BOOT, seed=SEED):
    """Patient-cluster bootstrap that also resamples training seeds.
    arms: list of {fold: [df_seed1, df_seed2, ...]} (one list entry per training seed; deterministic models have one).
    Each iteration draws the unique patients once (shared by all arms and folds) and, independently for every arm and
    fold, one of that arm's training seeds. Returns (n, n_arms) fold-averaged statistics."""
    rng = np.random.default_rng(seed)
    U = sorted(set().union(*[set(d.patient) for arm in arms for L in arm.values() for d in L]))
    pos = {p: i for i, p in enumerate(U)}
    prep = [{f: [(d.y.values.astype(int), d.prob.values, np.array([pos[p] for p in d.patient])) for d in L] for f, L in arm.items()} for arm in arms]
    out = np.full((n, len(arms)), np.nan)
    for i in range(n):
        w = np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U))
        for a, arm in enumerate(prep):
            vals = []
            for f, L in arm.items():
                y, p, pid = L[rng.integers(len(L))]
                rep = np.repeat(np.arange(len(y)), w[pid])
                if len(rep) == 0 or y[rep].min() == y[rep].max(): continue
                vals.append(stat(y[rep], p[rep]))
            out[i, a] = np.mean(vals)
    return out

# ------------------------------------------------------------------------------------------- data
orig = load_runs(RES, "*__fold*.csv"); orig = orig[orig.split == "test"]
base = orig[(orig.experiment.isin(["benchmark", "foundation"])) & (orig.protocol == "clean")].assign(seed=SEED)
seeds = load_runs(REV, "seed*__*__clean__fold*.csv")
seeds = seeds[seeds.split == "test"] if len(seeds) else seeds
fm_rev = load_runs(REV, "foundation__*__clean__fold*.csv")
fm_rev = fm_rev[fm_rev.split == "test"].assign(seed=0) if len(fm_rev) else fm_rev
allruns = pd.concat([base[base.model.isin(TRAINED)], seeds,
                     base[base.model == PHIKON].assign(seed=0),
                     fm_rev[fm_rev.model != PHIKON] if len(fm_rev) else fm_rev], ignore_index=True)
allruns["seed"] = allruns["seed"].astype(int)
FOLDS = sorted(allruns.fold.unique())

def inst(model):
    g = allruns[allruns.model == model]
    return {f: [d for _, d in gf.groupby("seed")] for f, gf in g.groupby("fold")}

# ------------------------------------------------------------------------------------------- A. training variance
per = []
for (m, f, s), g in allruns.groupby(["model", "fold", "seed"]):
    y, p = g.y.values, g.prob.values
    pg = g.groupby("patient").agg(y=("y", "first"), prob=("prob", "mean"))
    per.append({"model": m, "fold": f, "seed": s, "AUC": metrics.roc_auc_score(y, p), "BalAcc": bal(y, p),
                "PatAUC": metrics.roc_auc_score(pg.y, pg.prob)})
per = pd.DataFrame(per); per.to_csv(os.path.join(OUT_DIR, "per_instance_breakhis.csv"), index=False)
tv = {}
for m, g in per.groupby("model"):
    n_seeds = g.seed.nunique()
    within = g.groupby("fold").AUC.var(ddof=1).mean() if n_seeds > 1 else 0.0
    fold_means = g.groupby("fold").AUC.mean()
    between = max(fold_means.var(ddof=1) - within / max(n_seeds, 1), 0.0)
    seed_means = g.groupby("seed").AUC.mean()                      # 5-fold mean AUC of each seed
    tv[m] = {"n_seeds": int(n_seeds), "auc_mean": float(g.AUC.mean()), "balacc_mean": float(g.BalAcc.mean()),
             "patauc_mean": float(g.PatAUC.mean()),
             "sd_seed_within_fold_auc": float(np.sqrt(within)), "sd_between_fold_auc": float(np.sqrt(between)),
             "share_training_variance": float(within / (within + between)) if within + between > 0 else 0.0,
             "sd_seed_within_fold_balacc": float(np.sqrt(g.groupby("fold").BalAcc.var(ddof=1).mean())) if n_seeds > 1 else 0.0,
             "five_fold_mean_auc_by_seed": {str(k): float(v) for k, v in seed_means.items()},
             "five_fold_mean_auc_range_over_seeds": [float(seed_means.min()), float(seed_means.max())]}
R["training_variance"] = tv

# combined (patients + seeds) CIs and paired comparisons
models_all = [m for m in TRAINED + FMS if m in set(allruns.model)]
arms = [inst(m) for m in models_all]
bj = boot_instances(arms, fast_auc, seed=SEED + 1)
R["combined_ci_auc"] = {m: ci(bj[:, i]) for i, m in enumerate(models_all)}
best = max(models_all, key=lambda m: tv[m]["auc_mean"])
cmp_ = {}
for i, m in enumerate(models_all):
    if m == best: continue
    j = models_all.index(best); d = bj[:, j] - bj[:, i]
    cmp_[m] = {"dAUC": tv[best]["auc_mean"] - tv[m]["auc_mean"], "CI": ci(d), "p": p2(d)}
adj = holm([v["p"] for v in cmp_.values()])
for (m, v), a in zip(cmp_.items(), adj): v["p_holm"] = a
R["combined_vs_best"] = {"best": best, "comparisons": cmp_}
# pretrained trained models vs EfficientNetV2-B0 and family-level: transformers vs ImageNet CNNs
fam = {"cnn": ["ResNet-50", "EfficientNetV2-B0", "ConvNeXt-T"], "vit": ["ViT-S/16", "Swin-T"]}
idx = {m: i for i, m in enumerate(models_all)}
if all(m in idx for m in fam["cnn"] + fam["vit"]):
    d = bj[:, [idx[m] for m in fam["vit"]]].mean(1) - bj[:, [idx[m] for m in fam["cnn"]]].mean(1)
    R["transformers_minus_cnns_auc"] = {"est": float(np.mean([tv[m]["auc_mean"] for m in fam["vit"]]) - np.mean([tv[m]["auc_mean"] for m in fam["cnn"]])),
                                        "CI": ci(d), "p": p2(d)}

# leakage inflation relative to training noise (EfficientNetV2-B0)
num = json.load(open(os.environ.get("NUMBERS", "/root/paper/numbers.json")))
if LM in tv:
    R["leakage_vs_training_noise"] = {"inflation_auc": num["leak_inflation_auc_image"][0],
                                      "seed_sd_auc": tv[LM]["sd_seed_within_fold_auc"],
                                      "ratio": num["leak_inflation_auc_image"][0] / max(tv[LM]["sd_seed_within_fold_auc"], 1e-9),
                                      "inflation_balacc_pts": 100 * num["leak_inflation_balacc_image"][0],
                                      "seed_sd_balacc_pts": 100 * tv[LM]["sd_seed_within_fold_balacc"]}

# ------------------------------------------------------------------------------------------- B. external validation, all folds
ext_rows = []
p0 = os.path.join(RES, "external", "bach_predictions.csv")
if os.path.exists(p0):
    e0 = pd.read_csv(p0); ext_rows.append(e0[e0.model.isin(TRAINED)].assign(fold=2, seed=SEED))
for f in ["bach_seeds.csv", "bach_foundation_allfolds.csv"]:
    p = os.path.join(REV, "external", f)
    if os.path.exists(p): ext_rows.append(pd.read_csv(p))
if os.path.exists(p0):
    ph = pd.read_csv(p0); ph = ph[ph.model == PHIKON].assign(fold=2, seed=0)
    ext_rows.append(ph)
E = pd.concat(ext_rows, ignore_index=True).drop_duplicates(["model", "fold", "seed", "scale", "name"], keep="last")
ext_inst = []
for (m, f, s, sc), g in E.groupby(["model", "fold", "seed", "scale"]):
    y, p = g.y.values, g.prob.values; nb = g[g.cls != "Normal"]
    ext_inst.append({"model": m, "fold": f, "seed": s, "scale": sc, "AUC": metrics.roc_auc_score(y, p), "BalAcc": bal(y, p),
                     "Sens": float((p[y == 1] >= 0.5).mean()), "Spec": float((p[y == 0] < 0.5).mean()),
                     "AUC_noNormal": metrics.roc_auc_score(nb.y, nb.prob)})
ext_inst = pd.DataFrame(ext_inst); ext_inst.to_csv(os.path.join(OUT_DIR, "per_instance_bach.csv"), index=False)
ext = {}
rng = np.random.default_rng(SEED)
for (m, sc), g in ext_inst.groupby(["model", "scale"]):
    Em = E[(E.model == m) & (E.scale == sc)]
    ens = Em.groupby("name").agg(y=("y", "first"), prob=("prob", "mean"))
    yb, pb = ens.y.values, ens.prob.values
    boots = [fast_auc(yb[ix], pb[ix]) for ix in (rng.integers(0, len(yb), len(yb)) for _ in range(N_BOOT)) if yb[ix].min() != yb[ix].max()]
    f2 = g[(g.fold == 2) & (g.seed.isin([SEED, 0]))].AUC
    ext[f"{m}|{sc}"] = {"n_instances": int(len(g)), "n_folds": int(g.fold.nunique()), "AUC_mean": float(g.AUC.mean()),
                        "AUC_sd": float(g.AUC.std(ddof=1)) if len(g) > 1 else 0.0, "AUC_min": float(g.AUC.min()), "AUC_max": float(g.AUC.max()),
                        "BalAcc_mean": float(g.BalAcc.mean()), "Sens_mean": float(g.Sens.mean()), "Spec_mean": float(g.Spec.mean()),
                        "Spec_range": [float(g.Spec.min()), float(g.Spec.max())], "AUC_noNormal_mean": float(g.AUC_noNormal.mean()),
                        "ensemble_AUC": float(metrics.roc_auc_score(yb, pb)), "ensemble_AUC_CI": ci(np.array(boots)),
                        "fold2_original_AUC": float(f2.iloc[0]) if len(f2) else None,
                        "fold2_percentile": float((g.AUC < f2.iloc[0]).mean() * 100) if len(f2) else None}
R["external_allfolds"] = ext

# ------------------------------------------------------------------------------------------- C. leakage at 40x/100x
low = load_runs(REV, "lowmag__*__fold*.csv")
if len(low):
    low = low[low.split == "test"]
    lm = {}
    for prot, g in low.groupby("protocol"):
        rows = [{"AUC": metrics.roc_auc_score(d.y, d.prob), "BalAcc": bal(d.y.values, d.prob.values),
                 "PatAUC": metrics.roc_auc_score(*d.groupby("patient").agg(y=("y", "first"), p=("prob", "mean")).values.T)}
                for _, d in g.groupby("fold")]
        rows = pd.DataFrame(rows); lm[prot] = {k: [float(rows[k].mean()), float(rows[k].std(ddof=1))] for k in rows}
    def arm(prot): return {f: [d] for f, d in low[low.protocol == prot].groupby("fold")}
    out = {"protocols": lm}
    if {"image_split", "clean"} <= set(lm):
        for stat, nm in [(fast_auc, "AUC"), (bal, "BalAcc")]:
            b = boot_instances([arm("image_split"), arm("clean")], stat, seed=SEED + 7)
            out[f"P1_minus_P3_{nm}"] = {"est": lm["image_split"][nm][0] - lm["clean"][nm][0], "CI": ci(b[:, 0] - b[:, 1]), "p": p2(b[:, 0] - b[:, 1])}
    if {"patient_overlap", "clean"} <= set(lm):
        pa, pc = {}, {}
        for f in FOLDS:
            o = low[(low.protocol == "patient_overlap") & (low.fold == f)]; c = low[(low.protocol == "clean") & (low.fold == f)]
            mm = o[["name", "patient", "y", "prob"]].merge(c[["name", "prob"]], on="name", suffixes=("", "_c"))
            if len(mm): pa[f] = [mm[["name", "patient", "y", "prob"]]]; pc[f] = [mm[["name", "patient", "y"]].assign(prob=mm.prob_c)]
        for stat, nm in [(fast_auc, "AUC"), (bal, "BalAcc")]:
            est = np.mean([stat(pa[f][0].y.values, pa[f][0].prob.values) - stat(pc[f][0].y.values, pc[f][0].prob.values) for f in pa])
            b = boot_instances([pa, pc], stat, seed=SEED + 8)
            out[f"P1b_minus_P3_same_images_{nm}"] = {"est": float(est), "CI": ci(b[:, 0] - b[:, 1]), "p": p2(b[:, 0] - b[:, 1])}
    out["main_200_400"] = {"P1_minus_P3_AUC": num["leak_inflation_auc_image"], "P1_minus_P3_BalAcc": num["leak_inflation_balacc_image"],
                           "P1b_minus_P3_AUC": num["overlap_ablation"]["dAUC"], "P1b_minus_P3_BalAcc": num["overlap_ablation"]["dBA"]}
    R["low_magnification"] = out

# ------------------------------------------------------------------------------------------- D. nested threshold selection
oofp = os.path.join(REV, "runs", "nested_oof__EfficientNetV2-B0.csv")
if os.path.exists(oofp):
    oof = pd.read_csv(oofp).drop_duplicates(["fold", "inner", "name"], keep="last")
    allr = load_runs(RES, "leakage__EfficientNetV2_B0__clean__fold*.csv")
    rows = []
    for f, o in oof.groupby("fold"):
        fpr, tpr, thr = metrics.roc_curve(o.y, o.prob); t_n = float(np.clip(thr[np.argmax(tpr - fpr)], 0.01, 0.99))
        g = allr[(allr.fold == f)]; te = g[g.split == "test"]; va = g[g.split == "val"]
        t_v = float(te.threshold.iloc[0])
        fpr, tpr, thr = metrics.roc_curve(te.y, te.prob); t_o = float(np.clip(thr[np.argmax(tpr - fpr)], 0.01, 0.99))
        y, p = te.y.values, te.prob.values
        r = {"fold": int(f), "oof_benign_patients": int(o[o.y == 0].patient.nunique()), "oof_patients": int(o.patient.nunique()),
             "val_benign_patients": int(va[va.y == 0].patient.nunique()), "oof_auc": float(metrics.roc_auc_score(o.y, o.prob)),
             "t_nested": t_n, "t_val": t_v, "t_oracle": t_o}
        for nm, t in [("nested", t_n), ("val", t_v), ("fixed05", 0.5), ("oracle", t_o)]:
            r[f"BalAcc_{nm}"] = float(bal(y, p, t)); r[f"Sens_{nm}"] = float((p[y == 1] >= t).mean()); r[f"Spec_{nm}"] = float((p[y == 0] < t).mean())
        rows.append(r)
    nd = pd.DataFrame(rows); nd.to_csv(os.path.join(OUT_DIR, "nested_threshold.csv"), index=False)
    R["nested_threshold"] = {"per_fold": nd.round(4).to_dict(orient="records"),
                             "mean": {c: float(nd[c].mean()) for c in nd.columns if c.startswith(("BalAcc", "Sens", "Spec"))},
                             "sd": {c: float(nd[c].std(ddof=1)) for c in nd.columns if c.startswith(("BalAcc", "Spec"))},
                             "t_nested_range": [float(nd.t_nested.min()), float(nd.t_nested.max())],
                             "t_val_range": [float(nd.t_val.min()), float(nd.t_val.max())],
                             "abs_err_nested": float((nd.t_nested - nd.t_oracle).abs().mean()), "abs_err_val": float((nd.t_val - nd.t_oracle).abs().mean())}

# ------------------------------------------------------------------------------------------- E. foundation models on BreakHis
fmr = {}
for m in FMS:
    g = per[per.model == m]
    if len(g) == 0: continue
    fmr[m] = {"AUC": [float(g.AUC.mean()), float(g.AUC.std(ddof=1))], "BalAcc": [float(g.BalAcc.mean()), float(g.BalAcc.std(ddof=1))],
              "PatAUC": [float(g.PatAUC.mean()), float(g.PatAUC.std(ddof=1))], "AUC_CI": R["combined_ci_auc"][m]}
R["foundation_models"] = fmr

def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
json.dump(_clean(R), open(os.path.join(OUT_DIR, "revision_numbers.json"), "w"), indent=1)
print(json.dumps(_clean({k: R[k] for k in R if k not in ("external_allfolds",)}), indent=1)[:6000])
print("external models:", sorted({k.split('|')[0] for k in R["external_allfolds"]}))

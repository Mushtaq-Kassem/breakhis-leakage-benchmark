"""Follow-up numbers for the revision: balanced external validation (5 folds x 2 seeds for the trainable networks,
5 fold probes for the foundation models), five-fold BACH means of the probes at every scale, and the clean model on
the same held-out halves at 40x/100x. Output: revision/revision_numbers2.json and revision/per_instance_bach_balanced.csv"""
import glob, json, os
import numpy as np, pandas as pd
from sklearn import metrics
REV = os.environ.get("REV", "/root/rev_in/extracted"); RES = os.environ.get("RES", "/root/results2")
OUT = os.environ.get("OUT_DIR", "/root/paper/revision"); N_BOOT = 1000; SEED = 51432
TRAINED = ["Baseline CNN", "ResNet-50", "EfficientNetV2-B0", "ConvNeXt-T", "ViT-S/16", "Swin-T"]
FMS = ["Phikon (linear probe)", "Phikon-v2 (linear probe)", "UNI (linear probe)", "CONCH (linear probe)"]
def bal(y, p, t=0.5):
    pr = p >= t; return 0.5 * ((pr & (y == 1)).sum() / (y == 1).sum() + ((~pr) & (y == 0)).sum() / (y == 0).sum())
def ci(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
R = {}
E = pd.concat([pd.read_csv(f"{REV}/external/bach_seeds.csv"), pd.read_csv(f"{REV}/external/bach_foundation_allfolds.csv")])
o = pd.read_csv(f"{RES}/external/bach_predictions.csv"); o = o[o.model.isin(TRAINED + [FMS[0]])]
inst = []
for (m, f, s, sc), g in E.groupby(["model", "fold", "seed", "scale"]):
    y, p = g.y.values, g.prob.values; nb = g[g.cls != "Normal"]
    inst.append({"model": m, "fold": f, "seed": s, "scale": sc, "AUC": metrics.roc_auc_score(y, p), "BalAcc": bal(y, p),
                 "Sens": float((p[y == 1] >= .5).mean()), "Spec": float((p[y == 0] < .5).mean()), "AUC_noNormal": metrics.roc_auc_score(nb.y, nb.prob)})
inst = pd.DataFrame(inst); inst.to_csv(f"{OUT}/per_instance_bach_balanced.csv", index=False)
rng = np.random.default_rng(SEED); ext = {}
for (m, sc), g in inst.groupby(["model", "scale"]):
    Em = E[(E.model == m) & (E.scale == sc)]
    ens = Em.groupby("name").agg(y=("y", "first"), prob=("prob", "mean")); yb, pb = ens.y.values, ens.prob.values
    boots = [metrics.roc_auc_score(yb[ix], pb[ix]) for ix in (rng.integers(0, len(yb), len(yb)) for _ in range(N_BOOT))]
    ref = o[(o.model == m) & (o.scale == sc)] if "scale" in o.columns else o[o.model == m]
    f2 = float(metrics.roc_auc_score(ref.y, ref.prob)) if len(ref) else None
    ext[f"{m}|{sc}"] = {"n_instances": int(len(g)), "AUC_mean": float(g.AUC.mean()), "AUC_sd": float(g.AUC.std(ddof=1)),
        "AUC_min": float(g.AUC.min()), "AUC_max": float(g.AUC.max()), "BalAcc_mean": float(g.BalAcc.mean()),
        "Sens_mean": float(g.Sens.mean()), "Spec_mean": float(g.Spec.mean()), "Spec_range": [float(g.Spec.min()), float(g.Spec.max())],
        "AUC_noNormal_mean": float(g.AUC_noNormal.mean()), "ensemble_AUC": float(metrics.roc_auc_score(yb, pb)), "ensemble_AUC_CI": ci(boots),
        "fold2_primary_AUC": f2, "fold2_primary_percentile": float((g.AUC < f2).mean() * 100) if f2 is not None else None,
        "fold_means_sd": float(g.groupby("fold").AUC.mean().std(ddof=1))}
R["external_balanced"] = ext
# low magnification: clean model on the same held-out halves as P1b
low = pd.concat([pd.read_csv(f) for f in glob.glob(f"{REV}/runs/lowmag__*__fold*.csv") if not f.endswith("_history.csv")])
low = low[low.split == "test"]; rows = []
for f in range(1, 6):
    ov = low[(low.protocol == "patient_overlap") & (low.fold == f)]; cl = low[(low.protocol == "clean") & (low.fold == f)]
    mm = ov[["name", "patient", "y"]].merge(cl[["name", "prob"]], on="name")
    pg = mm.groupby("patient").agg(y=("y", "first"), p=("prob", "mean"))
    rows.append({"AUC": metrics.roc_auc_score(mm.y, mm.prob), "BalAcc": bal(mm.y.values, mm.prob.values), "PatAUC": metrics.roc_auc_score(pg.y, pg.p), "n": len(mm)})
rows = pd.DataFrame(rows)
R["lowmag_clean_same_half"] = {k: [float(rows[k].mean()), float(rows[k].std(ddof=1))] for k in ["AUC", "BalAcc", "PatAUC", "n"]}
json.dump(R, open(f"{OUT}/revision_numbers2.json", "w"), indent=1)
for k in TRAINED + FMS:
    e = ext[f"{k}|224"]; print(f"{k:28s} n={e['n_instances']} {e['AUC_mean']:.3f}±{e['AUC_sd']:.3f} [{e['AUC_min']:.3f},{e['AUC_max']:.3f}] ens {e['ensemble_AUC']:.3f} spec {100*e['Spec_mean']:.1f} sens {100*e['Sens_mean']:.1f} f2 {e['fold2_primary_AUC']} pct {e['fold2_primary_percentile']}")
for k in FMS: print(k, [round(ext[f'{k}|{s}']['AUC_mean'], 3) for s in (224, 336, 448, 672)])
print(R["lowmag_clean_same_half"])

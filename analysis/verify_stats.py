"""Independent re-implementation of the key statistics, written separately from analysis.py.

Uses sklearn for every metric (no shared helper functions) and an explicit, loop-based patient-cluster bootstrap.
Point estimates must match analysis.py exactly; bootstrap CIs must agree within Monte-Carlo error.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

RES = os.environ.get("RES", "/root/results2")
R = json.load(open(os.environ.get("NUMBERS", "/root/paper/numbers.json")))
B = 2000
rng = np.random.default_rng(2026)

frames = []
for p in sorted(glob.glob(f"{RES}/runs/*__fold*.csv")):
    if not p.endswith("_history.csv"):
        frames.append(pd.read_csv(p))
runs = pd.concat(frames, ignore_index=True)
test = runs[runs.split == "test"]


def get(exp, model, protocol):
    d = test[(test.experiment == exp) & (test.model == model) & (test.protocol == protocol)]
    return {f: g.reset_index(drop=True) for f, g in d.groupby("fold")}


def paired(a, b):
    """Align two runs on identical test images, fold by fold."""
    out = {}
    for f in a:
        m = a[f][["name", "patient", "y", "prob"]].merge(b[f][["name", "prob"]], on="name", suffixes=("_a", "_b"))
        out[f] = m
    return out


def stat_diff(m, metric):
    if metric == "auc":
        return roc_auc_score(m.y, m.prob_a) - roc_auc_score(m.y, m.prob_b)
    return (balanced_accuracy_score(m.y, (m.prob_a >= 0.5).astype(int))
            - balanced_accuracy_score(m.y, (m.prob_b >= 0.5).astype(int)))


def bootstrap(pairs, metric):
    # Draw unique patients pooled over all folds ONCE per iteration; each fold keeps only the drawn patients that
    # belong to its own test set (patients absent from a fold contribute nothing to that fold), with multiplicity.
    patients = sorted(set().union(*[set(m.patient) for m in pairs.values()]))
    vals = []
    for _ in range(B):
        draw = pd.Series(rng.choice(patients, len(patients), replace=True)).value_counts()
        per_fold = []
        for m in pairs.values():
            w = m.patient.map(draw).fillna(0).astype(int).values
            mm = m.loc[m.index.repeat(w)]
            if mm.y.nunique() == 2:
                per_fold.append(stat_diff(mm, metric))
        vals.append(np.mean(per_fold))
    vals = np.array(vals)
    return np.percentile(vals, [2.5, 97.5]), 2 * min((vals <= 0).mean(), (vals >= 0).mean())


checks = []
def check(name, pairs, metric, ref):
    obs = np.mean([stat_diff(m, metric) for m in pairs.values()])
    (lo, hi), p = bootstrap(pairs, metric)
    checks.append({"comparison": name, "metric": metric,
                   "estimate (independent)": round(obs, 4), "estimate (paper)": round(ref[0], 4),
                   "95% CI (independent)": f"[{lo:.3f}, {hi:.3f}]", "95% CI (paper)": f"[{ref[1]:.3f}, {ref[2]:.3f}]",
                   "p (independent)": round(min(p, 1.0), 3), "p (paper)": round(ref[3], 3),
                   "estimate identical": abs(obs - ref[0]) < 1e-9})

E = "EfficientNetV2-B0"
clean = get("leakage", E, "clean")
check("P1b overlap vs P3 clean (same images)", paired(get("leakage", E, "patient_overlap"), clean), "auc", R["overlap_ablation"]["dAUC"])
check("P1b overlap vs P3 clean (same images)", paired(get("leakage", E, "patient_overlap"), clean), "ba", R["overlap_ablation"]["dBA"])
check("P2 early stopping vs P3 clean", paired(get("leakage", E, "test_selection"), clean), "auc", R["leak_ts_auc"])
check("P2 early stopping vs P3 clean", paired(get("leakage", E, "test_selection"), clean), "ba", R["leak_ts_balacc_earlystop_only"])
ph = get("foundation", "Phikon (linear probe)", "clean")
for m in ["Baseline CNN", "EfficientNetV2-B0", "Swin-T"]:
    s = R["sig_vs_best"][m]
    check(f"Phikon vs {m}", paired(ph, get("benchmark", m, "clean")), "auc", (s["dAUC"], *s["dAUC_CI"], s["p_AUC"]))

out = pd.DataFrame(checks)
pd.set_option("display.width", 250)
print(out.to_string(index=False))
out.to_csv(os.environ.get("OUT_CSV", "/root/paper/verification_bootstrap.csv"), index=False)
sys.exit(0 if out["estimate identical"].all() else 1)

"""Bias and variance of Youden thresholds estimated on small patient-grouped validation sets (reviewer R1-2).

Uses only the saved per-image predictions of the clean-protocol runs (no retraining):
  1. observed: validation-tuned vs. test-optimal (oracle) threshold, per model and fold;
  2. patient-cluster bootstrap of each validation set: sampling SD of the Youden threshold;
  3. simulation: threshold error and balanced-accuracy loss as a function of the number of benign patients
     used to tune the threshold (patients drawn from the pooled clean test sets of each model);
  4. intraclass correlation of the model scores within patients -> design effect and effective sample size.
Writes threshold_analysis.json and figs/fig_s_threshold.pdf.
"""
import glob, json, os
import numpy as np, pandas as pd
from sklearn import metrics
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RES = os.environ.get("RES", "/root/results2")
OUT = os.environ.get("OUT_JSON", "/root/paper/threshold_analysis.json")
FIG = os.environ.get("FIG", "/root/paper/supp/figs/fig_s_threshold.pdf")
B, NSIM, SEED = 1000, 1000, 2026
rng = np.random.default_rng(SEED)
fs = [f for f in glob.glob(f"{RES}/runs/benchmark__*__clean__fold*.csv") + glob.glob(f"{RES}/runs/foundation__*__clean__fold*.csv")
      if not f.endswith("_history.csv")]
runs = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
ORDER = ["Baseline CNN", "ResNet-50", "EfficientNetV2-B0", "ConvNeXt-T", "ViT-S/16", "Swin-T", "Phikon (linear probe)"]

def youden(y, p):
    fpr, tpr, thr = metrics.roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 0.01, 0.99))

def balacc(y, p, t):
    pred = (p >= t).astype(int); y = np.asarray(y)
    return 0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())

R = {"observed": {}, "bootstrap": {}, "simulation": {}, "icc": {}}
# ------------------------------------------------------------ 1 + 2: observed and bootstrap
obs_rows, boot_rows = [], []
for (m, f), g in runs.groupby(["model", "fold"]):
    va, te = g[g.split == "val"], g[g.split == "test"]
    t_val, t_or = youden(va.y, va.prob), youden(te.y, te.prob)
    obs_rows.append({"model": m, "fold": f, "benign_val_patients": va[va.y == 0].patient.nunique(),
                     "t_val": t_val, "t_oracle": t_or, "abs_err": abs(t_val - t_or),
                     "ba_val_thr": balacc(te.y, te.prob, t_val), "ba_oracle": balacc(te.y, te.prob, t_or),
                     "ba_05": balacc(te.y, te.prob, 0.5)})
    pats_b = va[va.y == 0].patient.unique(); pats_m = va[va.y == 1].patient.unique()
    by = {p: d for p, d in va.groupby("patient")}
    ts = []
    for _ in range(B):                                   # stratified patient-cluster bootstrap
        sel = list(rng.choice(pats_b, len(pats_b))) + list(rng.choice(pats_m, len(pats_m)))
        d = pd.concat([by[p] for p in sel]); ts.append(youden(d.y.values, d.prob.values))
    ts = np.array(ts)
    boot_rows.append({"model": m, "fold": f, "benign_val_patients": len(pats_b), "t_sd": float(ts.std()),
                      "t_lo": float(np.percentile(ts, 2.5)), "t_hi": float(np.percentile(ts, 97.5))})
obs, boot = pd.DataFrame(obs_rows), pd.DataFrame(boot_rows)
R["observed"] = {"mean_abs_threshold_error": float(obs.abs_err.mean()), "median_abs_threshold_error": float(obs.abs_err.median()),
                 "max_abs_threshold_error": float(obs.abs_err.max()),
                 "mean_ba_loss_val_vs_oracle_pts": float(100 * (obs.ba_oracle - obs.ba_val_thr).mean()),
                 "mean_ba_loss_05_vs_oracle_pts": float(100 * (obs.ba_oracle - obs.ba_05).mean()),
                 "by_fold_benign": obs.groupby("benign_val_patients").abs_err.mean().round(4).to_dict()}
R["bootstrap"] = {"median_threshold_sd": float(boot.t_sd.median()), "max_threshold_sd": float(boot.t_sd.max()),
                  "median_ci_width": float((boot.t_hi - boot.t_lo).median()),
                  "sd_by_benign_patients": boot.groupby("benign_val_patients").t_sd.median().round(4).to_dict()}

# ------------------------------------------------------------ 3: simulation vs number of benign patients
K = [1, 2, 3, 4, 6, 9, 12, 15]
sim_rows = []
for m in ORDER:
    te = runs[(runs.model == m) & (runs.split == "test")].copy()
    te["unit"] = te.fold.astype(str) + "|" + te.patient          # (fold, patient) = one patient-level unit
    units = {u: d for u, d in te.groupby("unit")}
    ben = [u for u, d in units.items() if d.y.iloc[0] == 0]; mal = [u for u, d in units.items() if d.y.iloc[0] == 1]
    t_or = youden(te.y.values, te.prob.values); ba_or = balacc(te.y.values, te.prob.values, t_or)
    ratio = len(mal) / len(ben)
    for k in K:
        km = max(1, int(round(k * ratio)))
        if k > len(ben) - 3: continue
        ts, losses = [], []
        for _ in range(NSIM):
            sb = rng.choice(ben, k, replace=False); sm = rng.choice(mal, km, replace=False)
            tune = pd.concat([units[u] for u in list(sb) + list(sm)])
            rest = te[~te.unit.isin(set(sb) | set(sm))]
            t = youden(tune.y.values, tune.prob.values); ts.append(t)
            losses.append(balacc(rest.y.values, rest.prob.values, t_or) - balacc(rest.y.values, rest.prob.values, t))
        ts = np.array(ts)
        sim_rows.append({"model": m, "k_benign": k, "k_malignant": km, "bias": float(ts.mean() - t_or), "sd": float(ts.std()),
                         "rmse": float(np.sqrt(((ts - t_or) ** 2).mean())), "ba_loss_pts": float(100 * np.mean(losses)),
                         "ba_loss_p90_pts": float(100 * np.percentile(losses, 90))})
sim = pd.DataFrame(sim_rows)
agg = sim.groupby("k_benign")[["bias", "sd", "rmse", "ba_loss_pts", "ba_loss_p90_pts"]].median()
R["simulation"] = {"n_sim": NSIM, "by_k": agg.round(4).to_dict(orient="index"), "per_model": sim.round(4).to_dict(orient="records")}

# ------------------------------------------------------------ 4: ICC of scores within patients (one-way random effects)
def icc1(df):
    z = np.log(np.clip(df.prob, 1e-4, 1 - 1e-4) / (1 - np.clip(df.prob, 1e-4, 1 - 1e-4)))
    g = df.assign(z=z).groupby("patient").z; k = g.size(); n = len(k); N = k.sum()
    grand = df.assign(z=z).z.mean()
    msb = (k * (g.mean() - grand) ** 2).sum() / (n - 1)
    msw = ((df.assign(z=z).z - g.transform("mean")) ** 2).sum() / (N - n)
    k0 = (N - (k ** 2).sum() / N) / (n - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw)), float(k.mean())
icc_rows = []
for m in ORDER:
    for cls in (0, 1):
        d = runs[(runs.model == m) & (runs.split == "test") & (runs.y == cls)]
        d = d.assign(patient=d.fold.astype(str) + "|" + d.patient)
        icc, mbar = icc1(d); icc_rows.append({"model": m, "class": cls, "icc": icc, "images_per_patient": mbar,
                                               "design_effect": 1 + (mbar - 1) * icc})
icc = pd.DataFrame(icc_rows)
R["icc"] = {"median_icc_benign": float(icc[icc["class"] == 0].icc.median()), "median_icc_malignant": float(icc[icc["class"] == 1].icc.median()),
            "median_design_effect_benign": float(icc[icc["class"] == 0].design_effect.median()),
            "images_per_patient": float(icc.images_per_patient.mean()), "rows": icc.round(4).to_dict(orient="records")}
json.dump(R, open(OUT, "w"), indent=1)

# ------------------------------------------------------------ figure
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
for m in ORDER:
    s = sim[sim.model == m]
    ax[0].plot(s.k_benign, s.rmse, marker="o", ms=3, lw=1, label=m.replace(" (linear probe)", ""))
    ax[1].plot(s.k_benign, s.ba_loss_pts, marker="o", ms=3, lw=1)
ax[0].set_xlabel("Benign patients used to tune the threshold"); ax[0].set_ylabel("RMSE of Youden threshold")
ax[1].set_xlabel("Benign patients used to tune the threshold"); ax[1].set_ylabel("Balanced-accuracy loss vs. oracle (pts)")
for a in ax:
    a.axvspan(0.6, 4.4, color="#c8553d", alpha=0.08); a.grid(lw=0.3, alpha=0.5); a.set_xticks(K)
ax[0].legend(fontsize=6, frameon=False, ncol=1)
fig.tight_layout(); os.makedirs(os.path.dirname(FIG), exist_ok=True); fig.savefig(FIG)
print(json.dumps({k: v for k, v in R.items() if k in ("observed", "bootstrap")}, indent=1))
print(agg.round(3)); print(icc.groupby("class")[["icc", "design_effect"]].median())

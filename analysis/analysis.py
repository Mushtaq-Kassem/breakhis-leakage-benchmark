"""Compute every number, table and figure used in the manuscript from the saved run files."""
import glob, json, os
import numpy as np
import pandas as pd
from sklearn import metrics
from scipy import stats

RES = os.environ.get("RES", "/root/results2")
OUT = os.environ.get("OUT", "/root/paper/ms")
rng_seed = 51432
N_BOOT = 1000

runs = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{RES}/runs/*__fold*.csv")) if "history" not in p],
                 ignore_index=True)
test = runs[runs.split == "test"].copy()
val = runs[runs.split == "val"].copy()
FOLDS = sorted(test.fold.unique())

MODEL_ORDER = ["Baseline CNN", "ResNet-50", "EfficientNetV2-B0", "ConvNeXt-T", "ViT-S/16", "Swin-T", "Phikon (linear probe)"]
FAMILY = {"Baseline CNN": "CNN (scratch)", "ResNet-50": "CNN", "EfficientNetV2-B0": "CNN", "ConvNeXt-T": "CNN",
          "ViT-S/16": "Transformer", "Swin-T": "Transformer", "Phikon (linear probe)": "Pathology FM"}


def op_metrics(y, p, thr):
    y = np.asarray(y); p = np.asarray(p); pr = (p >= thr).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return {"AUC": metrics.roc_auc_score(y, p), "Acc": (tp + tn) / len(y),
            "BalAcc": 0.5 * (tp / (tp + fn) + tn / (tn + fp)), "Sens": tp / (tp + fn), "Spec": tn / (tn + fp),
            "F1": 2 * tp / (2 * tp + fp + fn), "Prec": tp / max(tp + fp, 1)}


def patient_auc(g):
    pg = g.groupby("patient").agg(y=("y", "first"), prob=("prob", "mean"))
    return metrics.roc_auc_score(pg.y, pg.prob)


def prr(g, thr):
    return g.assign(ok=((g.prob >= thr).astype(int) == g.y)).groupby("patient").ok.mean().mean()


def sel(exp, model, protocol, fold):
    return test[(test.experiment == exp) & (test.model == model) & (test.protocol == protocol) & (test.fold == fold)]


# ---------------------------------------------------------------- per-run metrics
rows = []
for (exp, model, protocol, fold), g in test.groupby(["experiment", "model", "protocol", "fold"]):
    thr_t = g.threshold.iloc[0]
    for rule, thr in [("0.5", 0.5), ("tuned", thr_t)]:
        m = op_metrics(g.y, g.prob, thr)
        rows.append({"experiment": exp, "model": model, "protocol": protocol, "fold": fold, "rule": rule, "thr": thr,
                     **m, "PatAUC": patient_auc(g), "PRR": prr(g, thr), "n_img": len(g), "n_pat": g.patient.nunique(),
                     "minutes": g.train_minutes.iloc[0], "epochs": g.epochs_run.iloc[0], "params": g.params_M.iloc[0]})
per = pd.DataFrame(rows)
per.to_csv(os.environ.get("PER_RUN", f"{OUT}/../per_run_metrics.csv"), index=False)
bench = per[per.experiment.isin(["benchmark", "foundation"]) & (per.protocol == "clean")]
leak = per[per.experiment == "leakage"]


# ---------------------------------------------------------------- bootstrap helpers
def _fast_auc(y, p):
    # Mann-Whitney AUC (ties averaged) - much faster than sklearn inside the bootstrap
    r = stats.rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _bal(y, p, thr):
    pr = p >= thr
    return 0.5 * ((pr & (y == 1)).sum() / (y == 1).sum() + ((~pr) & (y == 0)).sum() / (y == 0).sum())


def boot_joint(arms, stats_, n=N_BOOT, seed=rng_seed):
    """Global patient-cluster bootstrap that respects patients recurring across folds.
    Each iteration draws the set of unique patients (union over all folds and arms) once, with replacement;
    every fold and every arm then uses the same patient multiplicities. arms: list of {fold: df(patient, y, prob)}.
    stats_: one callable stat(y, p, fold) per arm. Returns array (n, n_arms) of fold-averaged statistics."""
    rng = np.random.default_rng(seed)
    U = sorted(set().union(*[set(df.patient) for arm in arms for df in arm.values()]))
    pos = {p: i for i, p in enumerate(U)}
    prep = [[(f, df.y.values.astype(int), df.prob.values, np.array([pos[p] for p in df.patient])) for f, df in arm.items()] for arm in arms]
    out = np.full((n, len(arms)), np.nan)
    for i in range(n):
        w = np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U))
        for a, arm in enumerate(prep):
            vals = []
            for f, y, p, pid in arm:
                rep = np.repeat(np.arange(len(y)), w[pid])
                if len(rep) == 0: continue
                yy = y[rep]
                if yy.min() == yy.max(): continue
                vals.append(stats_[a](yy, p[rep], f))
            out[i, a] = np.mean(vals)
    return out


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def p_two_sided(boot):
    return float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))


auc = lambda d: metrics.roc_auc_score(d.y, d.prob)
balacc05 = lambda d: metrics.balanced_accuracy_score(d.y, (d.prob >= 0.5).astype(int))
AUCs = lambda y, p, f=None: _fast_auc(y, p)
BAL05 = lambda y, p, f=None: _bal(y, p, 0.5)
R = {}  # all numbers used in the text

# ---------------------------------------------------------------- Experiment A: leakage
A = {}
for protocol in ["image_split", "test_selection", "clean"]:
    rule = "tuned" if protocol == "test_selection" else "0.5"     # leaky practice tunes on test
    d = leak[(leak.protocol == protocol) & (leak.rule == rule)]
    A[protocol] = {k: (d[k].mean(), d[k].std()) for k in ["AUC", "Acc", "BalAcc", "Sens", "Spec", "F1", "PatAUC", "PRR"]}
    A[protocol]["thr_range"] = (d.thr.min(), d.thr.max())
dclean_t = leak[(leak.protocol == "clean") & (leak.rule == "tuned")]
A["clean_tuned"] = {k: (dclean_t[k].mean(), dclean_t[k].std()) for k in ["AUC", "Acc", "BalAcc", "Sens", "Spec", "F1", "PatAUC", "PRR"]}
dts05 = leak[(leak.protocol == "test_selection") & (leak.rule == "0.5")]
A["test_selection_05"] = {k: (dts05[k].mean(), dts05[k].std()) for k in ["AUC", "Acc", "BalAcc", "Sens", "Spec"]}
R["leakage"] = A

# bootstrap CIs of the inflation (leaky - clean); image split is unpaired (different test sets)
LM = "EfficientNetV2-B0"
clean_f = {f: sel("leakage", LM, "clean", f) for f in FOLDS}
img_f = {f: sel("leakage", LM, "image_split", f) for f in FOLDS}
ts_f = {f: sel("leakage", LM, "test_selection", f) for f in FOLDS}
bj = boot_joint([img_f, clean_f], [AUCs, AUCs], seed=1)
d_img = bj[:, 0] - bj[:, 1]
R["leak_inflation_auc_image"] = (float(np.mean([auc(img_f[f]) for f in FOLDS]) - np.mean([auc(clean_f[f]) for f in FOLDS])), *ci(d_img), p_two_sided(d_img))
bj = boot_joint([img_f, clean_f], [BAL05, BAL05], seed=3)
d_bal = bj[:, 0] - bj[:, 1]
R["leak_inflation_balacc_image"] = (A["image_split"]["BalAcc"][0] - A["clean"]["BalAcc"][0], *ci(d_bal), p_two_sided(d_bal))
# test-selection vs clean: same test patients (except excluded patient) -> paired on common images
common, common_c = {}, {}
for f in FOLDS:
    m = ts_f[f][["name", "patient", "y", "prob", "threshold"]].merge(clean_f[f][["name", "prob"]], on="name", suffixes=("", "_c"))
    common[f] = m
    common_c[f] = m[["name", "patient", "y"]].assign(prob=m["prob_c"])
R["leak_ts_auc_obs"] = float(np.mean([auc(common[f]) - auc(common_c[f]) for f in FOLDS]))
bj = boot_joint([common, common_c], [AUCs, AUCs], seed=5); bts = bj[:, 0] - bj[:, 1]
R["leak_ts_auc"] = (R["leak_ts_auc_obs"], *ci(bts), p_two_sided(bts))
thr_ts = {f: common[f].threshold.iloc[0] for f in FOLDS}
obs_bal = float(np.mean([_bal(common[f].y.values, common[f].prob.values, thr_ts[f]) - _bal(common[f].y.values, common_c[f].prob.values, 0.5) for f in FOLDS]))
bj = boot_joint([common, common_c], [lambda y, p, f: _bal(y, p, thr_ts[f]), BAL05], seed=6)
bts2 = bj[:, 0] - bj[:, 1]
# early-stopping-only effect (P2 evaluated at 0.5) vs clean
obs_es = float(np.mean([_bal(common[f].y.values, common[f].prob.values, 0.5) - _bal(common[f].y.values, common_c[f].prob.values, 0.5) for f in FOLDS]))
bj = boot_joint([common, common_c], [BAL05, BAL05], seed=7); bes = bj[:, 0] - bj[:, 1]
R["leak_ts_balacc_earlystop_only"] = (obs_es, *ci(bes), p_two_sided(bes))
R["leak_ts_balacc"] = (obs_bal, *ci(bts2), p_two_sided(bts2))

# ---------------------------------------------------------------- Experiment B/C: benchmark
B = {}
for model in MODEL_ORDER:
    d05 = bench[(bench.model == model) & (bench.rule == "0.5")]
    dt = bench[(bench.model == model) & (bench.rule == "tuned")]
    frames = {f: test[(test.model == model) & (test.protocol == "clean") & test.experiment.isin(["benchmark", "foundation"]) & (test.fold == f)] for f in FOLDS}
    bauc = boot_joint([frames], [AUCs], seed=10 + MODEL_ORDER.index(model))[:, 0]
    B[model] = {**{k: (d05[k].mean(), d05[k].std()) for k in ["AUC", "Acc", "BalAcc", "Sens", "Spec", "F1", "PatAUC", "PRR"]},
                "AUC_CI": ci(bauc),
                "tuned": {k: (dt[k].mean(), dt[k].std()) for k in ["BalAcc", "Sens", "Spec"]},
                "thr_range": (dt.thr.min(), dt.thr.max()),
                "params": d05.params.iloc[0], "minutes": d05.minutes.mean(), "epochs": d05.epochs.mean(),
                "fold_auc": d05.sort_values("fold").AUC.tolist()}
R["bench"] = B

# paired bootstrap vs best (by mean AUC) and vs EfficientNetV2-B0 for baseline
best = max(MODEL_ORDER, key=lambda m: B[m]["AUC"][0])
R["best"] = best
def frames_for(model):
    return {f: test[(test.model == model) & (test.protocol == "clean") & test.experiment.isin(["benchmark", "foundation"]) & (test.fold == f)].reset_index(drop=True) for f in FOLDS}
def aligned(a_model, b_model):
    fa, fb = frames_for(a_model), frames_for(b_model)
    out_a, out_b = {}, {}
    for f in FOLDS:
        m = fa[f][["name", "patient", "y", "prob"]].merge(fb[f][["name", "prob"]], on="name", suffixes=("", "_b"))
        out_a[f] = m[["name", "patient", "y", "prob"]]
        out_b[f] = m[["name", "patient", "y"]].assign(prob=m["prob_b"])
    return out_a, out_b
SIG = {}
for model in MODEL_ORDER:
    if model == best:
        continue
    fa, fb = aligned(best, model)
    obs = float(np.mean([auc(fa[f]) - auc(fb[f]) for f in FOLDS]))
    bj = boot_joint([fa, fb], [AUCs, AUCs], seed=100 + MODEL_ORDER.index(model)); bs = bj[:, 0] - bj[:, 1]
    obs_b = float(np.mean([balacc05(fa[f]) - balacc05(fb[f]) for f in FOLDS]))
    bj = boot_joint([fa, fb], [BAL05, BAL05], seed=200 + MODEL_ORDER.index(model)); bs_b = bj[:, 0] - bj[:, 1]
    SIG[model] = {"dAUC": obs, "dAUC_CI": ci(bs), "p_AUC": p_two_sided(bs),
                  "dBal": obs_b, "dBal_CI": ci(bs_b), "p_Bal": p_two_sided(bs_b)}
R["sig_vs_best"] = SIG
# pretrained CNNs vs transformers (pooled family means per fold) and baseline vs EffNet
fam_auc = bench[bench.rule == "0.5"].assign(fam=lambda d: d.model.map(FAMILY)).groupby(["fam", "fold"]).AUC.mean().unstack(0)
R["family_auc"] = {c: (fam_auc[c].mean(), fam_auc[c].std()) for c in fam_auc.columns}

# Friedman test across folds (AUC) and mean ranks
auc_mat = bench[bench.rule == "0.5"].pivot_table(index="fold", columns="model", values="AUC")[MODEL_ORDER]
fr = stats.friedmanchisquare(*[auc_mat[m].values for m in MODEL_ORDER])
ranks = auc_mat.rank(axis=1, ascending=False).mean()
R["friedman"] = {"chi2": float(fr.statistic), "p": float(fr.pvalue), "ranks": ranks.to_dict()}
pre = [m for m in MODEL_ORDER if m != "Baseline CNN"]
fr2 = stats.friedmanchisquare(*[auc_mat[m].values for m in pre])
R["friedman_pretrained"] = {"chi2": float(fr2.statistic), "p": float(fr2.pvalue)}

# per magnification (AUC and BalAcc@0.5), mean over folds
MAG = {}
for model in MODEL_ORDER:
    g = test[(test.model == model) & (test.protocol == "clean") & test.experiment.isin(["benchmark", "foundation"])]
    MAG[model] = {int(mg): (np.mean([auc(d[d.fold == f]) for f in FOLDS]),
                            np.mean([balacc05(d[d.fold == f]) for f in FOLDS])) for mg, d in g.groupby("mag")}
R["mag"] = MAG

# per subtype recall @0.5 (fraction of images of that subtype classified correctly), mean over folds
SUB = {}
for model in MODEL_ORDER:
    g = test[(test.model == model) & (test.protocol == "clean") & test.experiment.isin(["benchmark", "foundation"])]
    g = g.assign(ok=((g.prob >= 0.5).astype(int) == g.y))
    SUB[model] = g.groupby(["subtype", "fold"]).ok.mean().groupby("subtype").mean().to_dict()
R["subtype"] = SUB
R["subtype_counts"] = test[(test.model == "EfficientNetV2-B0") & (test.experiment == "benchmark")].groupby("subtype").agg(
    imgs=("name", "size"), pats=("patient", "nunique")).to_dict()

# ---------------------------------------------------------------- split description
SPL = {}
for f in FOLDS:
    v = val[(val.model == "EfficientNetV2-B0") & (val.experiment == "benchmark") & (val.fold == f)]
    t = test[(test.model == "EfficientNetV2-B0") & (test.experiment == "benchmark") & (test.fold == f)]
    tso = test[(test.experiment == "leakage") & (test.protocol == "test_selection") & (test.fold == f)]
    SPL[f] = {"val_img": len(v), "val_pat": v.patient.nunique(), "val_ben_pat": v[v.y == 0].patient.nunique(),
              "test_img": len(t), "test_pat": t.patient.nunique(), "test_ben_pat": t[t.y == 0].patient.nunique(),
              "test_mal_frac": t.y.mean(), "official_test_img": len(tso), "official_test_pat": tso.patient.nunique(),
              "excluded": sorted(set(tso.patient) - set(t.patient)),
              "excluded_img": len(tso) - len(t)}
R["splits"] = SPL
R["total_minutes"] = float(runs.drop_duplicates(["experiment", "model", "protocol", "fold"]).train_minutes.sum())
R["minutes_by_model"] = per[(per.rule == "0.5") & per.experiment.isin(["benchmark"])].groupby("model").minutes.mean().to_dict()


# ---------------------------------------------------------------- Experiment A2: patient-overlap ablation (P1b vs P3 on identical images)
if (test.protocol == "patient_overlap").any():
    ov_f = {f: sel("leakage", LM, "patient_overlap", f) for f in FOLDS if len(sel("leakage", LM, "patient_overlap", f))}
    pa, pc_ = {}, {}
    for f, d in ov_f.items():
        m = d[["name", "patient", "y", "prob"]].merge(clean_f[f][["name", "prob"]], on="name", suffixes=("", "_c"))
        pa[f] = m[["name", "patient", "y", "prob"]]; pc_[f] = m[["name", "patient", "y"]].assign(prob=m["prob_c"])
    obs_auc = float(np.mean([auc(pa[f]) - auc(pc_[f]) for f in pa]))
    obs_ba = float(np.mean([balacc05(pa[f]) - balacc05(pc_[f]) for f in pa]))
    bj = boot_joint([pa, pc_], [AUCs, AUCs], seed=21); d1 = bj[:, 0] - bj[:, 1]
    bj = boot_joint([pa, pc_], [BAL05, BAL05], seed=22); d2 = bj[:, 0] - bj[:, 1]
    R["overlap_ablation"] = {"dAUC": (obs_auc, *ci(d1), p_two_sided(d1)), "dBA": (obs_ba, *ci(d2), p_two_sided(d2)),
                             "AUC_overlap": float(np.mean([auc(pa[f]) for f in pa])), "AUC_clean_same": float(np.mean([auc(pc_[f]) for f in pa])),
                             "BA_overlap": float(np.mean([balacc05(pa[f]) for f in pa])), "BA_clean_same": float(np.mean([balacc05(pc_[f]) for f in pa])),
                             "n_folds": len(pa), "n_img_per_fold": float(np.mean([len(pa[f]) for f in pa]))}
    d = leak[(leak.protocol == "patient_overlap") & (leak.rule == "0.5")]
    A["patient_overlap"] = {k: (d[k].mean(), d[k].std()) for k in ["AUC", "Acc", "BalAcc", "Sens", "Spec", "F1", "PatAUC", "PRR"]}
    # P3 (clean) model evaluated on the same held-out half as P1b: the baseline of the paired P1b contrast
    rows = []
    for f in pc_:
        g = pc_[f]; m_ = op_metrics(g.y, g.prob, 0.5); m_["PatAUC"] = patient_auc(g); rows.append(m_)
    rows = pd.DataFrame(rows)
    A["clean_half"] = {k: (float(rows[k].mean()), float(rows[k].std())) for k in ["AUC", "Acc", "BalAcc", "Sens", "Spec", "F1", "PatAUC"]}

# ---------------------------------------------------------------- Experiment E: BACH external validation
ext_path = os.path.join(RES, "external", "bach_predictions.csv")
if os.path.exists(ext_path):
    ex = pd.read_csv(ext_path)
    EXT = {}
    rng = np.random.default_rng(31)
    for (m, sc), g in ex.groupby(["model", "scale"]):
        y, p = g.y.values.astype(int), g.prob.values
        boots = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max(): boots.append(_fast_auc(y[i], p[i]))
        nb = g[g.cls != "Normal"]
        pm = (g.prob >= 0.5).groupby(g.cls).mean().to_dict()
        EXT[f"{m}|{int(sc)}"] = {"AUC": _fast_auc(y, p), "AUC_CI": ci(np.array(boots)), "BalAcc": _bal(y, p, 0.5),
                                  "Sens": float(((p >= 0.5) & (y == 1)).sum() / (y == 1).sum()),
                                  "Spec": float(((p < 0.5) & (y == 0)).sum() / (y == 0).sum()),
                                  "AUC_noNormal": _fast_auc(nb.y.values.astype(int), nb.prob.values), "pred_mal": pm,
                                  "n": int(len(g))}
    R["external"] = EXT
    R["external_counts"] = ex[ex.model == ex.model.iloc[0]].drop_duplicates("name").cls.value_counts().to_dict()

# ---------------------------------------------------------------- calibration (clean protocol, image level)
def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))
CAL = {}
for model in MODEL_ORDER:
    fr_ = frames_for(model)
    br = [metrics.brier_score_loss(fr_[f].y, fr_[f].prob) for f in FOLDS]
    ec = [ece(fr_[f].y.values, fr_[f].prob.values) for f in FOLDS]
    CAL[model] = {"Brier": (float(np.mean(br)), float(np.std(br, ddof=1))), "ECE": (float(np.mean(ec)), float(np.std(ec, ddof=1)))}
R["calibration"] = CAL

# ---------------------------------------------------------------- patient-level operating metrics with global bootstrap
def patient_frame(df):
    g = df.groupby("patient").agg(y=("y", "first"), prob=("prob", "mean")).reset_index()
    return g
PAT = {}
for model in MODEL_ORDER:
    fr_ = {f: patient_frame(d) for f, d in frames_for(model).items()}
    rows_ = []
    for f, g in fr_.items():
        pr = (g.prob >= 0.5).astype(int)
        rows_.append({"AUC": metrics.roc_auc_score(g.y, g.prob), "Sens": ((pr == 1) & (g.y == 1)).sum() / (g.y == 1).sum(),
                      "Spec": ((pr == 0) & (g.y == 0)).sum() / (g.y == 0).sum(), "n_pat": len(g), "n_ben": int((g.y == 0).sum())})
    d = pd.DataFrame(rows_); d["BalAcc"] = (d.Sens + d.Spec) / 2
    b = boot_joint([fr_], [AUCs], seed=300 + MODEL_ORDER.index(model))[:, 0]
    bb = boot_joint([fr_], [BAL05], seed=400 + MODEL_ORDER.index(model))[:, 0]
    PAT[model] = {k: (float(d[k].mean()), float(d[k].std())) for k in ["AUC", "Sens", "Spec", "BalAcc"]}
    PAT[model]["AUC_CI"] = ci(b); PAT[model]["BalAcc_CI"] = ci(bb)
R["patient_level"] = PAT

# ---------------------------------------------------------------- identifier 14-13412: effect of exclusion on the same (P2) model
EX = {}
for f in FOLDS:
    t = ts_f[f]
    if t.patient.astype(str).str.contains("13412").any():
        keep = t[~t.patient.astype(str).str.contains("13412")]
        EX[f] = {"AUC_with": auc(t), "AUC_without": auc(keep), "BA05_with": balacc05(t), "BA05_without": balacc05(keep), "n_removed": len(t) - len(keep)}
R["id13412_effect"] = EX

# ---------------------------------------------------------------- run accounting
acc_rows = []
for (exp, model, protocol), g in test.groupby(["experiment", "model", "protocol"]):
    acc_rows.append({"experiment": exp, "model": model, "protocol": protocol, "folds": g.fold.nunique()})
R["accounting"] = acc_rows

def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if hasattr(o, "item"): return o.item()
    return o
json.dump(_clean(R), open(os.environ.get("NUMBERS", f"{OUT}/../numbers.json"), "w"), indent=1, default=str)
print(json.dumps(_clean({k: R[k] for k in ["leak_inflation_auc_image", "leak_inflation_balacc_image", "leak_ts_auc", "leak_ts_balacc", "leak_ts_balacc_earlystop_only", "best", "friedman", "friedman_pretrained", "calibration", "patient_level", "id13412_effect"]}), indent=1, default=str))
for m in MODEL_ORDER:
    b = B[m]; print(f"{m:24s} AUC {b['AUC'][0]:.3f}±{b['AUC'][1]:.3f} CI[{b['AUC_CI'][0]:.3f},{b['AUC_CI'][1]:.3f}] Bal {b['BalAcc'][0]:.3f} Sens {b['Sens'][0]:.3f} Spec {b['Spec'][0]:.3f} PatAUC {b['PatAUC'][0]:.3f} min {b['minutes']:.1f} ep {b['epochs']:.1f}")
for m, s in SIG.items():
    print(f"{best} vs {m:22s} dAUC {s['dAUC']:+.3f} [{s['dAUC_CI'][0]:+.3f},{s['dAUC_CI'][1]:+.3f}] p={s['p_AUC']:.3f} | dBal {s['dBal']:+.3f} [{s['dBal_CI'][0]:+.3f},{s['dBal_CI'][1]:+.3f}] p={s['p_Bal']:.3f}")
print(pd.DataFrame(SPL).T.to_string())
print(pd.DataFrame(SUB).round(3).to_string())
print(json.dumps(R["subtype_counts"], indent=0))

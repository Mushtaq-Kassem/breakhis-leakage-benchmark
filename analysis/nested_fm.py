"""Nested patient-grouped threshold selection for the four foundation-model linear probes (CPU only).
Reconstructs each fold's clean training pool from the saved runs, verifies it by refitting the outer probe,
then estimates the Youden threshold on pooled 3-fold out-of-fold predictions of the training patients."""
import glob, json, os, re
import numpy as np, pandas as pd
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
REV = os.environ.get("REV", "/root/rev_in/extracted"); OUT = "/root/paper/revision"; SEED = 51432
FMS = {"phikon": "Phikon (linear probe)", "phikon_v2": "Phikon-v2 (linear probe)", "uni": "UNI (linear probe)", "conch": "CONCH (linear probe)"}
pat = lambda n: re.match(r"SOB_[BM]_[A-Z]+-(.+)-\d+-\d+\.\w+$", n).group(1)
def youden(y, p):
    fpr, tpr, thr = metrics.roc_curve(y, p); return float(np.clip(thr[np.argmax(tpr - fpr)], 0.01, 0.99))
def bal(y, p, t):
    pr = p >= t; return 0.5 * ((pr & (y == 1)).sum() / (y == 1).sum() + ((~pr) & (y == 0)).sum() / (y == 0).sum())
AUD = pd.read_csv(os.environ.get("AUDIT", "/root/results2/tables/audit_14-13412.csv"))
rows = []
for fm, lab in FMS.items():
    z = np.load(f"{REV}/features_{fm}.npz", allow_pickle=True)
    names = np.array(z["names"]); X = z["X"]; idx = {n: i for i, n in enumerate(names)}
    allimg = pd.DataFrame({"name": names, "patient": [pat(n) for n in names], "y": [int(n.split("_")[1] == "M") for n in names]})
    for fold in range(1, 6):
        r = pd.read_csv(glob.glob(f"{REV}/runs/foundation__{re.sub('[^0-9A-Za-z]', '_', lab)}__clean__fold{fold}.csv")[0])
        va, te = r[r.split == "val"], r[r.split == "test"]; C = float(r.C.iloc[0])
        test_pat = set(te.patient)
        pool = allimg[~allimg.patient.isin(test_pat)]
        # identifier 14-13412: keep exactly the images that the official fold file lists in the training partition
        tr13 = set(AUD[(AUD.fold == fold) & (AUD.grp == "train")].name)
        pool = pool[(pool.patient != "14-13412") | pool.name.isin(tr13)]
        tr = pool[~pool.name.isin(set(va.name))]
        sc = StandardScaler().fit(X[[idx[n] for n in tr.name]])
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(sc.transform(X[[idx[n] for n in tr.name]]), tr.y)
        p_chk = clf.predict_proba(sc.transform(X[[idx[n] for n in te.name]]))[:, 1]
        chk = float(np.abs(p_chk - te.prob.values).max())
        oof = np.zeros(len(pool)); pool = pool.reset_index(drop=True)
        for itr, iho in StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(pool, pool.y, groups=pool.patient):
            a, b = pool.iloc[itr], pool.iloc[iho]
            s2 = StandardScaler().fit(X[[idx[n] for n in a.name]])
            c2 = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(s2.transform(X[[idx[n] for n in a.name]]), a.y)
            oof[iho] = c2.predict_proba(s2.transform(X[[idx[n] for n in b.name]]))[:, 1]
        t_n = youden(pool.y.values, oof); t_v = float(te.threshold.iloc[0]); t_o = youden(te.y.values, te.prob.values)
        y, p = te.y.values, te.prob.values
        row = {"model": lab, "fold": fold, "refit_maxdiff": chk, "pool_patients": pool.patient.nunique(),
               "pool_benign": pool[pool.y == 0].patient.nunique(), "t_nested": t_n, "t_val": t_v, "t_oracle": t_o}
        for k, t in [("nested", t_n), ("val", t_v), ("fixed05", 0.5), ("oracle", t_o)]:
            row[f"BalAcc_{k}"] = bal(y, p, t); row[f"Spec_{k}"] = float((p[y == 0] < t).mean()); row[f"Sens_{k}"] = float((p[y == 1] >= t).mean())
        rows.append(row)
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/nested_threshold_fm.csv", index=False)
pd.set_option("display.width", 250)
print(D[["model", "fold", "refit_maxdiff", "pool_patients", "pool_benign", "t_nested", "t_val", "t_oracle", "BalAcc_nested", "BalAcc_val", "BalAcc_fixed05", "BalAcc_oracle"]].round(3))
S = {}
for m, g in D.groupby("model"):
    S[m] = {k: [float(g[k].mean()), float(g[k].std(ddof=1))] for k in g.columns if k.startswith(("BalAcc", "Spec", "Sens"))}
    S[m]["abs_err_nested"] = float((g.t_nested - g.t_oracle).abs().mean()); S[m]["abs_err_val"] = float((g.t_val - g.t_oracle).abs().mean())
    S[m]["abs_err_fixed"] = float((0.5 - g.t_oracle).abs().mean())
    S[m]["t_nested_range"] = [float(g.t_nested.min()), float(g.t_nested.max())]; S[m]["t_val_range"] = [float(g.t_val.min()), float(g.t_val.max())]
json.dump(S, open(f"{OUT}/nested_threshold_fm.json", "w"), indent=1)
for m, v in S.items():
    print(m, {k: (round(x[0] * 100, 1), round(x[1] * 100, 1)) for k, x in v.items() if k.startswith("BalAcc") or k.startswith("Spec")},
          "err n/v/f", round(v["abs_err_nested"], 3), round(v["abs_err_val"], 3), round(v["abs_err_fixed"], 3), v["t_nested_range"], v["t_val_range"])

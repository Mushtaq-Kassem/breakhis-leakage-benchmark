"""LaTeX tables and figure for the revision (Access-2026-53682), generated from revision/revision_numbers.json
and the per-instance CSVs written by analysis_revision.py. Output: ms/tables/*.tex, ms/figs/fig_bach_allfolds.pdf,
supp/tables/*.tex."""
import json, os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn import metrics

ROOT = "/root/paper"; REV = os.environ.get("REV", "/root/rev_in/extracted")
R = json.load(open(f"{ROOT}/revision/revision_numbers.json"))
R2 = json.load(open(f"{ROOT}/revision/revision_numbers2.json"))
NF = json.load(open(f"{ROOT}/revision/nested_threshold_fm.json"))
N = json.load(open(f"{ROOT}/numbers.json"))
T = f"{ROOT}/ms/tables"; ST = f"{ROOT}/supp/tables"; os.makedirs(ST, exist_ok=True)
TRAINED = ["Baseline CNN", "ResNet-50", "EfficientNetV2-B0", "ConvNeXt-T", "ViT-S/16", "Swin-T"]
FMS = ["Phikon (linear probe)", "Phikon-v2 (linear probe)", "UNI (linear probe)", "CONCH (linear probe)"]
SHORT = {m: m.replace(" (linear probe)", "$^{\\dagger}$") for m in TRAINED + FMS}
PLAIN = {m: m.replace(" (linear probe)", "") for m in TRAINED + FMS}

def f3(x): return f"{x:.3f}"
def sgn(x, d=3): return ("+" if x >= 0 else "$-$") + f"{abs(x):.{d}f}"
def ci3(c): return f"[{f3(c[0])}, {f3(c[1])}]"
def cis(c, d=3, s=1): return f"[{sgn(c[0]*s, d)}, {sgn(c[1]*s, d)}]"
def pv(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
def w(path, rows): open(path, "w").write("\n".join(rows) + "\n"); print("wrote", path)

# ---------------------------------------------------------------- 1. training variance + combined CIs (main text)
tv, cc, cmp_ = R["training_variance"], R["combined_ci_auc"], R["combined_vs_best"]
best = cmp_["best"]; rows = []
for m in TRAINED + FMS:
    v = tv[m]; c = cmp_["comparisons"].get(m)
    rng = v["five_fold_mean_auc_range_over_seeds"]
    rng_s = f"{f3(rng[0])}--{f3(rng[1])}" if v["n_seeds"] > 1 else "--"
    sd_s = f"{v['sd_seed_within_fold_auc']:.3f}" if v["n_seeds"] > 1 else "0"
    share = f"{100 * v['share_training_variance']:.0f}" if v["n_seeds"] > 1 else "0"
    d = f"{sgn(c['dAUC'])} & {cis(c['CI'])} & {c['p_holm']:.2f}" if c else "-- & -- & --"
    rows.append(f"{SHORT[m]} & {v['n_seeds']} & {f3(v['auc_mean'])} & {ci3(cc[m])} & {sd_s} & {v['sd_between_fold_auc']:.3f} & {share} & {rng_s} & {d} \\\\")
    if m == "Swin-T": rows.append("\\hline")
w(f"{T}/seeds.tex", rows)

# ---------------------------------------------------------------- 2. foundation models (BreakHis + BACH)
fm_runs = pd.concat([pd.read_csv(f) for f in glob.glob(f"{REV}/runs/foundation__*clean__fold*.csv") if not f.endswith("_history.csv")])
fm_runs = fm_runs[fm_runs.split == "test"]
INFO = {"Phikon (linear probe)": ("ViT-B/16", "iBOT", "40 M tiles (TCGA)", 768),
        "Phikon-v2 (linear probe)": ("ViT-L/16", "DINOv2", "460 M tiles (100+ cohorts)", 1024),
        "UNI (linear probe)": ("ViT-L/16", "DINOv2", "100 M tiles (100k WSIs)", 1024),
        "CONCH (linear probe)": ("ViT-B/16", "CoCa", "1.17 M image--caption pairs", 512)}
ext = R2["external_balanced"]; fmx = {}
rows = []
for m in FMS:
    g = fm_runs[fm_runs.model == m]; ss = []
    for f, d in g.groupby("fold"):
        y, p = d.y.values, d.prob.values; pr = p >= 0.5
        ss.append({"sens": pr[y == 1].mean(), "spec": (~pr)[y == 0].mean()})
    ss = pd.DataFrame(ss); fmx[m] = ss
    fr = R["foundation_models"][m]; a, s, pre, dim = INFO[m]
    rows.append(f"{PLAIN[m]} & {a} & {s} & {pre} & {dim} & {fr['AUC'][0]:.3f} $\\pm$ {fr['AUC'][1]:.3f} & {100*fr['BalAcc'][0]:.1f} & "
                f"{100*ss.spec.mean():.1f} $\\pm$ {100*ss.spec.std(ddof=1):.1f} & {fr['PatAUC'][0]:.3f} & "
                f"{ext[m + '|224']['AUC_mean']:.3f} & {ext[m + '|448']['AUC_mean']:.3f} \\\\")
w(f"{T}/fm.tex", rows)

# ---------------------------------------------------------------- 3. BACH, all folds and seeds (primary scale)
rows = []
for m in TRAINED + FMS:
    e = dict(ext[m + "|224"])
    f2 = f"{e['fold2_primary_AUC']:.3f} ({e['fold2_primary_percentile']:.0f})" if e["fold2_primary_AUC"] is not None else "--"
    rows.append(f"{SHORT[m]} & {e['n_instances']} & {e['AUC_mean']:.3f} $\\pm$ {e['AUC_sd']:.3f} & {e['AUC_min']:.3f}--{e['AUC_max']:.3f} & "
                f"{e['ensemble_AUC']:.3f} & {ci3(e['ensemble_AUC_CI'])} & {100*e['Sens_mean']:.1f} & {100*e['Spec_mean']:.1f} & "
                f"{100*e['Spec_range'][0]:.1f}--{100*e['Spec_range'][1]:.1f} & {f2} \\\\")
    if m == "Swin-T": rows.append("\\hline")
w(f"{T}/external_allfolds.tex", rows)

# ---------------------------------------------------------------- 4. leakage at all magnifications
L = R["low_magnification"]; M = L["main_200_400"]; P = L["protocols"]; lk = N["leakage"]
rows = []
def lrow(mag, contrast, auc, ba):
    return f"{mag} & {contrast} & {sgn(auc[0])} & {cis(auc[1:3])} & {pv(auc[3])} & {sgn(100*ba[0], 1)} & {cis([100*ba[1], 100*ba[2]], 1)} & {pv(ba[3])} \\\\"
rows.append(lrow("200$\\times$/400$\\times$", "P1 $-$ P3", M["P1_minus_P3_AUC"], M["P1_minus_P3_BalAcc"]))
rows.append(lrow("", "P1b $-$ P3 (same images)", M["P1b_minus_P3_AUC"], M["P1b_minus_P3_BalAcc"]))
def tri(k): x = L[k]; return [x["est"], x["CI"][0], x["CI"][1], x["p"]]
rows.append(lrow("40$\\times$/100$\\times$", "P1 $-$ P3", tri("P1_minus_P3_AUC"), tri("P1_minus_P3_BalAcc")))
rows.append(lrow("", "P1b $-$ P3 (same images)", tri("P1b_minus_P3_same_images_AUC"), tri("P1b_minus_P3_same_images_BalAcc")))
w(f"{T}/lowmag.tex", rows)

# ---------------------------------------------------------------- 5. nested threshold selection
nt = R["nested_threshold"]; pf = pd.DataFrame(nt["per_fold"])
rows = []
for key, lab, trng in [("fixed05", "Fixed 0.5 (pre-specified)", "0.50"),
                       ("val", "Youden on validation set (10--11 patients)", f"{nt['t_val_range'][0]:.2f}--{nt['t_val_range'][1]:.2f}"),
                       ("nested", "Youden on nested OOF predictions (53--54 patients)", f"{nt['t_nested_range'][0]:.2f}--{nt['t_nested_range'][1]:.2f}"),
                       ("oracle", "Youden on the test set (reference only)", f"{pf.t_oracle.min():.2f}--{pf.t_oracle.max():.2f}")]:
    err = {"fixed05": (pf.t_oracle - 0.5).abs().mean(), "val": nt["abs_err_val"], "nested": nt["abs_err_nested"], "oracle": 0.0}[key]
    rows.append(f"{lab} & {trng} & {100*pf['BalAcc_'+key].mean():.1f} $\\pm$ {100*pf['BalAcc_'+key].std(ddof=1):.1f} & "
                f"{100*pf['Sens_'+key].mean():.1f} $\\pm$ {100*pf['Sens_'+key].std(ddof=1):.1f} & "
                f"{100*pf['Spec_'+key].mean():.1f} $\\pm$ {100*pf['Spec_'+key].std(ddof=1):.1f} & {err:.3f} \\\\")
w(f"{T}/nested.tex", rows)

# ---------------------------------------------------------------- supplementary tables
per = pd.read_csv(f"{ROOT}/revision/per_instance_breakhis.csv")
rows = []
for m in TRAINED:
    for s in sorted(per[per.model == m].seed.unique()):
        g = per[(per.model == m) & (per.seed == s)].sort_values("fold")
        rows.append(f"{m if s == sorted(per[per.model == m].seed.unique())[0] else ''} & {s} & " + " & ".join(f"{a:.3f}" for a in g.AUC) + f" & {g.AUC.mean():.3f} \\\\")
    rows.append("\\hline")
for m in FMS:
    g = per[per.model == m].sort_values("fold")
    rows.append(f"{PLAIN[m]} & -- & " + " & ".join(f"{a:.3f}" for a in g.AUC) + f" & {g.AUC.mean():.3f} \\\\")
w(f"{ST}/seed_folds.tex", rows)

pb = pd.read_csv(f"{ROOT}/revision/per_instance_bach_balanced.csv"); pb = pb[pb.scale == 224]
P0 = pd.read_csv("/root/results2/external/bach_predictions.csv")
rows = []
for m in TRAINED + FMS:
    g = pb[pb.model == m]
    for s in sorted(g.seed.unique()):
        gs = g[g.seed == s].set_index("fold").AUC
        cells = [f"{gs[f]:.3f}" if f in gs.index else "--" for f in range(1, 6)]
        rows.append(f"{PLAIN[m] if s == sorted(g.seed.unique())[0] else ''} & {s if s else '--'} & " + " & ".join(cells) + " \\\\")
    rows.append("\\hline")
w(f"{ST}/bach_folds.tex", rows[:-1])

rows = []
for _, r in pf.iterrows():
    rows.append(f"{int(r.fold)} & {int(r.oof_patients)} ({int(r.oof_benign_patients)}) & {int(r.val_benign_patients)} & {r.oof_auc:.3f} & "
                f"{r.t_val:.2f} & {r.t_nested:.2f} & {r.t_oracle:.2f} & {100*r.BalAcc_val:.1f} & {100*r.BalAcc_nested:.1f} & {100*r.BalAcc_fixed05:.1f} \\\\")
w(f"{ST}/nested_folds.tex", rows)

rows = []
for prot, lab in [("image_split", "P1 image-level"), ("patient_overlap", "P1b overlap ablation"), ("clean", "P3 clean")]:
    x = P[prot]
    rows.append(f"{lab} & {x['AUC'][0]:.3f} $\\pm$ {x['AUC'][1]:.3f} & {100*x['BalAcc'][0]:.1f} $\\pm$ {100*x['BalAcc'][1]:.1f} & {x['PatAUC'][0]:.3f} $\\pm$ {x['PatAUC'][1]:.3f} \\\\")
w(f"{ST}/lowmag_protocols.tex", rows)

# ---------------------------------------------------------------- figure: BACH across folds and seeds
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), sharey=True)
models = TRAINED + FMS; ypos = np.arange(len(models))[::-1]
col = {m: ("#7a7a7a" if m == "Baseline CNN" else "#2b6cb0" if m in ["ResNet-50", "EfficientNetV2-B0", "ConvNeXt-T"] else
           "#2f855a" if m in ["ViT-S/16", "Swin-T"] else "#c05621") for m in models}
rng = np.random.default_rng(0)
for ax, key, lab in [(axes[0], "AUC", "BACH AUC (short side 224 px)"), (axes[1], "Spec", "BACH specificity at 0.5")]:
    for y0, m in zip(ypos, models):
        g = pb[pb.model == m]
        ax.scatter(g[key], y0 + rng.uniform(-0.18, 0.18, len(g)), s=10, color=col[m], alpha=0.65, lw=0)
        ax.scatter([g[key].mean()], [y0], marker="D", s=26, color=col[m], edgecolor="black", lw=0.6, zorder=3)
        o = P0[(P0.model == m) & (P0.scale == 224)]
        if len(o):
            yo, po = o.y.values, o.prob.values
            v = metrics.roc_auc_score(yo, po) if key == "AUC" else float((po[yo == 0] < 0.5).mean())
            ax.scatter([v], [y0], marker="o", s=42, facecolor="none", edgecolor="black", lw=0.8, zorder=4)
    ax.set_xlabel(lab, fontsize=8); ax.tick_params(labelsize=7); ax.grid(axis="x", alpha=0.3)
    ax.axhline(len(FMS) - 0.5, color="black", lw=0.5, ls=":")
axes[0].axvline(0.5, color="grey", lw=0.6, ls="--")
axes[0].set_yticks(ypos); axes[0].set_yticklabels([PLAIN[m] for m in models], fontsize=7)
axes[1].set_xlim(-0.03, 1.0)
fig.tight_layout()
for ext_ in ("pdf", "png"): fig.savefig(f"{ROOT}/ms/figs/fig_bach_allfolds.{ext_}", dpi=300)
print("figure written")

# ---------------------------------------------------------------- additional supplementary tables (second revision round)
rows = []
for m in FMS:
    rows.append(f"{PLAIN[m]} & " + " & ".join(f"{ext[f'{m}|{sc}']['AUC_mean']:.3f} $\\pm$ {ext[f'{m}|{sc}']['AUC_sd']:.3f}" for sc in (224, 336, 448, 672))
                + " & " + " & ".join(f"{100*ext[f'{m}|{sc}']['Spec_mean']:.1f}" for sc in (224, 448)) + " \\\\")
w(f"{ST}/fm_bach_scales.tex", rows)
rows = []
for m in FMS:
    v = NF[m]
    rows.append(f"{PLAIN[m]} & {100*v['BalAcc_fixed05'][0]:.1f} $\\pm$ {100*v['BalAcc_fixed05'][1]:.1f} & {100*v['BalAcc_val'][0]:.1f} $\\pm$ {100*v['BalAcc_val'][1]:.1f} & "
                f"{100*v['BalAcc_nested'][0]:.1f} $\\pm$ {100*v['BalAcc_nested'][1]:.1f} & {100*v['BalAcc_oracle'][0]:.1f} & "
                f"{100*v['Spec_val'][1]:.1f} & {100*v['Spec_nested'][1]:.1f} & {100*v['Spec_fixed05'][1]:.1f} & "
                f"{v['abs_err_fixed']:.3f} & {v['abs_err_val']:.3f} & {v['abs_err_nested']:.3f} \\\\")
w(f"{ST}/nested_fm.tex", rows)
same = R2["lowmag_clean_same_half"]
open(f"{ST}/lowmag_protocols.tex", "a").write(
    f"P3 clean, same held-out half as P1b & {same['AUC'][0]:.3f} $\\pm$ {same['AUC'][1]:.3f} & {100*same['BalAcc'][0]:.1f} $\\pm$ {100*same['BalAcc'][1]:.1f} & {same['PatAUC'][0]:.3f} $\\pm$ {same['PatAUC'][1]:.3f} \\\\\n")
print("extra supp tables written")

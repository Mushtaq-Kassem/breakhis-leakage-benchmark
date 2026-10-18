"""Publication figures for the manuscript (vector PDF, IEEE column widths)."""
import json, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open(os.environ.get("NUMBERS", "/root/paper/numbers.json")))
OUT = os.environ.get("FIGS", "/root/paper/ms/figs"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
COL1, COL2 = 3.45, 7.16
C_LEAK1, C_LEAK2, C_CLEAN = "#c8553d", "#f2a65a", "#2d6a8e"

# ---------------- Fig. 2: leakage
A = R["leakage"]
prot = [("image_split", "P1 image-level split", C_LEAK1, "//"),
        ("patient_overlap", "P1b within-patient overlap", "#8c2d04", "xx"),
        ("test_selection", "P2 test-set selection", C_LEAK2, ".."),
        ("clean", "P3 clean (proposed)", C_CLEAN, "")]
prot = [p for p in prot if p[0] in A]
keys = [("AUC", "AUC"), ("BalAcc", "Bal.\nacc."), ("Sens", "Sens."), ("Spec", "Spec."), ("PatAUC", "Patient\nAUC")]
fig, ax = plt.subplots(figsize=(COL2, 2.5))
w = 0.8 / len(prot)
for i, (p, lab, c, h) in enumerate(prot):
    m = [A[p][k][0] for k, _ in keys]; s = [A[p][k][1] for k, _ in keys]
    x = np.arange(len(keys)) + (i - (len(prot) - 1) / 2) * w
    ax.bar(x, m, w, yerr=s, color=c, edgecolor="black", linewidth=0.4, hatch=h, capsize=2.2,
           error_kw={"elinewidth": 0.6, "capthick": 0.6}, label=lab)
    for xi, mi, si in zip(x, m, s):   # value label above the error bar
        ax.text(xi, min(mi + si, 1.0) + 0.004, f"{mi:.3f}"[1:] if f"{mi:.3f}".startswith("0") else f"{mi:.2f}", ha="center", va="bottom", fontsize=6.2)
ax.set_xticks(range(len(keys)), [k[1].replace("\n", " ") for k in keys]); ax.set_ylim(0.7, 1.035); ax.set_ylabel("Test score (mean ± SD, 5 folds)")
ax.tick_params(axis="x", labelsize=7.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4, frameon=False, handlelength=1.8, columnspacing=1.6, fontsize=7.2)
fig.savefig(f"{OUT}/fig_leakage.pdf"); fig.savefig(f"{OUT}/fig_leakage.png", dpi=300); plt.close(fig)

# ---------------- Fig. 3: benchmark dot plot
B = R["bench"]
order = ["Phikon (linear probe)", "EfficientNetV2-B0", "ConvNeXt-T", "Swin-T", "ViT-S/16", "ResNet-50", "Baseline CNN"]
fam_col = {"Phikon (linear probe)": "#6a3d9a", "EfficientNetV2-B0": "#2d6a8e", "ConvNeXt-T": "#2d6a8e", "ResNet-50": "#2d6a8e",
           "ViT-S/16": "#e08214", "Swin-T": "#e08214", "Baseline CNN": "#7f7f7f"}
fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.25), gridspec_kw={"wspace": 0.22})
per = pd.read_csv(os.environ.get("PER_RUN", "/root/paper/per_run_metrics.csv"))
per = per[per.experiment.isin(["benchmark", "foundation"]) & (per.rule == "0.5")]
for ax, (metric, title) in zip(axes, [("AUC", "Image-level ROC-AUC"), ("BalAcc", "Balanced accuracy (threshold 0.5)")]):
    for i, m in enumerate(order):
        vals = per[per.model == m].sort_values("fold")[metric].values
        y = len(order) - 1 - i
        ax.scatter(vals, y + np.linspace(-0.18, 0.18, len(vals)), s=9, color=fam_col[m], alpha=0.55, linewidths=0, zorder=2)
        mu = vals.mean()
        if metric == "AUC":
            lo, hi = B[m]["AUC_CI"]; ax.plot([lo, hi], [y, y], color="black", lw=0.9, zorder=3)
        else:
            sd = vals.std(ddof=1); ax.plot([mu - sd, mu + sd], [y, y], color="black", lw=0.9, zorder=3)
        ax.scatter([mu], [y], marker="D", s=20, color=fam_col[m], edgecolor="black", linewidths=0.6, zorder=4)
        ax.text(1.015, y, f"{mu:.3f}", va="center", ha="left", fontsize=6.6, transform=ax.get_yaxis_transform())
    ax.set_title(title); ax.set_ylim(-0.6, len(order) - 0.4); ax.grid(axis="x", lw=0.3, alpha=0.5)
    ax.set_xlim((0.80, 1.0) if metric == "AUC" else (0.75, 0.95))
    ax.set_xticks(np.arange(0.80, 1.001, 0.05) if metric == "AUC" else np.arange(0.75, 0.951, 0.05))
axes[0].set_yticks(range(len(order)), order[::-1]); axes[1].set_yticks(range(len(order)), [""] * len(order))
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
           [("Pathology foundation model", "#6a3d9a"), ("ImageNet CNN", "#2d6a8e"), ("ImageNet transformer", "#e08214"), ("CNN from scratch", "#7f7f7f")]]
handles += [Line2D([], [], marker="D", ls="-", color="black", mfc="white", label="Mean (AUC: 95% bootstrap CI; BA: ±SD)")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=5, frameon=False, handletextpad=0.3, columnspacing=1.0)
fig.savefig(f"{OUT}/fig_benchmark.pdf"); fig.savefig(f"{OUT}/fig_benchmark.png", dpi=300); plt.close(fig)

# ---------------- Fig. 4: per-subtype heat map
S = pd.DataFrame(R["subtype"])
sub_order = ["adenosis", "fibroadenoma", "phyllodes tumour", "tubular adenoma", "ductal carcinoma", "lobular carcinoma", "mucinous carcinoma", "papillary carcinoma"]
mod_order = ["Baseline CNN", "ResNet-50", "EfficientNetV2-B0", "ConvNeXt-T", "ViT-S/16", "Swin-T", "Phikon (linear probe)"]
S = S.loc[sub_order, mod_order]
fig, ax = plt.subplots(figsize=(COL1, 2.55))
im = ax.imshow(S.values, cmap="RdYlBu", vmin=0.5, vmax=1.0, aspect="auto")
for i in range(S.shape[0]):
    for j in range(S.shape[1]):
        v = S.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.8, color="black" if 0.62 < v < 0.93 else "white")
ax.set_xticks(range(len(mod_order)), [m.replace(" (linear probe)", "") for m in mod_order], rotation=40, ha="right")
ax.set_yticks(range(len(sub_order)), [f"{s} ({'B' if i < 4 else 'M'})" for i, s in enumerate(sub_order)])
ax.axhline(3.5, color="black", lw=0.8)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=6); cb.set_label("Correctly classified (fraction)", fontsize=6.5)
for sp in ax.spines.values(): sp.set_visible(False)
fig.savefig(f"{OUT}/fig_subtype.pdf"); fig.savefig(f"{OUT}/fig_subtype.png", dpi=300); plt.close(fig)
print("figures written")

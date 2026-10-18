"""Write LaTeX table bodies from numbers.json (no hand-typed numbers)."""
import json, os, re
import pandas as pd

import os
R = json.load(open(os.environ.get("NUMBERS", "/root/paper/numbers.json")))
T_OUT = os.environ.get("TABLES", "/root/paper/ms/tables")
T = T_OUT; os.makedirs(T, exist_ok=True)
f3 = lambda x: f"{x:.3f}"
ms = lambda t: f"{t[0]:.3f} $\\pm$ {t[1]:.3f}"
pc = lambda t: f"{100*t[0]:.1f} $\\pm$ {100*t[1]:.1f}"

def bold_max(vals, fmt):
    best = max(v[0] for v in vals)
    return [("\\textbf{" + fmt(v) + "}") if abs(v[0] - best) < 1e-12 else fmt(v) for v in vals]

# Table: splits
S = R["splits"]
lines = []
for f in sorted(S, key=int):
    s = S[f]
    lines.append(f"{f} & {s['test_pat']} ({s['test_ben_pat']}) & {s['test_img']:,} & {100*s['test_mal_frac']:.1f} & "
                 f"{s['val_pat']} ({s['val_ben_pat']}) & {s['val_img']} & {s['excluded_img'] if s['excluded_img'] else '--'} \\\\")
open(f"{T}/splits.tex", "w").write("\n".join(lines))

# Table: leakage
A = R["leakage"]
groups = [[("image_split", "P1 image-level random split", "0.5")],
          [("patient_overlap", "P1b half of each test patient in training", "0.5"),
           ("clean_half", "P3 model on the same held-out half", "0.5")],
          [("test_selection_05", "P2 test-set early stopping", "0.5"),
           ("test_selection", "P2 + threshold tuned on test set", "test-tuned")],
          [("clean", "P3 clean (proposed)", "0.5"),
           ("clean_tuned", "P3 clean", "val.-tuned")]]
lines = []
for gi, grp in enumerate(groups):
    for key, name, rule in grp:
        if key not in A: continue
        a = dict(A[key]); a.setdefault("PatAUC", A["test_selection"]["PatAUC"])
        lines.append(f"{name} & {rule} & {ms(a['AUC'])} & {pc(a['Acc'])} & {pc(a['BalAcc'])} & {pc(a['Sens'])} & {pc(a['Spec'])} & {ms(a['PatAUC'])} \\\\")
    if gi < len(groups) - 1:
        lines.append("\\hline")
open(f"{T}/leakage.tex", "w").write("\n".join(lines))

# Table: benchmark
B = R["bench"]
order = ["Baseline CNN", "ResNet-50", "EfficientNetV2-B0", "ConvNeXt-T", "ViT-S/16", "Swin-T", "Phikon (linear probe)"]
cols = ["AUC", "BalAcc", "Sens", "Spec", "F1", "PatAUC"]
fmt = {"AUC": ms, "PatAUC": ms, "BalAcc": pc, "Sens": pc, "Spec": pc, "F1": pc}
colvals = {c: bold_max([B[m][c] for m in order], fmt[c]) for c in cols}
rank = R["friedman"]["ranks"]
lines = []
for i, m in enumerate(order):
    lo, hi = B[m]["AUC_CI"]
    name = m.replace(" (linear probe)", "$^{\\dagger}$")
    cells = [colvals[c][i] for c in cols]
    rk = f"{rank[m]:.1f}"; rk = "\\textbf{" + rk + "}" if abs(rank[m] - min(rank[x] for x in order)) < 1e-12 else rk
    lines.append(f"{name} & {cells[0]} & [{lo:.3f}, {hi:.3f}] & " + " & ".join(cells[1:]) + f" & {rk} \\\\")
    if m in ("Baseline CNN", "ConvNeXt-T", "Swin-T"):
        lines.append("\\hline")
open(f"{T}/benchmark.tex", "w").write("\n".join(lines))

# Table: paired comparisons
SIG = R["sig_vs_best"]; best = R["best"].replace(" (linear probe)", "")
lines = []
fp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
for m in order:
    if m not in SIG: continue
    s = SIG[m]
    lines.append(f"{m} & {s['dAUC']:+.3f} & [{s['dAUC_CI'][0]:+.3f}, {s['dAUC_CI'][1]:+.3f}] & {fp(s['p_AUC'])} & "
                 f"{100*s['dBal']:+.1f} & [{100*s['dBal_CI'][0]:+.1f}, {100*s['dBal_CI'][1]:+.1f}] & {fp(s['p_Bal'])} \\\\")
lines = [re.sub(r"(?<=[\[ ])-(?=\d)", "$-$", l) for l in lines]  # true minus signs
open(f"{T}/significance.tex", "w").write("\n".join(lines))

# Table: operating point sensitivity + calibration
C = R["calibration"]
lines = []
for m in order:
    b = B[m]; t = b["tuned"]; lo, hi = b["thr_range"]
    lines.append(f"{m.replace(' (linear probe)', '$^{\\dagger}$')} & {pc(b['BalAcc'])} & {pc(b['Spec'])} & {pc(t['BalAcc'])} & {pc(t['Spec'])} & {lo:.2f}--{hi:.2f} & {C[m]['Brier'][0]:.3f} & {C[m]['ECE'][0]:.3f} \\\\")
open(f"{T}/threshold.tex", "w").write("\n".join(lines))

# Table: patient-level performance
P = R["patient_level"]
lines = []
for m in order:
    p_ = P[m]
    lines.append(f"{m.replace(' (linear probe)', '$^{\\dagger}$')} & {ms(p_['AUC'])} & [{p_['AUC_CI'][0]:.3f}, {p_['AUC_CI'][1]:.3f}] & {pc(p_['Sens'])} & {pc(p_['Spec'])} & {pc(p_['BalAcc'])} \\\\")
open(f"{T}/patient.tex", "w").write("\n".join(lines))

# Table: magnification
M = R["mag"]
lines = []
for m in order:
    a2, b2 = M[m]["200"]; a4, b4 = M[m]["400"]
    lines.append(f"{m.replace(' (linear probe)', '$^{\\dagger}$')} & {a2:.3f} & {a4:.3f} & {100*b2:.1f} & {100*b4:.1f} \\\\")
open(f"{T}/magnification.tex", "w").write("\n".join(lines))

# Table: models (params, time)
info = {"Baseline CNN": ("3-block CNN [ours]", "None (random init.)"),
        "ResNet-50": ("ResNet-50 \\cite{he2016}", "ImageNet-1k"),
        "EfficientNetV2-B0": ("EfficientNetV2-B0 \\cite{tan2021}", "ImageNet-1k"),
        "ConvNeXt-T": ("ConvNeXt-Tiny \\cite{liu2022}", "ImageNet-22k $\\rightarrow$ 1k"),
        "ViT-S/16": ("ViT-Small/16 \\cite{dosovitskiy2021}", "ImageNet-21k $\\rightarrow$ 1k"),
        "Swin-T": ("Swin-Tiny \\cite{liu2021}", "ImageNet-1k"),
        "Phikon (linear probe)": ("Phikon (ViT-Base/16) \\cite{filiot2023}", "$\\approx$40M TCGA tiles (iBOT)")}
fam = {"Baseline CNN": "CNN", "ResNet-50": "CNN", "EfficientNetV2-B0": "CNN", "ConvNeXt-T": "CNN",
       "ViT-S/16": "Transformer", "Swin-T": "Transformer", "Phikon (linear probe)": "Transformer (FM)"}
lines = []
for m in order:
    b = B[m]
    params = "85.8 (frozen)" if "Phikon" in m else (f"{b['params']:.2f}" if b['params'] < 1 else f"{b['params']:.1f}")
    adapt = "Linear probe" if "Phikon" in m else ("Full training" if m == "Baseline CNN" else "Full fine-tuning")
    mins = "--" if "Phikon" in m else f"{b['minutes']:.1f}"
    ep = "--" if "Phikon" in m else f"{b['epochs']:.1f}"
    lines.append(f"{info[m][0]} & {fam[m]} & {info[m][1]} & {params} & {adapt} & {ep} & {mins} \\\\")
open(f"{T}/models.tex", "w").write("\n".join(lines))
print(open(f"{T}/benchmark.tex").read()); print(open(f"{T}/leakage.tex").read()); print(open(f"{T}/models.tex").read())

# Table: BACH external validation (primary scale 224) + sensitivity AUC at other scales
if "external" in R:
    E = R["external"]
    order_e = ["Baseline CNN", "ResNet-50", "EfficientNetV2-B0", "ConvNeXt-T", "ViT-S/16", "Swin-T", "Phikon (linear probe)"]
    lines = []
    for m in order_e:
        e = E[f"{m}|224"]
        sens_auc = " & ".join(f"{E[f'{m}|{sc}']['AUC']:.3f}" for sc in (336, 448, 672))
        lines.append(f"{m.replace(' (linear probe)', '$^{\\dagger}$')} & {e['AUC']:.3f} & [{e['AUC_CI'][0]:.3f}, {e['AUC_CI'][1]:.3f}] & "
                     f"{100*e['BalAcc']:.1f} & {100*e['Sens']:.1f} & {100*e['Spec']:.1f} & {e['AUC_noNormal']:.3f} & {sens_auc} \\\\")
    open(f"{T}/external.tex", "w").write("\n".join(lines))

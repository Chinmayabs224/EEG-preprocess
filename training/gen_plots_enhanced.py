#!/usr/bin/env python3
"""
NeuroGuard — Enhanced Report Graph Generator (Panel-Ready)
==========================================================
Generates 3 redesigned publication-quality plots for the report.
Run AFTER gen_plots.py has already generated the base plots.

Run on EC2:
    cd ~/EEG-preprocess
    .venv/bin/python training/gen_plots_enhanced.py

Outputs:
    report_graphs/A_roc_curve_enhanced.png
    report_graphs/B_precision_recall_enhanced.png
    report_graphs/C_threshold_sweep_enhanced.png
"""

import numpy as np, joblib, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from pathlib import Path
from sklearn.metrics import (
    roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score,
)

# ── Style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi"       : 150,
    "savefig.dpi"      : 300,
    "font.family"      : "DejaVu Sans",
    "font.size"        : 12,
    "axes.titlesize"   : 15,
    "axes.labelsize"   : 13,
    "axes.titleweight" : "bold",
    "axes.labelweight" : "bold",
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "xtick.labelsize"  : 11,
    "ytick.labelsize"  : 11,
    "legend.fontsize"  : 11,
    "legend.framealpha": 0.92,
    "lines.linewidth"  : 2.5,
    "figure.facecolor" : "white",
})

GRAPHS_DIR = Path("./enhanced_report_graphs"); GRAPHS_DIR.mkdir(exist_ok=True)
MODELS_DIR = Path("./models")
SPIKES_DIR = Path("./output/balanced_spikes")
N_TRAIN_SUBJ = 16

TEAL    = "#0891b2"
NAVY    = "#1e3a5f"
CRIMSON = "#be123c"
AMBER   = "#d97706"
SLATE   = "#475569"
MINT    = "#059669"
BG_LIGHT = "#f8fafc"

def save(fig, name):
    fig.savefig(GRAPHS_DIR / name, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  ✓ {GRAPHS_DIR/name}")

# ── Load model + data ──────────────────────────────────────────────
print("Loading metrics...")
metrics = json.loads((MODELS_DIR / "rf_metrics.json").read_text())

print("Loading model and val data (~2-3 min)...")
clf = joblib.load(MODELS_DIR / "rf_seizure_detector.pkl")

all_npz  = sorted(SPIKES_DIR.rglob("*.npz"))
all_subj = sorted(set(n.parent.name for n in all_npz))
train_subj = set(all_subj[:N_TRAIN_SUBJ])

val_feats, val_labs, subj_arr = [], [], []
for npz in all_npz:
    d = np.load(npz, allow_pickle=True)
    if "filterbank_features" not in d or "snn_labels" not in d: continue
    if npz.parent.name not in train_subj:
        f = d["filterbank_features"].astype("float32")
        l = d["snn_labels"].astype("int32")
        val_feats.append(f); val_labs.append(l)
        subj_arr.extend([npz.parent.name]*len(l))

X_val = np.concatenate(val_feats); y_val = np.concatenate(val_labs)
del val_feats, val_labs
print(f"Val: {len(X_val):,} windows  seizure={y_val.mean():.3%}")

y_prob = clf.predict_proba(X_val)[:, 1]
y_pred = (y_prob >= metrics["threshold"]).astype(int)
print(f"Max prob={y_prob.max():.4f}")

# ══════════════════════════════════════════════════════════════════
# GRAPH A — ROC Curve (Enhanced)
# ══════════════════════════════════════════════════════════════════
fpr, tpr, _ = roc_curve(y_val, y_prob)
auc = roc_auc_score(y_val, y_prob)

fig = plt.figure(figsize=(8, 7), facecolor="white")
ax  = fig.add_subplot(111, facecolor=BG_LIGHT)

# Gradient fill under curve
n_pts = len(fpr)
for i in range(n_pts - 1):
    alpha = 0.05 + 0.15 * tpr[i]
    ax.fill_between([fpr[i], fpr[i+1]], [tpr[i], tpr[i+1]], alpha=alpha, color=TEAL)

# Main curve
ax.plot(fpr, tpr, color=TEAL, lw=3, label=f"NeuroGuard RF  (AUC = {auc:.4f})", zorder=5)

# Reference
ax.plot([0,1],[0,1], "--", color=SLATE, lw=1.5, alpha=0.7, label="Random classifier  (AUC = 0.500)")

# Clinical operating point (specificity=98% → FPR=0.02)
op_fpr = 1 - metrics["specificity"]
op_tpr = metrics["recall"]
ax.scatter([op_fpr],[op_tpr], s=180, color=CRIMSON, zorder=10,
           label=f"Clinical operating point\n  Sensitivity={op_tpr:.2%}, Specificity={metrics['specificity']:.2%}")
ax.annotate(f"  Spec={metrics['specificity']:.2%}\n  Sens={op_tpr:.2%}",
            xy=(op_fpr, op_tpr), xytext=(op_fpr+0.12, op_tpr-0.12),
            arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.5),
            fontsize=10, color=CRIMSON, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor=CRIMSON, linewidth=1.5))

# Shaded clinical zone (FPR < 0.1 — low false alarm zone)
ax.axvspan(0, 0.1, alpha=0.06, color=MINT, zorder=0)
ax.text(0.005, 0.05, "Low FPR\nZone", fontsize=9, color=MINT,
        fontweight="bold", va="bottom")

# AUC badge
bbox_props = dict(boxstyle="round,pad=0.5", facecolor=NAVY, edgecolor="none", alpha=0.9)
ax.text(0.72, 0.18, f"AUC = {auc:.4f}", transform=ax.transAxes,
        fontsize=14, fontweight="bold", color="white", va="center", ha="center",
        bbox=bbox_props)

ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.03)
ax.set_xlabel("False Positive Rate  (1 − Specificity)", labelpad=10)
ax.set_ylabel("True Positive Rate  (Sensitivity / Recall)", labelpad=10)
ax.set_title("Receiver Operating Characteristic (ROC) Curve\n"
             "NeuroGuard Random Forest — CHB-MIT EEG Dataset", pad=15)
ax.legend(loc="lower right", frameon=True, edgecolor=SLATE)
ax.tick_params(direction="in")

# Subtitle note
fig.text(0.5, 0.01,
         f"Validated on {len(y_val):,} EEG windows · "
         f"{int(y_val.sum())} seizure windows · "
         f"Prevalence = {y_val.mean():.3%}",
         ha="center", fontsize=9, color=SLATE, style="italic")
plt.tight_layout(rect=[0, 0.03, 1, 1])
save(fig, "A_roc_curve_enhanced.png")

# ══════════════════════════════════════════════════════════════════
# GRAPH B — Precision-Recall (Zoomed + Clinical Context)
# ══════════════════════════════════════════════════════════════════
prec_c, rec_c, pr_thresh = precision_recall_curve(y_val, y_prob)
ap = average_precision_score(y_val, y_prob)
prevalence = y_val.mean()

fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="white",
                          gridspec_kw={"width_ratios": [1.4, 1]})

# Left: full PR curve zoomed to informative region
ax = axes[0]; ax.set_facecolor(BG_LIGHT)
ax.plot(rec_c, prec_c, color=AMBER, lw=2.5, label=f"RF Classifier  (AP = {ap:.4f})")
ax.fill_between(rec_c, prec_c, prevalence, where=(prec_c > prevalence),
                alpha=0.25, color=AMBER, label="Lift above baseline")
ax.axhline(prevalence, color=SLATE, ls="--", lw=1.5,
           label=f"Random baseline  (prevalence = {prevalence:.4f})")
ax.scatter(metrics["recall"], metrics["precision"], s=200, color=CRIMSON, zorder=10,
           label=f"Operating point  (thr={metrics['threshold']:.3f})")

# Zoom to interesting region
ax.set_xlim(0, 0.5); ax.set_ylim(0, max(prec_c[rec_c <= 0.5].max() * 1.4, 0.12))
ax.set_xlabel("Recall  (Seizure Sensitivity)", labelpad=10)
ax.set_ylabel("Precision  (Positive Predictive Value)", labelpad=10)
ax.set_title("Precision-Recall Curve\n(Zoomed: Recall 0–0.5)", pad=12)
ax.legend(loc="upper right", fontsize=10)
ax.text(0.02, 0.92, "Note: Low AP expected with\n0.30% seizure prevalence",
        transform=ax.transAxes, fontsize=9, color=SLATE, style="italic",
        va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

# Right: Clinical metrics bar comparison
ax2 = axes[1]; ax2.set_facecolor(BG_LIGHT)
metric_names = ["Sensitivity\n(Recall)", "Specificity", "Precision", "F1 Score", "AUC-ROC"]
metric_vals  = [metrics["recall"], metrics["specificity"],
                metrics["precision"], metrics["f1"], metrics["auc_roc"]]
metric_colors = [MINT, TEAL, AMBER, NAVY, CRIMSON]
bars = ax2.barh(metric_names, metric_vals, color=metric_colors, alpha=0.85,
                height=0.55, edgecolor="white", linewidth=1.5)
ax2.set_xlim(0, 1.18)
ax2.set_xlabel("Score", labelpad=10)
ax2.set_title("Clinical Performance\nMetrics Summary", pad=12)
for bar, val in zip(bars, metric_vals):
    ax2.text(val + 0.02, bar.get_y() + bar.get_height()/2,
             f"{val:.4f}", va="center", fontweight="bold", fontsize=11)
ax2.axvline(0.5, color=SLATE, ls=":", lw=1, alpha=0.5)
ax2.text(0.51, -0.6, "0.5", fontsize=9, color=SLATE)

fig.suptitle("Precision-Recall Analysis & Clinical Performance Metrics\n"
             "NeuroGuard RF Seizure Detector — CHB-MIT Dataset",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
save(fig, "B_precision_recall_enhanced.png")

# ══════════════════════════════════════════════════════════════════
# GRAPH C — Threshold Analysis (Clinical Decision Curve)
# ══════════════════════════════════════════════════════════════════
thresholds = np.arange(0.005, 0.5, 0.003)
f1s, precs, recs, specs = [], [], [], []
tn_total = int((y_val == 0).sum())
tp_total = int((y_val == 1).sum())

for t in thresholds:
    p = (y_prob >= t).astype(int)
    f1s.append(f1_score(y_val, p, zero_division=0))
    precs.append(precision_score(y_val, p, zero_division=0))
    recs.append(recall_score(y_val, p, zero_division=0))
    # specificity
    fp_ = int(((p==1)&(y_val==0)).sum())
    specs.append(1 - fp_/max(tn_total,1))

f1s = np.array(f1s); precs = np.array(precs)
recs = np.array(recs); specs = np.array(specs)
best_idx = int(np.argmax(f1s))

fig, axes = plt.subplots(2, 1, figsize=(10, 9), facecolor="white",
                          sharex=True, gridspec_kw={"hspace": 0.08})

# Top panel: F1, Precision, Recall
ax = axes[0]; ax.set_facecolor(BG_LIGHT)
ax.fill_between(thresholds, f1s, alpha=0.15, color=NAVY)
ax.plot(thresholds, f1s,   color=NAVY,    lw=2.5, label="F1 Score")
ax.plot(thresholds, precs, color=AMBER,   lw=2.0, label="Precision (PPV)")
ax.plot(thresholds, recs,  color=CRIMSON, lw=2.0, label="Recall (Sensitivity)")

# Optimal threshold
ax.axvline(metrics["threshold"], color="black", ls="--", lw=2,
           label=f"Optimal threshold = {metrics['threshold']:.3f}")
ax.scatter([thresholds[best_idx]], [f1s[best_idx]], s=200, color=NAVY, zorder=10)
ax.annotate(f"  Best F1 = {f1s[best_idx]:.4f}\n  @ thr = {thresholds[best_idx]:.3f}",
            xy=(thresholds[best_idx], f1s[best_idx]),
            xytext=(thresholds[best_idx]+0.05, f1s[best_idx]+0.05),
            arrowprops=dict(arrowstyle="->", color=NAVY),
            fontsize=10, color=NAVY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=NAVY, lw=1.5))
ax.set_ylabel("Score", labelpad=10)
ax.set_ylim(-0.02, 1.12)
ax.set_title("Threshold Sensitivity Analysis — Clinical Decision Curve\n"
             "NeuroGuard RF Seizure Detector", pad=12)
ax.legend(loc="upper right", ncol=2)

# Shaded zone: clinical recommendation
ax.axvspan(0.15, 0.25, alpha=0.08, color=MINT)
ax.text(0.155, 1.08, "Recommended\nthreshold range", fontsize=9,
        color=MINT, fontweight="bold")

# Bottom panel: Specificity
ax2 = axes[1]; ax2.set_facecolor(BG_LIGHT)
ax2.fill_between(thresholds, specs, alpha=0.15, color=MINT)
ax2.plot(thresholds, specs, color=MINT, lw=2.5, label="Specificity (TNR)")
ax2.axvline(metrics["threshold"], color="black", ls="--", lw=2)
ax2.axhline(0.98, color=SLATE, ls=":", lw=1.5, alpha=0.7)
ax2.text(0.01, 0.981, "98% Specificity", fontsize=9, color=SLATE, style="italic")
ax2.set_xlabel("Decision Threshold", labelpad=10)
ax2.set_ylabel("Specificity", labelpad=10)
ax2.set_ylim(0.7, 1.02)
ax2.legend(loc="lower left")

# Operating point marker on both panels
ax2.scatter([metrics["threshold"]], [metrics["specificity"]],
            s=180, color=CRIMSON, zorder=10,
            label=f"Operating: Spec={metrics['specificity']:.4f}")
ax2.legend(loc="lower left")

ax.set_xlim(0.0, 0.50)
fig.text(0.5, 0.01,
         f"Threshold sweep over {len(thresholds)} points · "
         f"Val set: {len(y_val):,} windows · "
         f"Seizure prevalence: {y_val.mean():.3%}",
         ha="center", fontsize=9, color=SLATE, style="italic")
plt.tight_layout(rect=[0, 0.03, 1, 1])
save(fig, "C_threshold_sweep_enhanced.png")

print(f"\n{'='*55}")
print("  3 enhanced panel-ready graphs saved to report_graphs/")
print("  A_roc_curve_enhanced.png")
print("  B_precision_recall_enhanced.png")
print("  C_threshold_sweep_enhanced.png")
print(f"{'='*55}")
print("\nUpload to S3:")
print("  aws s3 sync ./report_graphs s3://eeg-preprocess-storage/report_graphs/")

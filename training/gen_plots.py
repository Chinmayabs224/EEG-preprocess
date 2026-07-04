#!/usr/bin/env python3
"""
NeuroGuard — Standalone Report Graph Generator
===============================================
Loads the already-trained RF model + val data and generates
8 publication-quality plots for documentation/report.

Run on EC2 (model must already be trained):
    cd ~/EEG-preprocess
    .venv/bin/python training/gen_plots.py

Output: ./report_graphs/*.png  (300 DPI)
"""

import numpy as np, joblib, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    roc_curve, precision_recall_curve, confusion_matrix,
    f1_score, roc_auc_score, precision_score, recall_score,
    average_precision_score,
)
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.size": 11, "axes.titlesize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3,
    "figure.facecolor": "white", "lines.linewidth": 2,
})
C_BLUE = "#2563eb"; C_RED = "#dc2626"
C_GREEN = "#16a34a"; C_ORANGE = "#ea580c"

GRAPHS_DIR  = Path("./report_graphs"); GRAPHS_DIR.mkdir(exist_ok=True)
MODELS_DIR  = Path("./models")
SPIKES_DIR  = Path("./output/balanced_spikes")
N_TRAIN_SUBJ = 16

def save(fig, name):
    fig.savefig(GRAPHS_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {GRAPHS_DIR/name}")

# ── Load saved metrics ────────────────────────────────────────────
metrics_path = MODELS_DIR / "rf_metrics.json"
if not metrics_path.exists():
    raise FileNotFoundError("rf_metrics.json not found. Run training/train_rf.py first.")
metrics = json.loads(metrics_path.read_text())
print(f"Loaded metrics: F1={metrics['f1']:.4f}  AUC={metrics['auc_roc']:.4f}")

# ── Plot 1: Metrics Summary Bar ───────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
names  = ["F1 Score", "AUC-ROC", "Precision", "Recall", "Specificity"]
vals   = [metrics["f1"], metrics["auc_roc"], metrics["precision"],
          metrics["recall"], metrics["specificity"]]
colors = [C_BLUE, C_GREEN, C_ORANGE, C_RED, "#7c3aed"]
bars   = ax.bar(names, vals, color=colors, alpha=0.85, width=0.5)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.01,
            f"{v:.4f}", ha="center", fontweight="bold", fontsize=11)
ax.set_ylim(0, 1.15); ax.set_ylabel("Score")
ax.set_title("Model Performance Summary\nNeuroGuard RF Seizure Detector — CHB-MIT Validation Set")
ax.axhline(0.5, color="grey", ls="--", lw=1, alpha=0.5, label="Random baseline")
ax.legend()
save(fig, "01_metrics_summary.png")

# ── Plot 2: Confusion Matrix ──────────────────────────────────────
tn, fp, fn, tp = metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]
cm = np.array([[tn, fp], [fn, tp]])
fig, ax = plt.subplots(figsize=(6, 5))
cmap = LinearSegmentedColormap.from_list("ng", ["#eff6ff", "#2563eb"])
im = ax.imshow(cm, cmap=cmap)
plt.colorbar(im, ax=ax, fraction=0.046)
for i in range(2):
    for j in range(2):
        label  = {(0,0):"TN",(0,1):"FP",(1,0):"FN",(1,1):"TP"}[(i,j)]
        color  = "white" if cm[i,j] > cm.max()/2 else "black"
        ax.text(j, i, f"{label}\n{cm[i,j]:,}", ha="center", va="center",
                fontsize=13, fontweight="bold", color=color)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Normal","Seizure"]); ax.set_yticklabels(["Normal","Seizure"])
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Confusion Matrix (threshold = {metrics['threshold']:.3f})\n"
             f"TP={tp:,}  FP={fp:,}  TN={tn:,}  FN={fn:,}")
save(fig, "02_confusion_matrix.png")

# ── Load model + val data ─────────────────────────────────────────
print("\nLoading model and val data (~2-3 min)...")
clf = joblib.load(MODELS_DIR / "rf_seizure_detector.pkl")

all_npz    = sorted(SPIKES_DIR.rglob("*.npz"))
all_subj   = sorted(set(n.parent.name for n in all_npz))
train_subj = set(all_subj[:N_TRAIN_SUBJ])

val_feats, val_labs, subj_arr = [], [], []
for npz in all_npz:
    d = np.load(npz, allow_pickle=True)
    if "filterbank_features" not in d or "snn_labels" not in d:
        continue
    if npz.parent.name not in train_subj:
        feats = d["filterbank_features"].astype("float32")
        labs  = d["snn_labels"].astype("int32")
        val_feats.append(feats); val_labs.append(labs)
        subj_arr.extend([npz.parent.name] * len(labs))

X_val = np.concatenate(val_feats); y_val = np.concatenate(val_labs)
subj_arr = np.array(subj_arr)
del val_feats, val_labs
print(f"Val: {len(X_val):,} windows  seizure={y_val.mean():.3%}")

y_prob = clf.predict_proba(X_val)[:, 1]
y_pred = (y_prob >= metrics["threshold"]).astype(int)
print(f"Predictions done. Max prob={y_prob.max():.4f}")

# ── Plot 3: ROC Curve ─────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_val, y_prob)
auc = roc_auc_score(y_val, y_prob)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, color=C_BLUE, label=f"RF Classifier (AUC = {auc:.4f})")
ax.fill_between(fpr, tpr, alpha=0.1, color=C_BLUE)
ax.plot([0,1],[0,1], "k--", lw=1, label="Random Classifier (AUC = 0.500)")
ax.set_xlabel("False Positive Rate (1 − Specificity)")
ax.set_ylabel("True Positive Rate (Sensitivity)")
ax.set_title("Receiver Operating Characteristic (ROC) Curve\n"
             "NeuroGuard RF Seizure Detector — CHB-MIT Dataset")
ax.legend(loc="lower right"); ax.set_xlim(0,1); ax.set_ylim(0,1.02)
ax.annotate(f"AUC = {auc:.4f}", xy=(0.6, 0.15), fontsize=12,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#dbeafe", edgecolor=C_BLUE))
save(fig, "03_roc_curve.png")

# ── Plot 4: Precision-Recall Curve ────────────────────────────────
prec_c, rec_c, _ = precision_recall_curve(y_val, y_prob)
ap = average_precision_score(y_val, y_prob)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(rec_c, prec_c, color=C_ORANGE, label=f"RF Classifier (AP = {ap:.4f})")
ax.fill_between(rec_c, prec_c, alpha=0.1, color=C_ORANGE)
ax.axhline(y_val.mean(), color="grey", ls="--", lw=1.2,
           label=f"Baseline (prevalence = {y_val.mean():.4f})")
ax.scatter(metrics["recall"], metrics["precision"], s=120, color=C_RED, zorder=5,
           label=f"Operating point (thr = {metrics['threshold']:.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve\nNeuroGuard RF Seizure Detector")
ax.legend(); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
save(fig, "04_precision_recall_curve.png")

# ── Plot 5: Probability Distribution ─────────────────────────────
p_norm = y_prob[y_val == 0]; p_seiz = y_prob[y_val == 1]
fig, ax = plt.subplots(figsize=(9, 5))
bins = np.linspace(0, 1, 60)
ax.hist(p_norm, bins=bins, color=C_BLUE, alpha=0.6,
        label=f"Normal (n={len(p_norm):,})", density=True)
ax.hist(p_seiz, bins=bins, color=C_RED, alpha=0.75,
        label=f"Seizure (n={len(p_seiz):,})", density=True)
ax.axvline(metrics["threshold"], color="black", ls="--", lw=2,
           label=f"Threshold = {metrics['threshold']:.3f}")
ax.set_xlabel("P(Seizure | window)"); ax.set_ylabel("Density")
ax.set_title("Predicted Probability Distribution\nNormal vs Seizure Windows — Validation Set")
ax.legend()
save(fig, "05_probability_distribution.png")

# ── Plot 6: Threshold Sweep ───────────────────────────────────────
thresholds = np.arange(0.005, 0.5, 0.005)
f1s, precs, recs = [], [], []
for t in thresholds:
    p = (y_prob >= t).astype(int)
    f1s.append(f1_score(y_val, p, zero_division=0))
    precs.append(precision_score(y_val, p, zero_division=0))
    recs.append(recall_score(y_val, p, zero_division=0))
best_idx = int(np.argmax(f1s))
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(thresholds, f1s,   color=C_BLUE,   label="F1 Score")
ax.plot(thresholds, precs, color=C_GREEN,  label="Precision")
ax.plot(thresholds, recs,  color=C_RED,    label="Recall")
ax.axvline(metrics["threshold"], color="black", ls="--", lw=1.5,
           label=f"Optimal threshold = {metrics['threshold']:.3f}")
ax.scatter([thresholds[best_idx]], [f1s[best_idx]], s=120, color=C_BLUE, zorder=5)
ax.set_xlabel("Decision Threshold"); ax.set_ylabel("Score")
ax.set_title("Threshold Sensitivity Analysis\nF1, Precision, Recall vs Decision Threshold")
ax.legend(); ax.set_xlim(0, 0.5); ax.set_ylim(0, 1.05)
save(fig, "06_threshold_sweep.png")

# ── Plot 7: Feature Importance (top 30) ──────────────────────────
imp = clf.feature_importances_
top = np.argsort(imp)[::-1][:30]
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(range(30), imp[top][::-1], color="#7c3aed", alpha=0.8)
ax.set_yticks(range(30))
ax.set_yticklabels([f"Feature {top[::-1][i]}" for i in range(30)], fontsize=9)
ax.set_xlabel("Mean Decrease in Impurity (Feature Importance)")
ax.set_title("Top 30 Feature Importances\nRandom Forest — 552-dim Filterbank Features")
save(fig, "07_feature_importance.png")

# ── Plot 8: Per-Subject F1 ────────────────────────────────────────
per_subj_f1 = {}
for s in sorted(set(subj_arr)):
    m = subj_arr == s
    if m.sum() == 0: continue
    p = (y_prob[m] >= metrics["threshold"]).astype(int)
    per_subj_f1[s] = f1_score(y_val[m], p, zero_division=0)

if per_subj_f1:
    snames = sorted(per_subj_f1); sf1s = [per_subj_f1[s] for s in snames]
    fig, ax = plt.subplots(figsize=(max(7, len(snames)*1.2), 5))
    bars = ax.bar(snames, sf1s,
                  color=[C_GREEN if v >= 0.5 else C_RED for v in sf1s], alpha=0.85)
    ax.axhline(metrics["f1"], color=C_BLUE, ls="--", lw=1.5,
               label=f"Overall F1 = {metrics['f1']:.4f}")
    ax.set_ylim(0, 1.1); ax.set_ylabel("F1 Score"); ax.set_xlabel("Subject")
    ax.set_title("Per-Subject F1 Score — Validation Set\n(Green ≥ 0.5, Red < 0.5)")
    ax.legend()
    for bar, val in zip(bars, sf1s):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                f"{val:.3f}", ha="center", fontsize=10, fontweight="bold")
    save(fig, "08_per_subject_f1.png")

print(f"\n{'='*50}")
print(f"All plots saved to: {GRAPHS_DIR}/")
print(f"{'='*50}")
print("\nDownload to Windows:")
print('  scp -i "D:/eeg.pem" -r ubuntu@43.205.214.83:~/EEG-preprocess/report_graphs "d:/major project - NEW/"')

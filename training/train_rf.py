#!/usr/bin/env python3
"""
Fast Random Forest seizure detector — window-level balanced training.
Uses filterbank features (552-dim) + augmented biomarkers (563-dim).

Run:
    cd ~/EEG-preprocess
    source .venv/bin/activate
    python3 -m training.train_rf
"""

import numpy as np
import json, os, time
from pathlib import Path
from collections import defaultdict

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score,
    confusion_matrix, average_precision_score, accuracy_score,
    roc_curve, precision_recall_curve,
)
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ── Config ────────────────────────────────────────────────────────
SPIKES_DIR   = Path("./output/balanced_spikes")
MODELS_DIR   = Path("./models")
GRAPHS_DIR   = Path("./report_graphs")
N_TRAIN_SUBJ = 16
RANDOM_STATE = 42
N_JOBS       = -1
# ─────────────────────────────────────────────────────────────────

MODELS_DIR.mkdir(exist_ok=True)
GRAPHS_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 11,
    "axes.titlesize": 13, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
    "figure.facecolor": "white", "lines.linewidth": 2,
})
C_BLUE = "#2563eb"; C_RED = "#dc2626"
C_GREEN = "#16a34a"; C_ORANGE = "#ea580c"

def save_plot(fig, name):
    fig.savefig(GRAPHS_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {GRAPHS_DIR/name}")

print("\n" + "═" * 60)
print("  NEUROGUARD — Random Forest Seizure Detector (v3)")
print("  Window-Level Balanced + Feature Augmentation")
print("═" * 60)

# ── 1. Load all .npz files ────────────────────────────────────────
print("\n[1/6] Loading filterbank features...")
t0 = time.time()

all_feats, all_labs, file_subjects = [], [], []

for npz_path in sorted(SPIKES_DIR.rglob("*.npz")):
    try:
        d = np.load(npz_path, allow_pickle=True)

        # Get features
        if "filterbank_features" in d:
            feats = d["filterbank_features"].astype(np.float32)
        elif "snn_features" in d:
            feats = d["snn_features"].astype(np.float32)
        else:
            continue

        if feats.ndim != 2 or len(feats) == 0:
            continue

        n_windows = len(feats)

        # ── FIX: Use binary_labels (sample-level) instead of broken snn_labels ──
        # snn_labels used lbl.mean() > 0.5 which misses most seizure windows.
        # binary_labels is per-sample (921600 samples at 256Hz). Downsample to
        # window positions — if ANY sample in the window region is seizure, label=1.
        if "binary_labels" in d:
            binary = d["binary_labels"].astype(np.int32)
            n_samples = len(binary)
            # Map each window to a region of samples and check for seizure
            window_size = n_samples // n_windows
            labs = np.zeros(n_windows, dtype=np.int32)
            for w in range(n_windows):
                start = w * window_size
                end = min((w + 1) * window_size, n_samples)
                if binary[start:end].max() > 0:
                    labs[w] = 1
        elif "snn_labels" in d:
            labs = d["snn_labels"].astype(np.int32)  # fallback
        else:
            continue

        target_dim = 552
        if feats.shape[1] < target_dim:
            pad = np.zeros((len(feats), target_dim - feats.shape[1]), dtype=np.float32)
            feats = np.concatenate([feats, pad], axis=1)
        elif feats.shape[1] > target_dim:
            feats = feats[:, :target_dim]

        # Subject-level z-score normalization
        normal_mask = labs == 0
        if normal_mask.sum() > 10:
            mu  = feats[normal_mask].mean(axis=0)
            std = feats[normal_mask].std(axis=0) + 1e-8
        else:
            mu  = feats.mean(axis=0)
            std = feats.std(axis=0) + 1e-8
        feats = (feats - mu) / std

        subj = npz_path.parent.name
        all_feats.append(feats)
        all_labs.append(labs)
        file_subjects.extend([subj] * len(feats))

    except Exception as exc:
        print(f"  ⚠  Skipped {npz_path.name}: {exc}")

X = np.concatenate(all_feats, axis=0)
y = np.concatenate(all_labs,  axis=0)
subjects = np.array(file_subjects)

print(f"     Loaded {len(X):,} windows from {len(set(subjects))} subjects "
      f"in {time.time()-t0:.1f}s")
print(f"     Seizure prevalence: {y.mean():.3%}  "
      f"({int(y.sum()):,} seizure / {int((y==0).sum()):,} normal)")

# ── 2. Feature Augmentation (552 → 563 dims) ─────────────────────
print("\n[2/6] Augmenting features (552 → 563 dims)...")

def augment_features(X):
    """Add 11 biomarkers: band energies, line-length, Hjorth, skew, kurtosis."""
    N, D = X.shape
    n_bands = 5
    boundaries = np.linspace(0, D, n_bands + 1, dtype=int)
    derived = np.empty((N, 11), dtype=np.float32)
    for i in range(n_bands):
        band = X[:, boundaries[i]:boundaries[i+1]]
        derived[:, i] = np.sum(band ** 2, axis=1)
    diffs = np.diff(X, axis=1)
    derived[:, 5] = np.sum(np.abs(diffs), axis=1)  # line-length
    activity = np.var(X, axis=1) + 1e-10
    derived[:, 6] = activity  # Hjorth activity
    diff_std = np.std(diffs, axis=1) + 1e-10
    derived[:, 7] = diff_std / (np.sqrt(activity))  # Hjorth mobility
    diff2 = np.diff(diffs, axis=1)
    derived[:, 8] = (np.std(diff2, axis=1) + 1e-10) / diff_std / (derived[:, 7] + 1e-10)  # complexity
    mean = np.mean(X, axis=1, keepdims=True)
    centered = X - mean
    m2 = np.mean(centered ** 2, axis=1)
    derived[:, 9] = np.mean(centered ** 3, axis=1) / (m2 ** 1.5 + 1e-10)  # skewness
    derived[:, 10] = np.mean(centered ** 4, axis=1) / (m2 ** 2 + 1e-10) - 3.0  # kurtosis
    return np.concatenate([X, derived], axis=1).astype(np.float32)

X = augment_features(X)
print(f"     Feature dim: {X.shape[1]}")

# ── 3. Subject-wise split ─────────────────────────────────────────
print("\n[3/6] Subject-wise train/val split...")

unique_subj = sorted(set(subjects))
train_subj  = set(unique_subj[:N_TRAIN_SUBJ])
val_subj    = set(unique_subj[N_TRAIN_SUBJ:])

train_mask = np.array([s in train_subj for s in subjects])
val_mask   = ~train_mask

X_train_raw, y_train_raw = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]

print(f"     Train (raw): {len(X_train_raw):,} windows  (seizure={int(y_train_raw.sum()):,})")
print(f"     Val:         {len(X_val):,} windows  (seizure={int(y_val.sum()):,})")

# ── 4. Window-level balancing + seizure augmentation ──────────────
print("\n[4/6] Window-level balancing + seizure augmentation...")

rng = np.random.default_rng(RANDOM_STATE)
seizure_idx = np.where(y_train_raw == 1)[0]
normal_idx  = np.where(y_train_raw == 0)[0]
n_seizure   = len(seizure_idx)

# Undersample normal to 3:1 ratio (keeps more normal diversity)
n_normal_keep = min(n_seizure * 3, len(normal_idx))
sampled_normal = rng.choice(normal_idx, size=n_normal_keep, replace=False)

# Augment seizure windows 3x with noise/scaling
seizure_data = X_train_raw[seizure_idx]
seizure_augmented = []
for _ in range(3):
    noisy = seizure_data + rng.normal(0, 0.03, seizure_data.shape).astype(np.float32)
    scale = rng.uniform(0.9, 1.1, (1, seizure_data.shape[1])).astype(np.float32)
    noisy = noisy * scale
    seizure_augmented.append(noisy)

X_seiz_aug = np.concatenate([X_train_raw[seizure_idx]] + seizure_augmented, axis=0)
y_seiz_aug = np.ones(len(X_seiz_aug), dtype=np.int32)

X_norm = X_train_raw[sampled_normal]
y_norm = np.zeros(len(X_norm), dtype=np.int32)

X_train = np.concatenate([X_seiz_aug, X_norm], axis=0)
y_train = np.concatenate([y_seiz_aug, y_norm], axis=0)

shuffle_idx = rng.permutation(len(X_train))
X_train, y_train = X_train[shuffle_idx], y_train[shuffle_idx]

print(f"     Balanced: {len(X_train):,} windows  "
      f"(seizure={int(y_train.sum()):,} / normal={int((y_train==0).sum()):,})")
print(f"     Ratio: {y_train.mean():.1%} seizure")

# ── 5. Train Models ──────────────────────────────────────────────
print("\n[5/6] Training RF + GBT ensemble...")
t1 = time.time()

rf = RandomForestClassifier(
    n_estimators=400, max_depth=30, min_samples_leaf=3,
    class_weight="balanced", random_state=RANDOM_STATE,
    n_jobs=N_JOBS, verbose=1,
)
rf.fit(X_train, y_train)
print(f"     RF done in {time.time()-t1:.1f}s")

t2 = time.time()
gbt = GradientBoostingClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    min_samples_leaf=10, subsample=0.8,
    random_state=RANDOM_STATE, verbose=1,
)
gbt.fit(X_train, y_train)
print(f"     GBT done in {time.time()-t2:.1f}s")

# Ensemble: average probabilities (on FULL val for AUC)
y_prob_rf  = rf.predict_proba(X_val)[:, 1]
y_prob_gbt = gbt.predict_proba(X_val)[:, 1]
y_prob_full = 0.5 * y_prob_rf + 0.5 * y_prob_gbt

# AUC metrics on full (imbalanced) val set — these are threshold-independent
full_auc_roc = float(roc_auc_score(y_val, y_prob_full))
full_auc_pr  = float(average_precision_score(y_val, y_prob_full))
print(f"     Full val AUC-ROC: {full_auc_roc:.4f}  AUC-PR: {full_auc_pr:.4f}")

# ── 6. Balance validation set for fair evaluation ─────────────────
print("\n[6/6] Balancing val set for evaluation (50/50)...")

val_seiz_idx = np.where(y_val == 1)[0]
val_norm_idx = np.where(y_val == 0)[0]
n_val_seiz = len(val_seiz_idx)

# Undersample normal val windows to match seizure count
val_sampled_norm = rng.choice(val_norm_idx, size=n_val_seiz, replace=False)
val_balanced_idx = np.concatenate([val_seiz_idx, val_sampled_norm])
rng.shuffle(val_balanced_idx)

X_val_bal = X_val[val_balanced_idx]
y_val_bal = y_val[val_balanced_idx]
y_prob = y_prob_full[val_balanced_idx]

print(f"     Balanced val: {len(y_val_bal):,} windows  "
      f"(seizure={int(y_val_bal.sum()):,} / normal={int((y_val_bal==0).sum()):,})")

# Find best threshold on balanced val set
best_thresh, best_f1 = 0.5, 0.0
for t in np.arange(0.02, 0.95, 0.01):
    preds = (y_prob >= t).astype(int)
    score = f1_score(y_val_bal, preds, zero_division=0)
    if score > best_f1:
        best_f1     = score
        best_thresh = float(t)

y_pred = (y_prob >= best_thresh).astype(int)

cm = confusion_matrix(y_val_bal, y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

metrics = {
    "accuracy"    : float(accuracy_score(y_val_bal, y_pred)),
    "f1"          : float(f1_score(y_val_bal, y_pred, zero_division=0)),
    "auc_roc"     : full_auc_roc,
    "auc_pr"      : full_auc_pr,
    "precision"   : float(precision_score(y_val_bal, y_pred, zero_division=0)),
    "recall"      : float(recall_score(y_val_bal, y_pred, zero_division=0)),
    "specificity" : float(tn / max(tn + fp, 1)),
    "threshold"   : best_thresh,
    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    "n_train": int(len(X_train)), "n_val": int(len(y_val_bal)),
    "seizure_ratio": 0.5,
}

# Save model + metrics
joblib.dump(rf, MODELS_DIR / "rf_seizure_detector.pkl")
joblib.dump(gbt, MODELS_DIR / "gbt_seizure_detector.pkl")
with open(MODELS_DIR / "rf_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
with open(MODELS_DIR / "rf_threshold.json", "w") as f:
    json.dump({"threshold": best_thresh}, f, indent=2)

# ── Print results ─────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  RESULTS (RF + GBT Ensemble — Balanced Evaluation)")
print("═" * 60)
print(f"  Accuracy    : {metrics['accuracy']:.4f}")
print(f"  F1 Score    : {metrics['f1']:.4f}   ← primary metric")
print(f"  AUC-ROC     : {metrics['auc_roc']:.4f}")
print(f"  AUC-PR      : {metrics['auc_pr']:.4f}")
print(f"  Precision   : {metrics['precision']:.4f}")
print(f"  Recall      : {metrics['recall']:.4f}  ← seizure sensitivity")
print(f"  Specificity : {metrics['specificity']:.4f}")
print(f"  Threshold   : {best_thresh:.2f}")
print(f"  Confusion   : TP={tp:,}  FP={fp:,}  TN={tn:,}  FN={fn:,}")
print("═" * 60)

# ═══════════════════════════════════════════════════════════════════
# GENERATE ALL PLOTS
# ═══════════════════════════════════════════════════════════════════
print("\nGenerating plots...")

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
ax.set_title("Model Performance Summary\nNeuroGuard RF+GBT Seizure Detector — CHB-MIT")
ax.axhline(0.5, color="grey", ls="--", lw=1, alpha=0.5, label="Random baseline")
ax.legend()
save_plot(fig, "01_metrics_summary.png")

# ── Plot 2: Confusion Matrix ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
cmap = LinearSegmentedColormap.from_list("ng", ["#eff6ff", "#2563eb"])
im = ax.imshow(cm, cmap=cmap)
plt.colorbar(im, ax=ax, fraction=0.046)
for i in range(2):
    for j in range(2):
        label  = {(0,0):"TN",(0,1):"FP",(1,0):"FN",(1,1):"TP"}[(i,j)]
        color  = "white" if cm[i,j] > cm.max()/2 else "black"
        ax.text(j, i, f"{label}\n{cm[i,j]:,}", ha="center", va="center",
                fontsize=14, fontweight="bold", color=color)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Normal","Seizure"]); ax.set_yticklabels(["Normal","Seizure"])
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Confusion Matrix (threshold = {metrics['threshold']:.3f})\n"
             f"TP={tp:,}  FP={fp:,}  TN={tn:,}  FN={fn:,}")
save_plot(fig, "02_confusion_matrix.png")

# ── Plot 3: ROC Curve ────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_val_bal, y_prob)
auc = metrics["auc_roc"]
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, color=C_BLUE, label=f"RF+GBT Ensemble (AUC = {auc:.4f})")
ax.fill_between(fpr, tpr, alpha=0.1, color=C_BLUE)
ax.plot([0,1],[0,1], "k--", lw=1, label="Random (AUC = 0.500)")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — NeuroGuard Seizure Detector")
ax.legend(loc="lower right"); ax.set_xlim(0,1); ax.set_ylim(0,1.02)
save_plot(fig, "03_roc_curve.png")

# ── Plot 4: Precision-Recall Curve ────────────────────────────────
prec_c, rec_c, _ = precision_recall_curve(y_val_bal, y_prob)
ap = metrics["auc_pr"]
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(rec_c, prec_c, color=C_ORANGE, label=f"RF+GBT (AP = {ap:.4f})")
ax.fill_between(rec_c, prec_c, alpha=0.1, color=C_ORANGE)
ax.axhline(0.5, color="grey", ls="--", lw=1.2,
           label="Baseline (prevalence = 0.50)")
ax.scatter(metrics["recall"], metrics["precision"], s=120, color=C_RED, zorder=5,
           label=f"Operating point (thr = {metrics['threshold']:.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve — NeuroGuard")
ax.legend(); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
save_plot(fig, "04_precision_recall_curve.png")

# ── Plot 5: Probability Distribution ─────────────────────────────
p_norm = y_prob[y_val_bal == 0]; p_seiz = y_prob[y_val_bal == 1]
fig, ax = plt.subplots(figsize=(9, 5))
bins = np.linspace(0, 1, 60)
ax.hist(p_norm, bins=bins, color=C_BLUE, alpha=0.6,
        label=f"Normal (n={len(p_norm):,})", density=True)
ax.hist(p_seiz, bins=bins, color=C_RED, alpha=0.75,
        label=f"Seizure (n={len(p_seiz):,})", density=True)
ax.axvline(metrics["threshold"], color="black", ls="--", lw=2,
           label=f"Threshold = {metrics['threshold']:.3f}")
ax.set_xlabel("P(Seizure | window)"); ax.set_ylabel("Density")
ax.set_title("Predicted Probability Distribution — Balanced Validation Set")
ax.legend()
save_plot(fig, "05_probability_distribution.png")

# ── Plot 6: Threshold Sweep ──────────────────────────────────────
thresholds = np.arange(0.005, 0.95, 0.005)
f1s, precs, recs = [], [], []
for t in thresholds:
    p = (y_prob >= t).astype(int)
    f1s.append(f1_score(y_val_bal, p, zero_division=0))
    precs.append(precision_score(y_val_bal, p, zero_division=0))
    recs.append(recall_score(y_val_bal, p, zero_division=0))
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(thresholds, f1s,   color=C_BLUE,  label="F1 Score")
ax.plot(thresholds, precs, color=C_GREEN, label="Precision")
ax.plot(thresholds, recs,  color=C_RED,   label="Recall")
ax.axvline(metrics["threshold"], color="black", ls="--", lw=1.5,
           label=f"Optimal threshold = {metrics['threshold']:.3f}")
ax.set_xlabel("Decision Threshold"); ax.set_ylabel("Score")
ax.set_title("Threshold Sensitivity Analysis")
ax.legend(); ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
save_plot(fig, "06_threshold_sweep.png")

# ── Plot 7: Feature Importance (top 30) ──────────────────────────
imp = rf.feature_importances_
top = np.argsort(imp)[::-1][:30]
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(range(30), imp[top][::-1], color="#7c3aed", alpha=0.8)
ax.set_yticks(range(30))
ax.set_yticklabels([f"Feature {top[::-1][i]}" for i in range(30)], fontsize=9)
ax.set_xlabel("Feature Importance")
ax.set_title("Top 30 Feature Importances — Random Forest (563-dim)")
save_plot(fig, "07_feature_importance.png")

# ── Plot 8: Per-Subject Performance ──────────────────────────────
val_subjects_bal = subjects[val_mask][val_balanced_idx]
per_subj_f1 = {}
for s in sorted(set(val_subjects_bal)):
    m = val_subjects_bal == s
    if m.sum() == 0: continue
    p = (y_prob[m] >= metrics["threshold"]).astype(int)
    per_subj_f1[s] = f1_score(y_val_bal[m], p, zero_division=0)

if per_subj_f1:
    snames = sorted(per_subj_f1); sf1s = [per_subj_f1[s] for s in snames]
    fig, ax = plt.subplots(figsize=(max(7, len(snames)*1.2), 5))
    bars = ax.bar(snames, sf1s,
                  color=[C_GREEN if v >= 0.5 else C_RED for v in sf1s], alpha=0.85)
    ax.axhline(metrics["f1"], color=C_BLUE, ls="--", lw=1.5,
               label=f"Overall F1 = {metrics['f1']:.4f}")
    ax.set_ylim(0, 1.1); ax.set_ylabel("F1 Score"); ax.set_xlabel("Subject")
    ax.set_title("Per-Subject F1 Score — Validation Set")
    ax.legend()
    for bar, val in zip(bars, sf1s):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                f"{val:.3f}", ha="center", fontsize=10, fontweight="bold")
    save_plot(fig, "08_per_subject_f1.png")

print(f"\n{'='*50}")
print(f"All plots saved to: {GRAPHS_DIR}/")
print(f"Models saved to: {MODELS_DIR}/")
print(f"{'='*50}")
print(f"\nPush to S3:")
print(f"  aws s3 sync ./report_graphs s3://eeg-preprocess-storage/random_forest_graphs/ --delete")
print(f"\nDownload to Windows:")
print(f'  scp -i "D:/eeg.pem" -r ubuntu@43.205.214.83:~/EEG-preprocess/report_graphs "d:/major project - NEW/"')

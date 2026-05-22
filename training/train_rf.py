#!/usr/bin/env python3
"""
Fast Random Forest seizure detector — trains in ~5 minutes on EC2.
Uses filterbank features (552-dim) directly. No deep learning required.

Run:
    cd ~/EEG-preprocess
    python3 -m training.train_rf

Output:
    ./models/rf_seizure_detector.pkl   — trained classifier
    ./models/rf_metrics.json           — val metrics (loaded by server.py)
    ./models/rf_threshold.json         — optimal decision threshold
"""

import numpy as np
import json, os, time
from pathlib import Path
from collections import defaultdict

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score,
    confusion_matrix, average_precision_score, precision_recall_curve,
)
import joblib

# ── Config ────────────────────────────────────────────────────────
SPIKES_DIR   = Path("./output/spikes")
MODELS_DIR   = Path("./models")
N_TRAIN_SUBJ = 16        # first 16 subjects → train
RANDOM_STATE = 42
N_JOBS       = -1        # use all cores
# ─────────────────────────────────────────────────────────────────

MODELS_DIR.mkdir(exist_ok=True)

print("\n" + "═" * 60)
print("  NEUROGUARD — Random Forest Seizure Detector")
print("═" * 60)

# ── 1. Load all .npz files ────────────────────────────────────────
print("\n[1/4] Loading filterbank features...")
t0 = time.time()

all_feats, all_labs, file_subjects = [], [], []

for npz_path in sorted(SPIKES_DIR.rglob("*.npz")):
    try:
        d = np.load(npz_path, allow_pickle=True)

        # Prefer filterbank (552-dim); fall back to snn_features (64-dim)
        if "filterbank_features" in d and "snn_labels" in d:
            feats = d["filterbank_features"].astype(np.float32)
            labs  = d["snn_labels"].astype(np.int32)
        elif "snn_features" in d and "snn_labels" in d:
            feats = d["snn_features"].astype(np.float32)
            labs  = d["snn_labels"].astype(np.int32)
        else:
            continue

        if feats.ndim != 2 or len(feats) == 0:
            continue

        # Pad / truncate to 552 dims if filterbank
        target_dim = 552
        if feats.shape[1] < target_dim:
            pad = np.zeros((len(feats), target_dim - feats.shape[1]), dtype=np.float32)
            feats = np.concatenate([feats, pad], axis=1)
        elif feats.shape[1] > target_dim:
            feats = feats[:, :target_dim]

        # Subject-level normalization (prevents patient-specific baseline dominating)
        normal_mask = labs == 0
        if normal_mask.sum() > 10:
            mu  = feats[normal_mask].mean(axis=0)
            std = feats[normal_mask].std(axis=0) + 1e-8
        else:
            mu  = feats.mean(axis=0)
            std = feats.std(axis=0) + 1e-8
        feats = (feats - mu) / std

        subj = npz_path.parent.name   # e.g. "chb01"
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

# ── 2. Subject-wise split ─────────────────────────────────────────
print("\n[2/4] Subject-wise train/val split...")

unique_subj = sorted(set(subjects))
train_subj  = set(unique_subj[:N_TRAIN_SUBJ])
val_subj    = set(unique_subj[N_TRAIN_SUBJ:])

train_mask = np.array([s in train_subj for s in subjects])
val_mask   = ~train_mask

X_train, y_train = X[train_mask], y[train_mask]
X_val,   y_val   = X[val_mask],   y[val_mask]

print(f"     Train: {len(X_train):,} windows  "
      f"(seizure={int(y_train.sum()):,}, subj={sorted(train_subj)})")
print(f"     Val:   {len(X_val):,} windows  "
      f"(seizure={int(y_val.sum()):,}, subj={sorted(val_subj)})")

# ── 3. Train Random Forest ────────────────────────────────────────
print("\n[3/4] Training Random Forest (this takes 3-8 min)...")
t1 = time.time()

clf = RandomForestClassifier(
    n_estimators   = 200,
    max_depth      = 20,
    min_samples_leaf = 10,
    class_weight   = "balanced",   # handles 0.3% seizure prevalence
    random_state   = RANDOM_STATE,
    n_jobs         = N_JOBS,
    verbose        = 1,
)
clf.fit(X_train, y_train)
print(f"     Training done in {time.time()-t1:.1f}s")

# ── 4. Evaluate & find best threshold ────────────────────────────
print("\n[4/4] Evaluating on val set...")

y_prob = clf.predict_proba(X_val)[:, 1]
y_pred = clf.predict(X_val)

# Grid-search threshold on val F1
best_thresh, best_f1 = 0.5, 0.0
for t in np.arange(0.05, 0.95, 0.01):
    preds = (y_prob >= t).astype(int)
    score = f1_score(y_val, preds, zero_division=0)
    if score > best_f1:
        best_f1     = score
        best_thresh = float(t)

y_pred_tuned = (y_prob >= best_thresh).astype(int)

metrics = {
    "f1"           : float(f1_score(y_val, y_pred_tuned, zero_division=0)),
    "auc_roc"      : float(roc_auc_score(y_val, y_prob)),
    "auc_pr"       : float(average_precision_score(y_val, y_prob)),
    "precision"    : float(precision_score(y_val, y_pred_tuned, zero_division=0)),
    "recall"       : float(recall_score(y_val, y_pred_tuned, zero_division=0)),
    "threshold"    : best_thresh,
    "train_subjects": sorted(train_subj),
    "val_subjects"  : sorted(val_subj),
    "n_train"       : int(len(X_train)),
    "n_val"         : int(len(X_val)),
    "seizure_ratio" : float(y.mean()),
}

cm = confusion_matrix(y_val, y_pred_tuned, labels=[0, 1])
if cm.shape == (2, 2):
    tn, fp, fn, tp = cm.ravel()
    metrics["tn"] = int(tn); metrics["fp"] = int(fp)
    metrics["fn"] = int(fn); metrics["tp"] = int(tp)
    metrics["specificity"] = float(tn / max(tn + fp, 1))

# Save everything
joblib.dump(clf, MODELS_DIR / "rf_seizure_detector.pkl")

with open(MODELS_DIR / "rf_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

with open(MODELS_DIR / "rf_threshold.json", "w") as f:
    json.dump({"threshold": best_thresh}, f, indent=2)

# ── Print results ─────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  RESULTS")
print("═" * 60)
print(f"  F1 Score    : {metrics['f1']:.4f}   ← primary metric")
print(f"  AUC-ROC     : {metrics['auc_roc']:.4f}")
print(f"  AUC-PR      : {metrics['auc_pr']:.4f}  ← imbalance-aware")
print(f"  Precision   : {metrics['precision']:.4f}")
print(f"  Recall      : {metrics['recall']:.4f}  ← seizure sensitivity")
print(f"  Specificity : {metrics['specificity']:.4f}")
print(f"  Threshold   : {best_thresh:.2f}  (tuned on val)")
if cm.shape == (2, 2):
    print(f"  Confusion   : TP={tp:,}  FP={fp:,}  TN={tn:,}  FN={fn:,}")
print("═" * 60)
print(f"\n  Saved: {MODELS_DIR}/rf_seizure_detector.pkl")
print(f"  Saved: {MODELS_DIR}/rf_metrics.json\n")

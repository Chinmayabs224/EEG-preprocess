#!/usr/bin/env python3
"""
Standalone CNN seizure detector — same pipeline as train_rf.py.
Uses filterbank features (552→563 dim), window-level balanced training.

Run:
    cd ~/EEG-preprocess
    source .venv/bin/activate
    python3 -m training.train_cnn_standalone
"""

import numpy as np, json, os, time, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score,
    confusion_matrix, average_precision_score, accuracy_score,
    roc_curve, precision_recall_curve,
)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ── Config ────────────────────────────────────────────────────────
SPIKES_DIR   = Path("./output/balanced_spikes")
MODELS_DIR   = Path("./models")
GRAPHS_DIR   = Path("./report_graphs/cnn")
N_TRAIN_SUBJ = 16
RANDOM_STATE = 42
BATCH_SIZE   = 256
EPOCHS       = 60
LR           = 1e-3

MODELS_DIR.mkdir(exist_ok=True); GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(RANDOM_STATE); np.random.seed(RANDOM_STATE)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 11,
    "axes.titlesize": 13, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
    "figure.facecolor": "white", "lines.linewidth": 2,
})
C_BLUE = "#2563eb"; C_RED = "#dc2626"; C_GREEN = "#16a34a"; C_ORANGE = "#ea580c"

def save_plot(fig, name):
    fig.savefig(GRAPHS_DIR / name, bbox_inches="tight"); plt.close(fig)
    print(f"  ✓ {GRAPHS_DIR/name}")

# ── CNN Model ─────────────────────────────────────────────────────
import math
class EEGSpatialCNN(nn.Module):
    def __init__(self, input_dim=563, num_classes=2, dropout=0.4):
        super().__init__()
        self.input_dim = input_dim
        self.grid_size = int(math.ceil(math.sqrt(input_dim)))
        self.padded_dim = self.grid_size ** 2
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.Dropout2d(dropout*0.3),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.Dropout2d(dropout*0.3),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(), nn.Dropout2d(dropout*0.5),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(), nn.AdaptiveAvgPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256*4, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, num_classes),
        )
    def forward(self, x):
        B = x.size(0)
        if self.input_dim < self.padded_dim:
            x = torch.cat([x, torch.zeros(B, self.padded_dim - self.input_dim, device=x.device)], dim=1)
        x = x.view(B, 1, self.grid_size, self.grid_size)
        return self.classifier(self.conv_blocks(x))

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__(); self.alpha = alpha; self.gamma = gamma
    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        alpha_t = torch.where(targets == 1,
            torch.tensor(self.alpha, device=targets.device, dtype=ce.dtype),
            torch.tensor(1.0-self.alpha, device=targets.device, dtype=ce.dtype))
        return (alpha_t * (1 - pt) ** self.gamma * ce).mean()

print("\n" + "═" * 60)
print("  NEUROGUARD — Spatial CNN Seizure Detector")
print("  Window-Level Balanced + Feature Augmentation")
print(f"  Device: {device}")
print("═" * 60)

# ── 1. Load data (same as train_rf.py) ────────────────────────────
print("\n[1/7] Loading filterbank features...")
t0 = time.time()
all_feats, all_labs, file_subjects = [], [], []
for npz_path in sorted(SPIKES_DIR.rglob("*.npz")):
    try:
        d = np.load(npz_path, allow_pickle=True)
        if "filterbank_features" in d: feats = d["filterbank_features"].astype(np.float32)
        elif "snn_features" in d: feats = d["snn_features"].astype(np.float32)
        else: continue
        if feats.ndim != 2 or len(feats) == 0: continue
        n_windows = len(feats)
        if "binary_labels" in d:
            binary = d["binary_labels"].astype(np.int32)
            n_samples = len(binary); window_size = n_samples // n_windows
            labs = np.zeros(n_windows, dtype=np.int32)
            for w in range(n_windows):
                s, e = w * window_size, min((w+1)*window_size, n_samples)
                if binary[s:e].max() > 0: labs[w] = 1
        elif "snn_labels" in d: labs = d["snn_labels"].astype(np.int32)
        else: continue
        target_dim = 552
        if feats.shape[1] < target_dim:
            feats = np.concatenate([feats, np.zeros((len(feats), target_dim-feats.shape[1]), dtype=np.float32)], axis=1)
        elif feats.shape[1] > target_dim: feats = feats[:, :target_dim]
        normal_mask = labs == 0
        if normal_mask.sum() > 10:
            mu, std = feats[normal_mask].mean(0), feats[normal_mask].std(0) + 1e-8
        else:
            mu, std = feats.mean(0), feats.std(0) + 1e-8
        feats = (feats - mu) / std
        subj = npz_path.parent.name
        all_feats.append(feats); all_labs.append(labs); file_subjects.extend([subj]*len(feats))
    except Exception as exc: print(f"  ⚠  Skipped {npz_path.name}: {exc}")

X = np.concatenate(all_feats); y = np.concatenate(all_labs); subjects = np.array(file_subjects)
print(f"     Loaded {len(X):,} windows, {len(set(subjects))} subjects in {time.time()-t0:.1f}s")
print(f"     Seizure prevalence: {y.mean():.3%}")

# ── 2. Feature Augmentation (552 → 563) ──────────────────────────
print("\n[2/7] Augmenting features...")
def augment_features(X):
    N, D = X.shape; n_bands = 5
    boundaries = np.linspace(0, D, n_bands+1, dtype=int)
    derived = np.empty((N, 11), dtype=np.float32)
    for i in range(n_bands): derived[:, i] = np.sum(X[:, boundaries[i]:boundaries[i+1]]**2, axis=1)
    diffs = np.diff(X, axis=1)
    derived[:, 5] = np.sum(np.abs(diffs), axis=1)
    activity = np.var(X, axis=1) + 1e-10; derived[:, 6] = activity
    diff_std = np.std(diffs, axis=1) + 1e-10; derived[:, 7] = diff_std / np.sqrt(activity)
    diff2 = np.diff(diffs, axis=1)
    derived[:, 8] = (np.std(diff2, axis=1) + 1e-10) / diff_std / (derived[:, 7] + 1e-10)
    mean = np.mean(X, axis=1, keepdims=True); centered = X - mean
    m2 = np.mean(centered**2, axis=1)
    derived[:, 9] = np.mean(centered**3, axis=1) / (m2**1.5 + 1e-10)
    derived[:, 10] = np.mean(centered**4, axis=1) / (m2**2 + 1e-10) - 3.0
    return np.concatenate([X, derived], axis=1).astype(np.float32)

X = augment_features(X)
print(f"     Feature dim: {X.shape[1]}")

# ── 3. Subject-wise split ─────────────────────────────────────────
print("\n[3/7] Subject-wise train/val split...")
unique_subj = sorted(set(subjects))
train_subj = set(unique_subj[:N_TRAIN_SUBJ]); val_subj = set(unique_subj[N_TRAIN_SUBJ:])
train_mask = np.array([s in train_subj for s in subjects]); val_mask = ~train_mask
X_train_raw, y_train_raw = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
print(f"     Train: {len(X_train_raw):,}  Val: {len(X_val):,}")

# ── 4. Balance + augment ─────────────────────────────────────────
print("\n[4/7] Balancing training set...")
rng = np.random.default_rng(RANDOM_STATE)
seizure_idx = np.where(y_train_raw == 1)[0]; normal_idx = np.where(y_train_raw == 0)[0]
n_normal_keep = min(len(seizure_idx)*3, len(normal_idx))
sampled_normal = rng.choice(normal_idx, size=n_normal_keep, replace=False)
seizure_data = X_train_raw[seizure_idx]; seizure_augmented = []
for _ in range(3):
    noisy = seizure_data + rng.normal(0, 0.03, seizure_data.shape).astype(np.float32)
    noisy *= rng.uniform(0.9, 1.1, (1, seizure_data.shape[1])).astype(np.float32)
    seizure_augmented.append(noisy)
X_train = np.concatenate([X_train_raw[seizure_idx]] + seizure_augmented + [X_train_raw[sampled_normal]])
y_train = np.concatenate([np.ones(len(seizure_idx)*4, dtype=np.int32), np.zeros(n_normal_keep, dtype=np.int32)])
shuffle_idx = rng.permutation(len(X_train)); X_train, y_train = X_train[shuffle_idx], y_train[shuffle_idx]
print(f"     Balanced: {len(X_train):,} (seizure={int(y_train.sum()):,})")

# ── 5. Train CNN ─────────────────────────────────────────────────
print("\n[5/7] Training Spatial CNN...")
# Create DataLoaders
train_ds = torch.utils.data.TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long))
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

model = EEGSpatialCNN(input_dim=X.shape[1]).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=7, factor=0.5, min_lr=1e-6)
criterion = FocalLoss(alpha=0.75, gamma=2.0)
print(f"     Params: {sum(p.numel() for p in model.parameters()):,}")

history = {"train_loss": [], "train_f1": []}
best_loss = float("inf")
t1 = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train(); total_loss = 0; n = 0; all_p, all_t = [], []
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb); loss = criterion(logits, yb)
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        total_loss += loss.item()*xb.size(0); n += xb.size(0)
        all_p.extend(logits.argmax(1).cpu().numpy()); all_t.extend(yb.cpu().numpy())
    avg_loss = total_loss / n
    train_f1 = f1_score(all_t, all_p, zero_division=0)
    history["train_loss"].append(avg_loss); history["train_f1"].append(train_f1)
    scheduler.step(avg_loss)
    if avg_loss < best_loss:
        best_loss = avg_loss; torch.save(model.state_dict(), MODELS_DIR / "cnn_best.pt")
    if epoch % 5 == 0 or epoch == 1:
        print(f"     Epoch {epoch:03d}/{EPOCHS} | loss={avg_loss:.4f} | F1={train_f1:.3f}")

model.load_state_dict(torch.load(MODELS_DIR / "cnn_best.pt", map_location=device, weights_only=True))
print(f"     CNN done in {time.time()-t1:.1f}s")

# ── 6. Evaluate on balanced val ───────────────────────────────────
print("\n[6/7] Evaluating on balanced val set...")
model.eval()
with torch.no_grad():
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    # Process in chunks to avoid OOM
    y_prob_full = []
    for i in range(0, len(X_val_t), BATCH_SIZE):
        chunk = X_val_t[i:i+BATCH_SIZE]
        probs = F.softmax(model(chunk), dim=1)[:, 1].cpu().numpy()
        y_prob_full.append(probs)
    y_prob_full = np.concatenate(y_prob_full)

full_auc_roc = float(roc_auc_score(y_val, y_prob_full))
full_auc_pr = float(average_precision_score(y_val, y_prob_full))
print(f"     Full val AUC-ROC: {full_auc_roc:.4f}  AUC-PR: {full_auc_pr:.4f}")

# Balance val set 50/50
val_seiz_idx = np.where(y_val == 1)[0]; val_norm_idx = np.where(y_val == 0)[0]
n_val_seiz = len(val_seiz_idx)
val_sampled_norm = rng.choice(val_norm_idx, size=n_val_seiz, replace=False)
val_balanced_idx = np.concatenate([val_seiz_idx, val_sampled_norm]); rng.shuffle(val_balanced_idx)
X_val_bal, y_val_bal = X_val[val_balanced_idx], y_val[val_balanced_idx]
y_prob = y_prob_full[val_balanced_idx]

# Find best threshold
best_thresh, best_f1 = 0.5, 0.0
for t in np.arange(0.02, 0.95, 0.01):
    preds = (y_prob >= t).astype(int)
    score = f1_score(y_val_bal, preds, zero_division=0)
    if score > best_f1: best_f1, best_thresh = score, float(t)

y_pred = (y_prob >= best_thresh).astype(int)
cm = confusion_matrix(y_val_bal, y_pred, labels=[0,1]); tn, fp, fn, tp = cm.ravel()

metrics = {
    "accuracy": float(accuracy_score(y_val_bal, y_pred)),
    "f1": float(f1_score(y_val_bal, y_pred, zero_division=0)),
    "auc_roc": full_auc_roc, "auc_pr": full_auc_pr,
    "precision": float(precision_score(y_val_bal, y_pred, zero_division=0)),
    "recall": float(recall_score(y_val_bal, y_pred, zero_division=0)),
    "specificity": float(tn / max(tn+fp, 1)), "threshold": best_thresh,
    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    "n_train": int(len(X_train)), "n_val": int(len(y_val_bal)),
    "model": "Spatial CNN",
}

with open(MODELS_DIR / "cnn_metrics.json", "w") as f: json.dump(metrics, f, indent=2)

print("\n" + "═" * 60)
print("  RESULTS — Spatial CNN (Balanced Evaluation)")
print("═" * 60)
for k in ["accuracy","f1","auc_roc","auc_pr","precision","recall","specificity","threshold"]:
    print(f"  {k:<14}: {metrics[k]:.4f}")
print(f"  Confusion   : TP={tp:,}  FP={fp:,}  TN={tn:,}  FN={fn:,}")
print("═" * 60)

# ── 7. Plots ──────────────────────────────────────────────────────
print("\n[7/7] Generating plots...")

# Plot 1: Metrics Summary Bar
fig, ax = plt.subplots(figsize=(9,5))
names = ["F1 Score","AUC-ROC","Precision","Recall","Specificity"]
vals = [metrics["f1"], metrics["auc_roc"], metrics["precision"], metrics["recall"], metrics["specificity"]]
colors = [C_BLUE, C_GREEN, C_ORANGE, C_RED, "#7c3aed"]
bars = ax.bar(names, vals, color=colors, alpha=0.85, width=0.5)
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.4f}", ha="center", fontweight="bold", fontsize=11)
ax.set_ylim(0,1.15); ax.set_ylabel("Score")
ax.set_title("Model Performance Summary\nNeuroGuard Spatial CNN — CHB-MIT")
ax.axhline(0.5, color="grey", ls="--", lw=1, alpha=0.5, label="Random baseline"); ax.legend()
save_plot(fig, "01_cnn_metrics_summary.png")

# Plot 2: Confusion Matrix
fig, ax = plt.subplots(figsize=(7,6))
cmap = LinearSegmentedColormap.from_list("ng", ["#eff6ff","#2563eb"])
im = ax.imshow(cm, cmap=cmap); plt.colorbar(im, ax=ax, fraction=0.046)
for i in range(2):
    for j in range(2):
        label = {(0,0):"TN",(0,1):"FP",(1,0):"FN",(1,1):"TP"}[(i,j)]
        color = "white" if cm[i,j] > cm.max()/2 else "black"
        ax.text(j, i, f"{label}\n{cm[i,j]:,}", ha="center", va="center", fontsize=14, fontweight="bold", color=color)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Normal","Seizure"]); ax.set_yticklabels(["Normal","Seizure"])
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"CNN Confusion Matrix (threshold = {metrics['threshold']:.3f})\nTP={tp:,}  FP={fp:,}  TN={tn:,}  FN={fn:,}")
save_plot(fig, "02_cnn_confusion_matrix.png")

# Plot 3: ROC Curve
fpr, tpr, _ = roc_curve(y_val_bal, y_prob)
fig, ax = plt.subplots(figsize=(7,6))
ax.plot(fpr, tpr, color=C_BLUE, label=f"Spatial CNN (AUC = {full_auc_roc:.4f})")
ax.fill_between(fpr, tpr, alpha=0.1, color=C_BLUE)
ax.plot([0,1],[0,1], "k--", lw=1, label="Random"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_title("ROC Curve — Spatial CNN"); ax.legend(loc="lower right")
save_plot(fig, "03_cnn_roc_curve.png")

# Plot 4: PR Curve
prec_c, rec_c, _ = precision_recall_curve(y_val_bal, y_prob)
fig, ax = plt.subplots(figsize=(7,6))
ax.plot(rec_c, prec_c, color=C_ORANGE, label=f"CNN (AP = {full_auc_pr:.4f})")
ax.fill_between(rec_c, prec_c, alpha=0.1, color=C_ORANGE)
ax.axhline(0.5, color="grey", ls="--", lw=1.2, label="Baseline")
ax.scatter(metrics["recall"], metrics["precision"], s=120, color=C_RED, zorder=5, label=f"Operating point")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("PR Curve — Spatial CNN"); ax.legend()
save_plot(fig, "04_cnn_precision_recall.png")

# Plot 5: Probability Distribution
fig, ax = plt.subplots(figsize=(9,5))
bins = np.linspace(0,1,60)
ax.hist(y_prob[y_val_bal==0], bins=bins, color=C_BLUE, alpha=0.6, label="Normal", density=True)
ax.hist(y_prob[y_val_bal==1], bins=bins, color=C_RED, alpha=0.75, label="Seizure", density=True)
ax.axvline(best_thresh, color="black", ls="--", lw=2, label=f"Threshold = {best_thresh:.3f}")
ax.set_xlabel("P(Seizure)"); ax.set_ylabel("Density"); ax.set_title("Probability Distribution — CNN"); ax.legend()
save_plot(fig, "05_cnn_probability_dist.png")

# Plot 6: Training Loss Curve
fig, ax = plt.subplots(figsize=(9,5))
ax.plot(history["train_loss"], color=C_BLUE, label="Train Loss")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Training Loss — Spatial CNN"); ax.legend()
save_plot(fig, "06_cnn_training_loss.png")

print(f"\nAll plots saved to: {GRAPHS_DIR}/")
print(f"Model saved to: {MODELS_DIR}/cnn_best.pt")

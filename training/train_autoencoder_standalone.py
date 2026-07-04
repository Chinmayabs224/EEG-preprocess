#!/usr/bin/env python3
"""
Standalone Deep SVDD + Isolation Forest anomaly detector — same pipeline as train_rf.py.
Uses filterbank features (552→563 dim), window-level balanced evaluation.

Run:
    cd ~/EEG-preprocess
    source .venv/bin/activate
    python3 -m training.train_autoencoder_standalone
"""

import numpy as np, json, os, time, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from sklearn.ensemble import IsolationForest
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
GRAPHS_DIR   = Path("./report_graphs/autoencoder")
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

# ── Deep SVDD Model ───────────────────────────────────────────────
class DeepSVDDNetwork(nn.Module):
    def __init__(self, input_dim, latent_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.2), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Linear(128, latent_dim))
    def forward(self, x): return self.net(x)

class DeepSVDD(nn.Module):
    def __init__(self, input_dim=563, latent_dim=32):
        super().__init__()
        self.input_dim = input_dim; self.latent_dim = latent_dim
        self.network = DeepSVDDNetwork(input_dim, latent_dim)
        self.register_buffer("center", torch.zeros(latent_dim))
        self.center_initialized = False
    def forward(self, x): return self.network(x)
    def init_center(self, X_normal_tensor, device):
        self.eval(); self.to(device)
        with torch.no_grad():
            embeddings = []
            for i in range(0, len(X_normal_tensor), BATCH_SIZE):
                z = self.forward(X_normal_tensor[i:i+BATCH_SIZE].to(device))
                embeddings.append(z)
            center = torch.cat(embeddings).mean(dim=0)
            center[(torch.abs(center) < 0.01)] = 0.01
            self.center = center; self.center_initialized = True
        print(f"     SVDD center initialized (dim={self.latent_dim})")
    def anomaly_score(self, x):
        z = self.forward(x)
        return torch.sum((z - self.center) ** 2, dim=1)

print("\n" + "═" * 60)
print("  NEUROGUARD — Deep SVDD + Isolation Forest Anomaly Detector")
print("  Window-Level Balanced Evaluation")
print(f"  Device: {device}")
print("═" * 60)

# ── 1. Load data ──────────────────────────────────────────────────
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

# ── 2. Feature Augmentation ──────────────────────────────────────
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

X = augment_features(X); FEAT_DIM = X.shape[1]
print(f"     Feature dim: {FEAT_DIM}")

# ── 3. Subject-wise split ─────────────────────────────────────────
print("\n[3/7] Subject-wise train/val split...")
unique_subj = sorted(set(subjects))
train_subj = set(unique_subj[:N_TRAIN_SUBJ])
train_mask = np.array([s in train_subj for s in subjects]); val_mask = ~train_mask
X_train_raw, y_train_raw = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
print(f"     Train: {len(X_train_raw):,}  Val: {len(X_val):,}")

# ── 4. Train SVDD on NORMAL data only ─────────────────────────────
print("\n[4/7] Training Deep SVDD on normal data...")
X_train_normal = X_train_raw[y_train_raw == 0]
print(f"     Normal training windows: {len(X_train_normal):,}")

X_train_tensor = torch.tensor(X_train_normal, dtype=torch.float32)
train_ds = torch.utils.data.TensorDataset(X_train_tensor, torch.zeros(len(X_train_tensor), dtype=torch.long))
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

model = DeepSVDD(input_dim=FEAT_DIM).to(device)
model.init_center(X_train_tensor, device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5, min_lr=1e-6)
print(f"     Params: {sum(p.numel() for p in model.parameters()):,}")

history = {"train_loss": []}
best_loss = float("inf"); t1 = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train(); total_loss = 0; n = 0
    for xb, _ in train_loader:
        xb = xb.to(device)
        z = model(xb); loss = torch.mean(torch.sum((z - model.center)**2, dim=1))
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        total_loss += loss.item()*xb.size(0); n += xb.size(0)
    avg_loss = total_loss / n; history["train_loss"].append(avg_loss)
    scheduler.step(avg_loss)
    if avg_loss < best_loss:
        best_loss = avg_loss; torch.save(model.state_dict(), MODELS_DIR / "autoencoder_best.pt")
    if epoch % 5 == 0 or epoch == 1:
        print(f"     Epoch {epoch:03d}/{EPOCHS} | loss={avg_loss:.6f}")

model.load_state_dict(torch.load(MODELS_DIR / "autoencoder_best.pt", map_location=device, weights_only=True))
print(f"     Deep SVDD done in {time.time()-t1:.1f}s")

# ── 5. Fit Isolation Forest ───────────────────────────────────────
print("\n[5/7] Fitting Isolation Forest on normal data...")
t2 = time.time()
n_if_samples = min(len(X_train_normal), 10000)
if_data = X_train_normal[np.random.choice(len(X_train_normal), n_if_samples, replace=False)]
iso_forest = IsolationForest(n_estimators=200, contamination=0.01, random_state=RANDOM_STATE, n_jobs=-1)
iso_forest.fit(if_data)
print(f"     IF fitted on {n_if_samples:,} samples in {time.time()-t2:.1f}s")

# ── 6. Evaluate combined anomaly score ────────────────────────────
print("\n[6/7] Evaluating on balanced val set...")
model.eval()
with torch.no_grad():
    svdd_scores = []
    for i in range(0, len(X_val), BATCH_SIZE):
        chunk = torch.tensor(X_val[i:i+BATCH_SIZE], dtype=torch.float32).to(device)
        scores = model.anomaly_score(chunk).cpu().numpy()
        svdd_scores.append(scores)
    svdd_scores = np.concatenate(svdd_scores)

# Normalize SVDD scores to [0, 1]
if svdd_scores.max() > svdd_scores.min():
    svdd_norm = (svdd_scores - svdd_scores.min()) / (svdd_scores.max() - svdd_scores.min())
else:
    svdd_norm = np.zeros_like(svdd_scores)

# IF scores
if_raw = -iso_forest.score_samples(X_val)
if if_raw.max() > if_raw.min():
    if_norm = (if_raw - if_raw.min()) / (if_raw.max() - if_raw.min())
else:
    if_norm = np.zeros_like(if_raw)

# Combined anomaly score
y_prob_full = 0.6 * svdd_norm + 0.4 * if_norm

full_auc_roc = float(roc_auc_score(y_val, y_prob_full))
full_auc_pr = float(average_precision_score(y_val, y_prob_full))
print(f"     Full val AUC-ROC: {full_auc_roc:.4f}  AUC-PR: {full_auc_pr:.4f}")

# Balance val 50/50
rng = np.random.default_rng(RANDOM_STATE)
val_seiz_idx = np.where(y_val == 1)[0]; val_norm_idx = np.where(y_val == 0)[0]
n_val_seiz = len(val_seiz_idx)
if n_val_seiz > 0 and len(val_norm_idx) >= n_val_seiz:
    val_sampled_norm = rng.choice(val_norm_idx, size=n_val_seiz, replace=False)
    val_balanced_idx = np.concatenate([val_seiz_idx, val_sampled_norm]); rng.shuffle(val_balanced_idx)
else:
    val_balanced_idx = np.arange(len(y_val))
y_val_bal = y_val[val_balanced_idx]; y_prob = y_prob_full[val_balanced_idx]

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
    "n_train": int(len(X_train_normal)), "n_val": int(len(y_val_bal)),
    "model": "Deep SVDD + Isolation Forest",
}
with open(MODELS_DIR / "autoencoder_metrics.json", "w") as f: json.dump(metrics, f, indent=2)

print("\n" + "═" * 60)
print("  RESULTS — Deep SVDD + IF (Balanced Evaluation)")
print("═" * 60)
for k in ["accuracy","f1","auc_roc","auc_pr","precision","recall","specificity","threshold"]:
    print(f"  {k:<14}: {metrics[k]:.4f}")
print(f"  Confusion   : TP={tp:,}  FP={fp:,}  TN={tn:,}  FN={fn:,}")
print("═" * 60)

# ── 7. Plots ──────────────────────────────────────────────────────
print("\n[7/7] Generating plots...")

fig, ax = plt.subplots(figsize=(9,5))
names = ["F1 Score","AUC-ROC","Precision","Recall","Specificity"]
vals = [metrics["f1"], metrics["auc_roc"], metrics["precision"], metrics["recall"], metrics["specificity"]]
colors = [C_BLUE, C_GREEN, C_ORANGE, C_RED, "#7c3aed"]
bars = ax.bar(names, vals, color=colors, alpha=0.85, width=0.5)
for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.4f}", ha="center", fontweight="bold", fontsize=11)
ax.set_ylim(0,1.15); ax.set_ylabel("Score")
ax.set_title("Model Performance Summary\nNeuroGuard Deep SVDD + IF — CHB-MIT")
ax.axhline(0.5, color="grey", ls="--", lw=1, alpha=0.5, label="Random baseline"); ax.legend()
save_plot(fig, "01_svdd_metrics_summary.png")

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
ax.set_title(f"SVDD+IF Confusion Matrix (threshold = {best_thresh:.3f})\nTP={tp:,}  FP={fp:,}  TN={tn:,}  FN={fn:,}")
save_plot(fig, "02_svdd_confusion_matrix.png")

fpr, tpr, _ = roc_curve(y_val_bal, y_prob)
fig, ax = plt.subplots(figsize=(7,6))
ax.plot(fpr, tpr, color=C_BLUE, label=f"SVDD+IF (AUC = {full_auc_roc:.4f})")
ax.fill_between(fpr, tpr, alpha=0.1, color=C_BLUE)
ax.plot([0,1],[0,1], "k--", lw=1, label="Random"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_title("ROC Curve — Deep SVDD + IF"); ax.legend(loc="lower right")
save_plot(fig, "03_svdd_roc_curve.png")

prec_c, rec_c, _ = precision_recall_curve(y_val_bal, y_prob)
fig, ax = plt.subplots(figsize=(7,6))
ax.plot(rec_c, prec_c, color=C_ORANGE, label=f"SVDD+IF (AP = {full_auc_pr:.4f})")
ax.fill_between(rec_c, prec_c, alpha=0.1, color=C_ORANGE)
ax.axhline(0.5, color="grey", ls="--", lw=1.2, label="Baseline")
ax.scatter(metrics["recall"], metrics["precision"], s=120, color=C_RED, zorder=5, label="Operating point")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("PR Curve — SVDD+IF"); ax.legend()
save_plot(fig, "04_svdd_precision_recall.png")

fig, ax = plt.subplots(figsize=(9,5))
bins = np.linspace(0,1,60)
ax.hist(y_prob[y_val_bal==0], bins=bins, color=C_BLUE, alpha=0.6, label="Normal", density=True)
ax.hist(y_prob[y_val_bal==1], bins=bins, color=C_RED, alpha=0.75, label="Seizure", density=True)
ax.axvline(best_thresh, color="black", ls="--", lw=2, label=f"Threshold = {best_thresh:.3f}")
ax.set_xlabel("Anomaly Score"); ax.set_ylabel("Density"); ax.set_title("Anomaly Score Distribution — SVDD+IF"); ax.legend()
save_plot(fig, "05_svdd_score_dist.png")

fig, ax = plt.subplots(figsize=(9,5))
ax.plot(history["train_loss"], color=C_BLUE, label="SVDD Loss (normal data)")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Training Loss — Deep SVDD"); ax.legend()
save_plot(fig, "06_svdd_training_loss.png")

print(f"\nAll plots saved to: {GRAPHS_DIR}/")
print(f"Model saved to: {MODELS_DIR}/autoencoder_best.pt")

#!/usr/bin/env python3
"""
Run all 5 standalone model training scripts sequentially.
Generates comparison chart at the end.

Run:
    cd ~/EEG-preprocess
    source .venv/bin/activate
    python3 -m training.run_all_models
"""

import subprocess, sys, json, time
import numpy as np
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS_DIR = Path("./models")
GRAPHS_DIR = Path("./report_graphs")
GRAPHS_DIR.mkdir(exist_ok=True)

scripts = [
    ("RF + GBT",          "training.train_rf"),
    ("Spatial CNN",        "training.train_cnn_standalone"),
    ("BiLSTM + Attention", "training.train_lstm_standalone"),
    ("Transformer",        "training.train_transformer_standalone"),
    ("Deep SVDD + IF",     "training.train_autoencoder_standalone"),
]

print("═" * 70)
print("  NEUROGUARD — FULL MODEL TRAINING PIPELINE")
print("═" * 70)
t0 = time.time()

for name, module in scripts:
    print(f"\n{'▓' * 70}")
    print(f"  TRAINING: {name}")
    print(f"{'▓' * 70}\n")
    result = subprocess.run([sys.executable, "-m", module], cwd=".")
    if result.returncode != 0:
        print(f"  ✗ {name} FAILED (exit code {result.returncode})")
    else:
        print(f"  ✓ {name} completed successfully")

# ── Generate comparison chart ─────────────────────────────────────
print(f"\n{'═' * 70}")
print("  GENERATING MODEL COMPARISON CHART")
print(f"{'═' * 70}\n")

metric_files = {
    "RF + GBT":    MODELS_DIR / "rf_metrics.json",
    "CNN":         MODELS_DIR / "cnn_metrics.json",
    "LSTM":        MODELS_DIR / "lstm_metrics.json",
    "Transformer": MODELS_DIR / "transformer_metrics.json",
    "SVDD + IF":   MODELS_DIR / "autoencoder_metrics.json",
}

all_metrics = {}
for name, path in metric_files.items():
    if path.exists():
        with open(path) as f:
            all_metrics[name] = json.load(f)
        print(f"  ✓ Loaded {name}: F1={all_metrics[name].get('f1',0):.4f}  AUC={all_metrics[name].get('auc_roc',0):.4f}")

if len(all_metrics) >= 2:
    # Bar chart comparison
    fig, ax = plt.subplots(figsize=(14, 6))
    models = list(all_metrics.keys())
    metrics_to_plot = ["f1", "auc_roc", "precision", "recall", "specificity"]
    labels = ["F1 Score", "AUC-ROC", "Precision", "Recall", "Specificity"]
    colors = ["#2563eb", "#16a34a", "#ea580c", "#dc2626", "#7c3aed"]

    x = np.arange(len(models))
    width = 0.15

    for i, (metric, label, color) in enumerate(zip(metrics_to_plot, labels, colors)):
        values = [all_metrics[m].get(metric, 0) for m in models]
        bars = ax.bar(x + i * width, values, width, label=label, color=color, alpha=0.85)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison — NeuroGuard Seizure Detection\nCHB-MIT Dataset (Balanced Evaluation)", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(GRAPHS_DIR / "00_model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  ✓ Saved comparison chart: {GRAPHS_DIR}/00_model_comparison.png")

    # Print final table
    print(f"\n{'═' * 80}")
    print("  FINAL RESULTS — ALL MODELS")
    print(f"{'═' * 80}")
    print(f"  {'Model':<20} {'F1':>8} {'AUC-ROC':>8} {'Precision':>10} {'Recall':>8} {'Specificity':>12}")
    print(f"  {'─'*66}")
    for name, m in all_metrics.items():
        print(f"  {name:<20} {m.get('f1',0):>8.4f} {m.get('auc_roc',0):>8.4f} "
              f"{m.get('precision',0):>10.4f} {m.get('recall',0):>8.4f} {m.get('specificity',0):>12.4f}")
    print(f"{'═' * 80}")

    # Save combined results
    with open(MODELS_DIR / "all_model_results.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"  Saved: {MODELS_DIR}/all_model_results.json")

elapsed = time.time() - t0
print(f"\n  Total time: {elapsed/60:.1f} minutes")
print(f"\n  Push all results to S3:")
print(f"    aws s3 sync ./report_graphs s3://eeg-preprocess-storage/all_model_graphs/ --delete")
print(f"    aws s3 sync ./models s3://eeg-preprocess-storage/models/ --delete")

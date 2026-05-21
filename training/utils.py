"""
Shared training utilities: metrics, early stopping, logging, model saving.
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, precision_recall_curve,
)
from typing import Dict, Optional
import logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════
# Focal Loss for class imbalance
# ═════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) for extreme class imbalance.

    Down-weights easy negatives so the model focuses on hard seizure examples.
    With γ=2.0 and α=0.75, a well-classified normal sample (p=0.95) gets
    a loss factor of 0.25 × (0.05)² = 0.000625, while a misclassified seizure
    gets ~0.75 × 1.0 = full weight.

    Parameters
    ----------
    alpha : float
        Weight for the positive (seizure) class. (1 - alpha) for negative.
    gamma : float
        Focusing parameter. Higher = more focus on hard examples.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits : (B, 2) raw model output
        targets : (B,) integer labels {0, 1}
        """
        ce_loss = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)  # probability of correct class

        # Per-sample alpha: α for seizure (1), (1-α) for normal (0)
        # Use 0-dim tensors to avoid shape mismatch on some PyTorch versions
        alpha_t = torch.where(
            targets == 1,
            torch.tensor(self.alpha, device=targets.device, dtype=ce_loss.dtype),
            torch.tensor(1.0 - self.alpha, device=targets.device, dtype=ce_loss.dtype),
        )

        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


def find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
) -> float:
    """
    Grid-search the best probability threshold for seizure detection.

    Parameters
    ----------
    y_true : ground truth labels
    y_prob : predicted probabilities for class 1
    metric : optimization target ('f1' or 'recall')

    Returns
    -------
    float : best threshold value
    """
    best_thresh, best_score = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.02):
        preds = (y_prob >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, preds, zero_division=0)
        else:  # recall
            score = recall_score(y_true, preds, zero_division=0)
        if score > best_score:
            best_score = score
            best_thresh = t
    return float(best_thresh)


# ═════════════════════════════════════════════════════════════════
# Metrics
# ═════════════════════════════════════════════════════════════════

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute classification metrics.
    
    For seizure detection, we prioritize Recall (sensitivity) and F1
    over raw accuracy due to extreme class imbalance.
    """
    # Guard against empty inputs
    if len(y_true) == 0 or len(y_pred) == 0:
        return {
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0,
            "f1": 0.0, "auc_roc": 0.0, "specificity": 0.0,
        }

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": 0.0,
    }

    # Specificity = TN / (TN + FP)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["specificity"] = tn / max(tn + fp, 1)
        metrics["true_positives"] = int(tp)
        metrics["false_positives"] = int(fp)
        metrics["true_negatives"] = int(tn)
        metrics["false_negatives"] = int(fn)

    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            metrics["auc_roc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["auc_roc"] = 0.0
        try:
            metrics["auc_pr"] = average_precision_score(y_true, y_prob)
        except ValueError:
            metrics["auc_pr"] = 0.0

    return metrics


def print_metrics(metrics: Dict[str, float], prefix: str = ""):
    """Pretty-print metrics."""
    print(f"\n{'═' * 55}")
    print(f"  {prefix} Evaluation Results")
    print(f"{'═' * 55}")
    print(f"  Accuracy    : {metrics.get('accuracy', 0):.4f}")
    print(f"  Precision   : {metrics.get('precision', 0):.4f}  ← (False Alarm Control)")
    print(f"  Recall      : {metrics.get('recall', 0):.4f}  ← (Seizure Sensitivity)")
    print(f"  F1 Score    : {metrics.get('f1', 0):.4f}  ← (Primary Metric)")
    print(f"  Specificity : {metrics.get('specificity', 0):.4f}")
    if "auc_roc" in metrics:
        print(f"  AUC-ROC     : {metrics.get('auc_roc', 0):.4f}")
    if "auc_pr" in metrics:
        print(f"  AUC-PR      : {metrics.get('auc_pr', 0):.4f}  ← (Imbalance-Aware)")
    print(f"{'═' * 55}\n")


# ═════════════════════════════════════════════════════════════════
# Early Stopping
# ═════════════════════════════════════════════════════════════════

class EarlyStopping:
    """
    Early stopping to prevent overfitting.
    
    Monitors a metric (e.g., val_loss or val_f1) and stops training
    if no improvement is seen for ``patience`` epochs.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = "min",
        save_path: Optional[str] = None,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.save_path = save_path

        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, score: float, model: nn.Module) -> bool:
        """
        Check if training should stop.
        
        Returns True if should stop.
        """
        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(model)
            return False

        if self.mode == "min":
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)

        if improved:
            self.best_score = score
            self.counter = 0
            self._save_checkpoint(model)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True

        return False

    def _save_checkpoint(self, model: nn.Module):
        if self.save_path:
            torch.save(model.state_dict(), self.save_path)


# ═════════════════════════════════════════════════════════════════
# Weighted Loss for Class Imbalance
# ═════════════════════════════════════════════════════════════════

def get_class_weights(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for CrossEntropyLoss.
    
    For CHB-MIT: ~95% non-seizure, ~5% seizure → seizure weight ≈ 19x.
    """
    counts = np.bincount(labels.astype(int), minlength=2)
    counts = np.maximum(counts, 1)  # avoid division by zero
    total = counts.sum()
    weights = total / (len(counts) * counts)
    weights = weights / weights.sum() * len(counts)  # normalize
    logger.info(f"Class weights: normal={weights[0]:.2f}, seizure={weights[1]:.2f}")
    return torch.tensor(weights, dtype=torch.float32).to(device)


# ═════════════════════════════════════════════════════════════════
# Training History Plotting
# ═════════════════════════════════════════════════════════════════

def plot_training_history(
    history: Dict[str, list],
    save_path: str,
    model_name: str = "Model",
):
    """
    Plot training curves: loss, F1, accuracy over epochs.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"{model_name} Training History", fontsize=16, fontweight="bold")

    # Loss
    axes[0].plot(history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # F1 Score
    if "train_f1" in history:
        axes[1].plot(history["train_f1"], label="Train F1", linewidth=2)
        axes[1].plot(history["val_f1"], label="Val F1", linewidth=2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("F1 Score")
        axes[1].set_title("F1 Score (Primary Metric)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    # AUC-ROC
    if "val_auc" in history:
        axes[2].plot(history["val_auc"], label="Val AUC-ROC", linewidth=2, color="green")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("AUC-ROC")
        axes[2].set_title("AUC-ROC")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved training plot: {save_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str,
    model_name: str = "Model",
):
    """Plot confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    plt.colorbar(im)

    labels = ["Normal", "Seizure"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=14, fontweight="bold")

    # Add text annotations
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=16, fontweight="bold", color=color)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved confusion matrix: {save_path}")


# ═════════════════════════════════════════════════════════════════
# ROC Curve Plot
# ═════════════════════════════════════════════════════════════════

def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str,
    model_name: str = "Model",
):
    """Plot ROC curve with AUC annotation."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, lw=2, color="#4C72B0", label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.fill_between(fpr, tpr, alpha=0.15, color="#4C72B0")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12)
    ax.set_title(f"{model_name} — ROC Curve", fontsize=14, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved ROC curve: {save_path}")


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str,
    model_name: str = "Model",
):
    """Plot Precision-Recall curve with AUC-PR annotation."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0

    # Baseline = prevalence
    prevalence = y_true.mean()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(rec, prec, lw=2, color="#DD8452", label=f"AP = {ap:.4f}")
    ax.axhline(prevalence, color="k", lw=1, ls="--", alpha=0.5,
              label=f"Random (prevalence={prevalence:.4f})")
    ax.fill_between(rec, prec, alpha=0.15, color="#DD8452")
    ax.set_xlabel("Recall (Sensitivity)", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"{model_name} — Precision-Recall Curve", fontsize=14, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved PR curve: {save_path}")


def plot_model_comparison(
    all_results: Dict[str, Dict[str, float]],
    save_path: str,
):
    """
    Bar chart comparing F1, Recall, and AUC-ROC across all models.
    """
    models = [k for k in all_results if k not in ("ensemble_weights",)]
    metrics_to_plot = ["f1", "recall", "auc_roc"]
    labels = ["F1 Score", "Recall (Sensitivity)", "AUC-ROC"]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))

    for i, (metric, label, color) in enumerate(zip(metrics_to_plot, labels, colors)):
        values = [all_results[m].get(metric, 0) for m in models]
        bars = ax.bar(x + i * width, values, width, label=label, color=color, alpha=0.85)
        # Add value labels on top of bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold"
            )

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison — Seizure Detection Performance", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.upper() for m in models], fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved model comparison chart: {save_path}")


# ═════════════════════════════════════════════════════════════════
# Model Saving / Loading Utils
# ═════════════════════════════════════════════════════════════════

def save_model_and_metrics(
    model: nn.Module,
    metrics: Dict[str, float],
    model_name: str,
    save_dir: str,
):
    """Save model weights and metrics as JSON."""
    os.makedirs(save_dir, exist_ok=True)

    model_path = os.path.join(save_dir, f"{model_name}_best.pt")
    torch.save(model.state_dict(), model_path)

    metrics_path = os.path.join(save_dir, f"{model_name}_metrics.json")
    # Convert numpy types to Python types for JSON
    clean_metrics = {k: float(v) if isinstance(v, (np.floating, float)) else int(v)
                     for k, v in metrics.items()}
    with open(metrics_path, "w") as f:
        json.dump(clean_metrics, f, indent=2)

    logger.info(f"Saved {model_name}: {model_path}")
    logger.info(f"Saved metrics: {metrics_path}")

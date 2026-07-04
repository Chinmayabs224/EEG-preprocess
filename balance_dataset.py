"""
balance_dataset.py
==================
Creates a balanced (50/50 seizure / non-seizure) dataset directory
by symlinking selected .npz files from the original spikes/ directory.

Run on EC2:
    python3 balance_dataset.py

Output:
    ~/EEG-preprocess/output/balanced_spikes/  (symlinked .npz files)
    ~/EEG-preprocess/output/processed_chunks/balanced_processing_summary.csv
"""

import os
import random
import shutil
import pandas as pd
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
RANDOM_SEED       = 42
BASE_DIR          = Path("/home/ubuntu/EEG-preprocess/output")
SPIKES_DIR        = BASE_DIR / "spikes"
BALANCED_DIR      = BASE_DIR / "balanced_spikes"
SUMMARY_CSV       = BASE_DIR / "processed_chunks" / "processing_summary.csv"
BALANCED_CSV      = BASE_DIR / "processed_chunks" / "balanced_processing_summary.csv"
# ──────────────────────────────────────────────────────────────────────────────

random.seed(RANDOM_SEED)

# 1. Load summary
print("Loading processing summary...")
df = pd.read_csv(SUMMARY_CSV)
df["has_seizure"] = df["has_seizure"].astype(bool)

seizure_df     = df[df["has_seizure"] == True].reset_index(drop=True)
non_seizure_df = df[df["has_seizure"] == False].reset_index(drop=True)

n_seizure     = len(seizure_df)
n_non_seizure = len(non_seizure_df)

print(f"Original  → Seizure: {n_seizure} | Non-Seizure: {n_non_seizure}")
print(f"Target    → 50/50  : {n_seizure} each (total {n_seizure * 2})")

# 2. Undersample non-seizure to match seizure count
sampled_non_seizure = non_seizure_df.sample(n=n_seizure, random_state=RANDOM_SEED)

balanced_df = pd.concat([seizure_df, sampled_non_seizure], ignore_index=True)
balanced_df = balanced_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)  # shuffle

print(f"\nBalanced  → Seizure: {balanced_df['has_seizure'].sum()} | "
      f"Non-Seizure: {(~balanced_df['has_seizure']).sum()}")

# 3. Create balanced symlink directory
if BALANCED_DIR.exists():
    print(f"\nRemoving existing {BALANCED_DIR} ...")
    shutil.rmtree(BALANCED_DIR)

BALANCED_DIR.mkdir(parents=True)

linked = 0
missing = 0

for _, row in balanced_df.iterrows():
    subject = row["subject_id"]          # e.g.  chb01
    filename = row["filename"]           # e.g.  chb01_03.edf
    npz_name = filename.replace(".edf", ".npz")

    src = SPIKES_DIR / subject / npz_name
    if not src.exists():
        print(f"  [WARN] Missing: {src}")
        missing += 1
        continue

    dst_dir = BALANCED_DIR / subject
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / npz_name

    os.symlink(src, dst)
    linked += 1

print(f"\nSymlinks created : {linked}")
if missing:
    print(f"Missing .npz     : {missing}  (skipped)")

# 4. Save balanced CSV
balanced_df.to_csv(BALANCED_CSV, index=False)
print(f"Balanced summary saved → {BALANCED_CSV}")

# 5. Final verification
print("\n" + "="*55)
print("  FINAL CLASS DISTRIBUTION")
print("="*55)
total = len(balanced_df) - missing
seiz  = int(balanced_df["has_seizure"].sum())
nonseiz = total - seiz
print(f"  Seizure     : {seiz:>4}  ({seiz/total*100:.1f}%)")
print(f"  Non-Seizure : {nonseiz:>4}  ({nonseiz/total*100:.1f}%)")
print(f"  Total       : {total}")
print("="*55)

# 6. Per-subject check
print("\nPer-subject distribution in balanced set:")
grp = balanced_df.groupby("subject_id")["has_seizure"].agg(["sum","count"]).reset_index()
grp.columns = ["subject_id","seizure","total"]
grp["non_seizure"] = grp["total"] - grp["seizure"]
grp["seiz_pct"] = (grp["seizure"] / grp["total"] * 100).round(1)
print(grp.to_string(index=False))

print("\nDone! Use BALANCED_DIR as your spike_dir in training:")
print(f"  spike_dir = '{BALANCED_DIR}'")

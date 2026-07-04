#!/bin/bash
set -e
cd ~/EEG-preprocess
source .venv/bin/activate
echo "=== LSTM + Transformer retrain $(date) ==="
python3 -m training.train_lstm_standalone
python3 -m training.train_transformer_standalone
echo "=== ALL DONE $(date) ==="

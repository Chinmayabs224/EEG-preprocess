#!/bin/bash
# ═══════════════════════════════════════════════════════════════
#  NEUROGUARD — Train All Models (nohup wrapper)
#
#  Usage:
#    chmod +x run_all_nohup.sh
#    nohup ./run_all_nohup.sh > train_all.log 2>&1 &
#    tail -f train_all.log
# ═══════════════════════════════════════════════════════════════

set -e
cd ~/EEG-preprocess
source .venv/bin/activate

echo "════════════════════════════════════════════════════════"
echo "  NEUROGUARD — FULL MODEL TRAINING PIPELINE"
echo "  Started: $(date)"
echo "  GPU: $(python3 -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")')"
echo "════════════════════════════════════════════════════════"

# 1. CNN
echo ""
echo "▓▓▓ [1/4] Training Spatial CNN ▓▓▓"
echo "    Start: $(date)"
python3 -m training.train_cnn_standalone
echo "    Done:  $(date)"

# 2. LSTM
echo ""
echo "▓▓▓ [2/4] Training BiLSTM + Attention ▓▓▓"
echo "    Start: $(date)"
python3 -m training.train_lstm_standalone
echo "    Done:  $(date)"

# 3. Transformer
echo ""
echo "▓▓▓ [3/4] Training Transformer ▓▓▓"
echo "    Start: $(date)"
python3 -m training.train_transformer_standalone
echo "    Done:  $(date)"

# 4. Autoencoder (Deep SVDD + IF)
echo ""
echo "▓▓▓ [4/4] Training Deep SVDD + Isolation Forest ▓▓▓"
echo "    Start: $(date)"
python3 -m training.train_autoencoder_standalone
echo "    Done:  $(date)"

# 5. Generate comparison chart
echo ""
echo "▓▓▓ Generating model comparison chart ▓▓▓"
python3 -c "
import json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS_DIR = Path('./models')
GRAPHS_DIR = Path('./report_graphs')
GRAPHS_DIR.mkdir(exist_ok=True)

metric_files = {
    'RF+GBT':      MODELS_DIR / 'rf_metrics.json',
    'CNN':          MODELS_DIR / 'cnn_metrics.json',
    'LSTM':         MODELS_DIR / 'lstm_metrics.json',
    'Transformer':  MODELS_DIR / 'transformer_metrics.json',
    'SVDD+IF':      MODELS_DIR / 'autoencoder_metrics.json',
}

all_metrics = {}
for name, path in metric_files.items():
    if path.exists():
        with open(path) as f: all_metrics[name] = json.load(f)

if len(all_metrics) >= 2:
    fig, ax = plt.subplots(figsize=(14, 6))
    models = list(all_metrics.keys())
    met = ['f1','auc_roc','precision','recall','specificity']
    lab = ['F1 Score','AUC-ROC','Precision','Recall','Specificity']
    col = ['#2563eb','#16a34a','#ea580c','#dc2626','#7c3aed']
    x = np.arange(len(models)); w = 0.15
    for i,(m,l,c) in enumerate(zip(met,lab,col)):
        vals = [all_metrics[n].get(m,0) for n in models]
        bars = ax.bar(x+i*w, vals, w, label=l, color=c, alpha=0.85)
        for b,v in zip(bars,vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f'{v:.3f}', ha='center', fontsize=8, fontweight='bold')
    ax.set_xticks(x+w*2); ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0,1.15); ax.set_ylabel('Score')
    ax.set_title('Model Comparison — NeuroGuard Seizure Detection\nCHB-MIT Dataset (Balanced Evaluation)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10); ax.grid(axis='y',alpha=0.3)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(GRAPHS_DIR / '00_model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print('  ✓ Saved: report_graphs/00_model_comparison.png')

    print()
    print('═'*80)
    print(f\"  {'Model':<18} {'F1':>8} {'AUC-ROC':>8} {'Precision':>10} {'Recall':>8} {'Specificity':>12}\")
    print('  ' + '─'*66)
    for name, m in all_metrics.items():
        print(f\"  {name:<18} {m.get('f1',0):>8.4f} {m.get('auc_roc',0):>8.4f} {m.get('precision',0):>10.4f} {m.get('recall',0):>8.4f} {m.get('specificity',0):>12.4f}\")
    print('═'*80)

    with open(MODELS_DIR / 'all_model_results.json', 'w') as f:
        json.dump(all_metrics, f, indent=2)
"

echo ""
echo "════════════════════════════════════════════════════════"
echo "  ALL TRAINING COMPLETE"
echo "  Finished: $(date)"
echo "════════════════════════════════════════════════════════"
echo ""
echo "  Sync to S3:"
echo "    aws s3 sync ./report_graphs s3://eeg-preprocess-storage/all_model_graphs/ --delete"
echo "    aws s3 sync ./models s3://eeg-preprocess-storage/models/ --delete"
echo ""
echo "  Download to Windows:"
echo "    scp -i \"D:/eeg.pem\" -r ubuntu@43.205.214.83:~/EEG-preprocess/report_graphs \"d:/major project - NEW/\""
echo "    scp -i \"D:/eeg.pem\" -r ubuntu@43.205.214.83:~/EEG-preprocess/models \"d:/major project - NEW/\""

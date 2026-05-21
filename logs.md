(.venv) ubuntu@ip-172-31-34-33:~/EEG-preprocess$ tail -f training.log
█  Device: cpu
██████████████████████████████████████████████████

Epoch 001/50 │ train_loss=0.002290 │ val_loss=0.003074 │ lr=1.00e-03
Epoch 002/50 │ train_loss=0.000084 │ val_loss=0.000583 │ lr=1.00e-03
Epoch 003/50 │ train_loss=0.000049 │ val_loss=0.000222 │ lr=1.00e-03
Epoch 004/50 │ train_loss=0.000025 │ val_loss=0.000022 │ lr=1.00e-03
Epoch 005/50 │ train_loss=0.000006 │ val_loss=0.000009 │ lr=1.00e-03
Epoch 006/50 │ train_loss=0.000003 │ val_loss=0.000004 │ lr=1.00e-03
Epoch 007/50 │ train_loss=0.000001 │ val_loss=0.000002 │ lr=1.00e-03
^C
(.venv) ubuntu@ip-172-31-34-33:~/EEG-preprocess$ tail -50 training.log
16:09:00 | INFO     | Loading spike-encoded data...
16:09:00 | INFO     | Found 686 .npz files in ./output/spikes
16:09:02 | INFO     | Loaded 686 files from 24 subjects → 1767893 windows (seizure=5704, normal=1762189, ratio=0.32%)
16:09:02 | INFO     | Data loaded in 1.7s
16:09:02 | INFO     | Feature augmentation enabled (64 → 75 dim)
16:09:02 | INFO     | Subject-wise split (24 subjects): train=16 subj (1221691 windows) | val=3 subj (188050 windows) | test=5 subj (358152 windows)
16:09:02 | INFO     |   Train subjects: ['chb01', 'chb04', 'chb06', 'chb07', 'chb08', 'chb10', 'chb11', 'chb12', 'chb13', 'chb16', 'chb17', 'chb18', 'chb19', 'chb20', 'chb21', 'chb24']
16:09:02 | INFO     |   Val subjects  : ['chb03', 'chb15', 'chb23']
16:09:02 | INFO     |   Test subjects : ['chb02', 'chb05', 'chb09', 'chb14', 'chb22']
16:09:02 | INFO     |   Seizure windows: train=3636, val=1394, test=674
16:09:18 | INFO     | FeatureAugmentor fitted: 1221691 samples, derived dim=11, total output dim=75     
16:09:40 | INFO     | Features augmented: train=(1221691, 75)
16:09:40 | INFO     |
────────────────────────────────────────────────────────────
16:09:40 | INFO     |   PHASE 1: DEEP_SVDD Anomaly Detection
16:09:40 | INFO     | ────────────────────────────────────────────────────────────
16:09:40 | INFO     | Autoencoder training: using 1218055 normal windows (discarded 3636 seizure windows from training)
16:09:41 | INFO     | Deep SVDD params: 554,656
/home/ubuntu/EEG-preprocess/.venv/lib/python3.12/site-packages/torch/utils/data/dataloader.py:752: UserWarning: 'pin_memory' argument is set as true but no accelerator is found, then device pinned memory won't be used.
  super().__init__(loader)
16:10:08 | INFO     | Deep SVDD center initialized (dim=32)
/home/ubuntu/EEG-preprocess/.venv/lib/python3.12/site-packages/torch/utils/data/dataloader.py:752: UserWarning: 'pin_memory' argument is set as true but no accelerator is found, then device pinned memory won't be used.
  super().__init__(loader)

████████████████████████████████████████████████████████████
█  EEG SEIZURE DETECTION — ENHANCED MODEL TRAINING
█══════════════════════════════════════════════════════════█
█  Device      : cpu
█  Models      : autoencoder, lstm, cnn, transformer
█  Seq length  : 10 (was 30)
█  Features    : augmented (75d)
█  Seizure aug : True
█  Anomaly     : deep_svdd
█  CNN mode    : spatial
█  Temporal    : smooth=5, persist=3/5
████████████████████████████████████████████████████████████


██████████████████████████████████████████████████
█  DEEP SVDD TRAINING (One-Class Learning)
█  Device: cpu
██████████████████████████████████████████████████

Epoch 001/50 │ train_loss=0.002290 │ val_loss=0.003074 │ lr=1.00e-03
Epoch 002/50 │ train_loss=0.000084 │ val_loss=0.000583 │ lr=1.00e-03
Epoch 003/50 │ train_loss=0.000049 │ val_loss=0.000222 │ lr=1.00e-03
Epoch 004/50 │ train_loss=0.000025 │ val_loss=0.000022 │ lr=1.00e-03
Epoch 005/50 │ train_loss=0.000006 │ val_loss=0.000009 │ lr=1.00e-03
Epoch 006/50 │ train_loss=0.000003 │ val_loss=0.000004 │ lr=1.00e-03
Epoch 007/50 │ train_loss=0.000001 │ val_loss=0.000002 │ lr=1.00e-03
(.venv) ubuntu@ip-172-31-34-33:~/EEG-preprocess$
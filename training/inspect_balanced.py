#!/usr/bin/env python3
import numpy as np
from pathlib import Path

d = Path('./output/balanced_spikes')
files = sorted(d.rglob('*.npz'))
print(f'Total balanced files: {len(files)}')

f = np.load(files[0], allow_pickle=True)
print(f'Keys: {f.files}')
for k in f.files:
    arr = f[k]
    if hasattr(arr, 'shape'):
        print(f'  {k}: shape={arr.shape} dtype={arr.dtype}')
    else:
        print(f'  {k}: {arr}')

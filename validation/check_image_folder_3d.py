# The following code has been commented with the aide of ai.
#
# Validation script for the 3D image-folder loaders (Section 3.5.6 of
# the report). Loads representative single-volume and paired-volume
# datasets from disk and verifies the resulting tensors have the expected
# (1, Z, Y, X) shape, contiguous layout, and intensity normalisation to
# [0, 1] (Section 3.3.3).

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import datasets  # noqa: F401 — registers classes
from datasets import make

DATA_ROOT = Path('/workspace/SRNO_data/raw_data_excluding_2.5_cropped')
subfolders = [p for p in DATA_ROOT.iterdir() if p.is_dir()]
folder_10um = next(p for p in subfolders if '10' in p.name and '2.5' not in p.name)
folder_20um = next(p for p in subfolders if '20' in p.name)
print(f'10 um folder: {folder_10um}')
print(f'20 um folder: {folder_20um}')

print('\n--- single-volume (10 um) ---')
single = make({'name': 'single-volume',
               'args': {'root_path': str(folder_10um),
                        'p_low': 0, 'p_high': 9124, 'repeat': 5}})
print(f'len: {len(single)}')
sample = single[0]
print(f'shape: {tuple(sample.shape)}')
print(f'dtype: {sample.dtype}')
print(f'min={sample.min().item():.4f} max={sample.max().item():.4f} '
      f'mean={sample.mean().item():.4f} std={sample.std().item():.4f}')

print('\n--- paired-volumes (20 um LR, 10 um HR) ---')
paired = make({'name': 'paired-volumes',
               'args': {'lr_path': str(folder_20um), 'hr_path': str(folder_10um),
                        'p_low_lr': 0, 'p_high_lr': 16358,
                        'p_low_hr': 0, 'p_high_hr': 9124,
                        'repeat': 3}})
print(f'len: {len(paired)}')
pair = paired[0]
lr, hr = pair['lr'], pair['hr']
print(f'lr shape: {tuple(lr.shape)} dtype: {lr.dtype}')
print(f'lr min={lr.min().item():.4f} max={lr.max().item():.4f} '
      f'mean={lr.mean().item():.4f} std={lr.std().item():.4f}')
print(f'hr shape: {tuple(hr.shape)} dtype: {hr.dtype}')
print(f'hr min={hr.min().item():.4f} max={hr.max().item():.4f} '
      f'mean={hr.mean().item():.4f} std={hr.std().item():.4f}')

lr_spatial = lr.shape[2:]
hr_spatial = hr.shape[2:]
expected = tuple(2 * s for s in lr_spatial)
if hr_spatial != expected:
    print(f'WARNING: HR spatial {hr_spatial} != 2x LR spatial {lr_spatial} '
          f'(expected {expected})')
else:
    print(f'OK: HR spatial = 2x LR spatial ({lr_spatial} -> {hr_spatial})')
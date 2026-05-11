# The following code has been commented with the aide of ai.
#
# Validation script for the SR3DWrapper data pipeline (Section 3.5.6 of
# the report). Constructs the wrapper in synthetic and paired modes,
# checks that each batch yields the expected dict keys
# ('inp', 'coord', 'cell', 'gt') with sensible shapes, confirms that
# successive calls return different random crops (the random-crop path
# is live), checks that 'synthetic_block' rejects non-integer scales,
# and prints the train/val/test Z-slab ranges to verify the seeded
# partition (Section 3.3.4) is consistent across runs.

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import datasets  # noqa: F401
from datasets import make

DATA_ROOT = Path('/workspace/SRNO_data/raw_data_excluding_2.5_cropped')
FOLDER_10 = str(next(p for p in DATA_ROOT.iterdir()
                     if '10' in p.name and '2.5' not in p.name))
FOLDER_20 = str(next(p for p in DATA_ROOT.iterdir() if '20' in p.name))


def single_vol():
    return make({'name': 'single-volume',
                 'args': {'root_path': FOLDER_10,
                          'p_low': 0, 'p_high': 9124, 'repeat': 4}})


def paired_vol():
    return make({'name': 'paired-volumes',
                 'args': {'lr_path': FOLDER_20, 'hr_path': FOLDER_10,
                          'p_low_lr': 0, 'p_high_lr': 16358,
                          'p_low_hr': 0, 'p_high_hr': 9124, 'repeat': 4}})


def describe(sample):
    inp, coord, cell, gt = sample['inp'], sample['coord'], sample['cell'], sample['gt']
    print(f"  inp   shape={tuple(inp.shape)} dtype={inp.dtype} "
          f"min={inp.min():.4f} max={inp.max():.4f}")
    print(f"  coord shape={tuple(coord.shape)} dtype={coord.dtype} "
          f"min={coord.min():.4f} max={coord.max():.4f}")
    print(f"  cell  shape={tuple(cell.shape)} dtype={cell.dtype} "
          f"values={cell.tolist()}")
    print(f"  gt    shape={tuple(gt.shape)} dtype={gt.dtype} "
          f"min={gt.min():.4f} max={gt.max():.4f}")


def first_voxels(sample):
    return sample['inp'].flatten()[:8].tolist()


def run_mode(name, build_ds):
    print(f"\n=== {name} mode ===")
    if name == 'paired':
        w = make({'name': 'sr-3d',
                  'args': {'mode': name, 'inp_size': 32,
                           'split': 'train', 'augment': True}},
                 args={'dataset': build_ds()})
    else:
        w = make({'name': 'sr-3d',
                  'args': {'mode': name, 'inp_size': 32,
                           'scale_min': 2.0, 'scale_max': 2.0,
                           'split': 'train', 'augment': True}},
                 args={'dataset': build_ds()})
    print(f"  z slab: [{w.z_slab_start}, {w.z_slab_end}) len={w.z_slab_end - w.z_slab_start}")
    s = w[0]
    describe(s)
    s1, s2, s3 = w[0], w[0], w[0]
    diffs = (first_voxels(s1) != first_voxels(s2)) or (first_voxels(s2) != first_voxels(s3))
    print(f"  three [0] calls give different patches: {diffs}")


run_mode('paired', paired_vol)
run_mode('synthetic_trilinear', single_vol)
run_mode('synthetic_block', single_vol)

print("\n=== synthetic_block non-integer scale ===")
w = make({'name': 'sr-3d',
          'args': {'mode': 'synthetic_block', 'inp_size': 32,
                   'scale_min': 1.5, 'scale_max': 1.5,
                   'split': 'train', 'augment': False}},
         args={'dataset': single_vol()})
try:
    w[0]
    print("  FAIL: expected ValueError, none raised")
except ValueError as e:
    print(f"  OK: raised ValueError: {e}")

print("\n=== split slabs (synthetic_trilinear) ===")
for split in ('train', 'val', 'test'):
    w = make({'name': 'sr-3d',
              'args': {'mode': 'synthetic_trilinear', 'inp_size': 32,
                       'scale_min': 2.0, 'scale_max': 2.0,
                       'split': split, 'augment': False}},
             args={'dataset': single_vol()})
    print(f"  {split}: z=[{w.z_slab_start}, {w.z_slab_end}) "
          f"len={w.z_slab_end - w.z_slab_start}")
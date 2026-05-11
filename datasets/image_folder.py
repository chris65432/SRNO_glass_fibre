# The following code has been commented with the aide of ai.
#
# Loaders for the multi-resolution micro-CT volumes used in this work.
# Each scan is stored as a folder of single-slice TIFF files which are
# stacked and intensity-normalised on load. See Section 3.3 of the report
# for the dataset description and Section 3.3.3 for the percentile-clip
# intensity normalisation used here.

import tifffile     # needed for tiff files
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset

from datasets import register


# Reads all TIFFs in a folder, stacks them along Z, clips to the
# [p_low, p_high] intensity window, and rescales to [0, 1].
def load_tiff_stack(folder_path, p_low, p_high):
    """Load a folder of TIFF slices into a normalised (1, Z, Y, X) float32 tensor.

    Percentile-clips raw values to [p_low, p_high] then scales to [0, 1].
    The leading channel dim (1) is required for PyTorch Conv3d compatibility.
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f'TIFF folder not found: {folder_path}')

    files = sorted(list(folder.glob('*.tif')) + list(folder.glob('*.tiff')))    # grab tiff/tif
    if len(files) == 0:
        raise FileNotFoundError(f'No TIFF slices found in: {folder_path}')

    slices = [tifffile.imread(str(f)) for f in files]
    volume = np.stack(slices, axis=0).astype(np.float32)        # (Z, Y, X)

    volume = np.clip(volume, p_low, p_high)     # remove outliers
    if p_high > p_low:
        volume = (volume - p_low) / (p_high - p_low)    # scale to [0, 1]
    else:
        volume = volume - p_low
        ##### maybe change to error instead

    tensor = torch.from_numpy(volume).unsqueeze(0)
    return tensor


# Loads a single volume for synthetic-mode training: HR scan only.
# The synthetic LR is generated downstream by the wrapper.
@register('single-volume')
class SingleVolume(Dataset):

    def __init__(self, root_path, p_low, p_high, repeat=1):
        self.repeat = repeat
        self.volume = load_tiff_stack(root_path, p_low, p_high)

    def __len__(self):
        return self.repeat

    def __getitem__(self, idx):
        return self.volume


# Loads two physically-aligned volumes for paired-mode training:
# the LR scan and the HR scan at the corresponding pair scale (e.g.
# 20 -> 10 um). See Section 3.4.2 of the report for paired training.
@register('paired-volumes')
class PairedVolumes(Dataset):

    def __init__(self, lr_path, hr_path, p_low_lr, p_high_lr,
                 p_low_hr, p_high_hr, repeat=1):
        self.repeat = repeat
        self.lr_volume = load_tiff_stack(lr_path, p_low_lr, p_high_lr)
        self.hr_volume = load_tiff_stack(hr_path, p_low_hr, p_high_hr)

    def __len__(self):
        return self.repeat

    def __getitem__(self, idx):
        return {'lr': self.lr_volume, 'hr': self.hr_volume}
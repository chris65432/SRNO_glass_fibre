# The following code has been commented with the aide of ai.
#
# Wrapper that turns a raw volume (single or paired) into LR/HR patch
# pairs at train/val/test time. This file is nearly completely rewritten
# from the 2D SRNO baseline and is central to the methodology of this
# work --- see Sections 3.3 and 3.4 of the report. Specifically:
#   - Z-slab train/val/test partition: Section 3.3.4
#   - Synthetic-mode trilinear downsampling: Section 3.4.1
#   - Synthetic-mode block downsampling: Section 3.4.1 (alternative)
#   - Paired-mode sampling: Section 3.4.2
#   - Additive synthetic-LR / HR noise (used in Stage 2): Section 3.8.2

import random
import math

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from datasets import register
from utils import make_coord_3d


@register('sr-3d')
class SR3DWrapper(Dataset):

    def __init__(self, dataset, mode, inp_size, scale_min=1.0, scale_max=2.0,
                 split='train', split_seed=42,
                 train_frac=0.6, val_frac=0.2, test_frac=0.2,
                 buffer_size=16, augment=False,
                 noise_std_lr=0.0, noise_std_hr=0.0):

        if mode not in ('paired', 'synthetic_trilinear', 'synthetic_block'):
            raise ValueError(f"mode must be one of 'paired', 'synthetic_trilinear', "
                             f"'synthetic_block'; got {mode!r}")
        if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
            raise ValueError(f"train_frac + val_frac + test_frac must sum to 1.0; "
                             f"got {train_frac + val_frac + test_frac}")
        if split not in ('train', 'val', 'test'):
            raise ValueError(f"split must be one of 'train', 'val', 'test'; got {split!r}")

        self.dataset = dataset
        self.mode = mode
        self.inp_size = inp_size
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.split = split
        self.augment = augment
        self.buffer_size = buffer_size
        self.noise_std_lr = noise_std_lr
        self.noise_std_hr = noise_std_hr

        item = self.dataset[0]
        if mode == 'paired':
            hr_shape = item['hr'].shape
        else:
            hr_shape = item.shape
        D, self.H, self.W = hr_shape[-3], hr_shape[-2], hr_shape[-1]

        # Z-axis partition into train/val/test slabs (Section 3.3.4 of the
        # report). Slab sizes are floor-proportional to the requested
        # fractions; any rounding remainder goes to train. A `buffer_size`
        # gap between slabs prevents patches from straddling the boundary.
        max_hr_patch = int(math.ceil(inp_size * scale_max))
        sampleable = D - 2 * buffer_size
        if sampleable <= 0:
            raise ValueError(f"Volume Z={D} too small for 2x buffer_size={buffer_size}")

        train_Z = int(math.floor(sampleable * train_frac))
        val_Z = int(math.floor(sampleable * val_frac))
        test_Z = int(math.floor(sampleable * test_frac))
        remainder = sampleable - (train_Z + val_Z + test_Z)
        train_Z += remainder

        # Slab order along Z is randomised by `split_seed` (default 42)
        # to remove any systematic train/test correlation with depth.
        slab_sizes_by_label = {'train': train_Z, 'val': val_Z, 'test': test_Z}
        labels_in_order = ['train', 'val', 'test']
        random.Random(split_seed).shuffle(labels_in_order)

        starts = {}
        ends = {}
        cursor = 0
        for i, label in enumerate(labels_in_order):
            size = slab_sizes_by_label[label]
            starts[label] = cursor
            ends[label] = cursor + size
            cursor += size
            if i < len(labels_in_order) - 1:
                cursor += buffer_size

        self.z_slab_start = starts[split]
        self.z_slab_end = ends[split]

        if self.z_slab_end - self.z_slab_start < max_hr_patch:
            raise ValueError(
                f"Split '{split}' slab [{self.z_slab_start}, {self.z_slab_end}) "
                f"is only {self.z_slab_end - self.z_slab_start} voxels, "
                f"smaller than max HR patch {max_hr_patch}."
            )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        # Paired mode: LR and HR patches come from physically corresponding
        # regions of two independently acquired scans (Section 3.4.2).
        # Coordinates are sampled in LR space and doubled to give the HR
        # window so the two patches cover the same physical region.
        if self.mode == 'paired':
            scale = 2.0
            hr_vol = item['hr']
            lr_vol = item['lr']
            hr_patch_size = self.inp_size * 2
            lr_patch_size = self.inp_size

            lr_z_low = (self.z_slab_start + 1) // 2
            lr_z_high = (self.z_slab_end - hr_patch_size) // 2
            lr_y_high = (self.H - hr_patch_size) // 2
            lr_x_high = (self.W - hr_patch_size) // 2
            lr_z0 = random.randint(lr_z_low, lr_z_high)
            lr_y0 = random.randint(0, lr_y_high)
            lr_x0 = random.randint(0, lr_x_high)
            z0, y0, x0 = 2 * lr_z0, 2 * lr_y0, 2 * lr_x0

            hr_patch = hr_vol[:, z0:z0 + hr_patch_size,
                                 y0:y0 + hr_patch_size,
                                 x0:x0 + hr_patch_size].contiguous()
            lr_patch = lr_vol[:, lr_z0:lr_z0 + lr_patch_size,
                                 lr_y0:lr_y0 + lr_patch_size,
                                 lr_x0:lr_x0 + lr_patch_size].contiguous()
        # Synthetic modes: sample a single HR patch from the active slab
        # and derive LR from it deterministically. Section 3.4.1 of the
        # report. The scale is drawn from [scale_min, scale_max] each
        # call, which gives the arbitrary-scale training signal.
        else:
            scale = random.uniform(self.scale_min, self.scale_max)
            hr_vol = item
            hr_patch_size = round(self.inp_size * scale)
            lr_patch_size = self.inp_size

            z0 = random.randint(self.z_slab_start, self.z_slab_end - hr_patch_size)
            y0 = random.randint(0, self.H - hr_patch_size)
            x0 = random.randint(0, self.W - hr_patch_size)

            hr_patch = hr_vol[:, z0:z0 + hr_patch_size,
                                 y0:y0 + hr_patch_size,
                                 x0:x0 + hr_patch_size].contiguous()

            # Default synthetic mode used throughout the report: F.interpolate
            # with trilinear kernel produces a smoothed LR with no PSF
            # mismatch (the synthetic-vs-paired comparison hinges on this).
            if self.mode == 'synthetic_trilinear':
                lr_patch = F.interpolate(hr_patch.unsqueeze(0),
                                         size=(lr_patch_size,) * 3,
                                         mode='trilinear',
                                         align_corners=False).squeeze(0)
            # Block-average alternative: closer to a CT-acquisition model
            # but requires an integer scale factor.
            else:
                if hr_patch_size % lr_patch_size != 0:
                    raise ValueError(
                        f"synthetic_block requires integer scale: "
                        f"hr_patch_size={hr_patch_size} not divisible by "
                        f"lr_patch_size={lr_patch_size} (scale={scale})"
                    )
                block = hr_patch_size // lr_patch_size
                lr_patch = F.avg_pool3d(hr_patch.unsqueeze(0),
                                        kernel_size=block, stride=block).squeeze(0)

        # Optional additive Gaussian noise. Used in Stage 2 of the
        # experimental design (Section 3.8.2) to sweep the synthetic-LR
        # noise level and locate the matching-sigma calibration point.
        if self.noise_std_lr > 0:
            lr_patch = lr_patch + torch.randn_like(lr_patch) * self.noise_std_lr
        if self.noise_std_hr > 0:
            hr_patch = hr_patch + torch.randn_like(hr_patch) * self.noise_std_hr

        if self.augment:
            if random.random() < 0.5:
                hr_patch = hr_patch.flip(-3); lr_patch = lr_patch.flip(-3)
            if random.random() < 0.5:
                hr_patch = hr_patch.flip(-2); lr_patch = lr_patch.flip(-2)
            if random.random() < 0.5:
                hr_patch = hr_patch.flip(-1); lr_patch = lr_patch.flip(-1)
            if random.random() < 0.5:
                hr_patch = hr_patch.transpose(-2, -1).contiguous()
                lr_patch = lr_patch.transpose(-2, -1).contiguous()

        # Build the HR query grid and subsample to N=inp_size^3 random
        # coordinates. Subsampling keeps the memory cost of each training
        # batch bounded and is the standard SRNO training-time trick.
        hr_coord = make_coord_3d(hr_patch.shape[-3:], flatten=False)
        hr_gt = hr_patch

        n_hr = hr_patch_size ** 3
        n_lr = self.inp_size ** 3
        idx_perm = torch.randperm(n_hr)[:n_lr]
        hr_coord_flat = hr_coord.contiguous().view(-1, 3)[idx_perm]
        hr_gt_flat = hr_gt.contiguous().view(1, -1)[:, idx_perm]
        hr_coord = hr_coord_flat.view(self.inp_size, self.inp_size, self.inp_size, 3)
        hr_gt = hr_gt_flat.view(1, self.inp_size, self.inp_size, self.inp_size)

        # Cell-size vector: per-axis physical extent of an HR voxel in
        # normalised [-1, 1] coordinates, consumed by the SRNO decoder.
        cell = torch.tensor([2 / hr_patch_size] * 3, dtype=torch.float32)

        return {
            'inp': lr_patch,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_gt,
        }
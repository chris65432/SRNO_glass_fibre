# The following code has been commented with the aide of ai.
#
# Validation script for the full 3D SRNO model (Section 3.5.6 of the
# report). Five sub-tests: (1) end-to-end shape check at LR 16^3 -> HR
# 32^3, (2) arbitrary-scale check at HR 48^3 and 24^3 from the same LR,
# (3) memory at a realistic training size LR 32^3 -> HR 64^3, (4)
# backward pass produces finite loss, and (5) the 'identity-at-scale=1'
# correctness anchor: model(lr) should hover near F.interpolate(lr,
# 'trilinear') because of the additive grid-sample residual at the
# output (Section 3.5.4 of the report).

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
import models
from models import make
from utils import make_coord_3d

device = torch.device('cuda')

model = make({
    'name': 'sronet-3d',
    'args': {
        'encoder_spec': {'name': 'edsr-baseline-3d', 'args': {}},
        'width': 256,
        'blocks': 16,
    },
}).to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f'Parameter count: {n_params:,}')


def make_hr_coord(hr_shape, batch):
    c = make_coord_3d(hr_shape, flatten=False)
    c = c.unsqueeze(0).expand(batch, *c.shape).contiguous()
    return c.to(device)


def make_cell(hr_shape, batch):
    cell = torch.tensor([2 / hr_shape[0], 2 / hr_shape[1], 2 / hr_shape[2]],
                        dtype=torch.float32)
    return cell.unsqueeze(0).expand(batch, 3).contiguous().to(device)


print('\n=== Test 1: shapes at small size ===')
lr = torch.randn(2, 1, 16, 16, 16, device=device)
hr_shape = (32, 32, 32)
coord = make_hr_coord(hr_shape, batch=2)
cell = make_cell(hr_shape, batch=2)
print(f'LR shape:    {tuple(lr.shape)}')
print(f'coord shape: {tuple(coord.shape)}')
print(f'cell shape:  {tuple(cell.shape)}')
with torch.no_grad():
    out = model(lr, coord, cell)
print(f'Output shape: {tuple(out.shape)} (expected (2, 1, 32, 32, 32))')

out_min = out.min().item(); out_max = out.max().item()
out_mean = out.mean().item(); out_std = out.std().item()
print(f'Output min={out_min:.4f} max={out_max:.4f} mean={out_mean:.4f} std={out_std:.4f}')
if out.abs().max().item() > 100:
    print('WARNING: output abs().max() > 100, values look exploding')
if out_std < 1e-6:
    print('WARNING: output std < 1e-6, network looks dead')


print('\n=== Test 2: arbitrary-scale ===')
lr1 = torch.randn(1, 1, 16, 16, 16, device=device)
for hr_shape in [(48, 48, 48), (24, 24, 24)]:
    coord = make_hr_coord(hr_shape, batch=1)
    cell = make_cell(hr_shape, batch=1)
    with torch.no_grad():
        out = model(lr1, coord, cell)
    print(f'HR={hr_shape} -> output {tuple(out.shape)}')


print('\n=== Test 3: memory at realistic training size ===')
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(device)
lr = torch.randn(2, 1, 32, 32, 32, device=device)
hr_shape = (64, 64, 64)
coord = make_hr_coord(hr_shape, batch=2)
cell = make_cell(hr_shape, batch=2)
with torch.no_grad():
    out = model(lr, coord, cell)
peak = torch.cuda.max_memory_allocated(device)
print(f'LR (2,1,32,32,32), HR (64,64,64) -> output {tuple(out.shape)}')
print(f'Peak GPU memory: {peak / 1024**2:.1f} MiB')


print('\n=== Test 4: backward pass ===')
lr = torch.randn(2, 1, 16, 16, 16, device=device)
hr_shape = (32, 32, 32)
coord = make_hr_coord(hr_shape, batch=2)
cell = make_cell(hr_shape, batch=2)
out = model(lr, coord, cell)
target = torch.randn_like(out)
loss = F.mse_loss(out, target)
loss.backward()
if torch.isnan(loss):
    print(f'FAIL: loss is NaN')
else:
    print(f'Backward OK, loss = {loss.item():.4f}')


print('\n=== Test 5: identity-approximation at scale=1 ===')
lr = torch.randn(1, 1, 32, 32, 32, device=device)
hr_shape = (32, 32, 32)
coord = make_hr_coord(hr_shape, batch=1)
cell = make_cell(hr_shape, batch=1)
with torch.no_grad():
    out = model(lr, coord, cell)
    trilin = F.interpolate(lr, size=hr_shape, mode='trilinear', align_corners=False)
diff = (out - trilin).abs().mean().item()
print(f'mean |sronet(lr) - trilinear(lr)| = {diff:.4f}')
if diff > 10:
    print('WARNING: diff > 10, residual path deviates a lot from bilinear skip')
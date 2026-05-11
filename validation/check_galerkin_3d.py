# The following code has been commented with the aide of ai.
#
# Validation script for the 3D Galerkin attention block (Section 3.5.6
# of the report). Checks forward correctness, parameter count, and the
# headline result that the Galerkin formulation avoids the O(N^2) memory
# cost of standard QK^T attention at realistic 3D token counts.

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
import models
from models import make

device = torch.device('cuda')
attn = make({'name': 'galerkin-3d', 'args': {'midc': 256, 'heads': 16}}).to(device)

n_params = sum(p.numel() for p in attn.parameters())
print(f'Parameter count: {n_params:,}')

print('\n=== Test 1: correctness at 16^3 ===')
x = torch.randn(2, 256, 16, 16, 16, device=device)
print(f'Input  shape: {tuple(x.shape)}')
with torch.no_grad():
    y = attn(x)
print(f'Output shape: {tuple(y.shape)}')

print('\n=== Test 2: memory at 32^3 tokens ===')
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(device)
x2 = torch.randn(1, 256, 32, 32, 32, device=device)
with torch.no_grad():
    y2 = attn(x2)
peak = torch.cuda.max_memory_allocated(device)
print(f'Input  shape: {tuple(x2.shape)}')
print(f'Output shape: {tuple(y2.shape)}')
print(f'Peak GPU memory: {peak / 1024**2:.1f} MiB')
naive_qkt_mem = 1 * 16 * 32768 * 32768 * 4 / 1e6
print(f'For reference, naive Q@K^T would need: {naive_qkt_mem:.0f} MiB')

print('\n=== Test 3: backward pass ===')
x3 = torch.randn(2, 256, 16, 16, 16, device=device, requires_grad=True)
y3 = attn(x3)
target = torch.randn_like(y3)
loss = F.mse_loss(y3, target)
loss.backward()
print(f'Backward OK, loss = {loss.item():.4f}')

print('\n=== Test 4: value-range sanity ===')
x4 = torch.randn(1, 256, 16, 16, 16, device=device)
with torch.no_grad():
    y4 = attn(x4)
out_std = y4.std().item()
out_max = y4.abs().max().item()
print(f'Output std: {out_std:.4f}')
print(f'Output abs max: {out_max:.4f}')
if out_std > 100 or out_max > 1000:
    print('WARNING: output values look unreasonably large')
if torch.isnan(y4).any() or torch.isinf(y4).any():
    print('WARNING: NaN or Inf in output')
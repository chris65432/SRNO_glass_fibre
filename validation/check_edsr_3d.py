# The following code has been commented with the aide of ai.
#
# Validation script for the 3D EDSR encoder. Part of the 2D-to-3D
# validation suite described in Section 3.5.6 of the report. Reports the
# parameter count and forward/backward peak memory at representative
# 3D shapes, and asserts that gradient checkpointing (Section 3.6) is a
# pure memory optimisation by comparing checkpointed and non-checkpointed
# forward outputs and gradients on identical inputs.

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
import models
from models import make

device = torch.device('cuda')
model = make({'name': 'edsr-baseline-3d', 'args': {}}).to(device)

# Section 3.5.5 of the report --- parameter count is one of the headline
# figures used to verify the 3D port is the expected size.
n_params = sum(p.numel() for p in model.parameters())
print(f'Parameter count: {n_params:,}')

# Single forward at LR=32^3 to confirm the encoder runs end-to-end and to
# capture its peak GPU memory.
torch.cuda.reset_peak_memory_stats(device)
x = torch.randn(2, 1, 32, 32, 32, device=device)
print(f'Input shape:  {tuple(x.shape)}')
with torch.no_grad():
    y = model(x)
print(f'Output shape: {tuple(y.shape)}')
peak = torch.cuda.max_memory_allocated(device)
print(f'Peak GPU memory (fwd, 32^3): {peak / 1024**2:.1f} MiB')

model.zero_grad()
x2 = torch.randn(2, 1, 32, 32, 32, device=device, requires_grad=False)
y2 = model(x2)
target = torch.randn_like(y2)
loss = F.mse_loss(y2, target)
loss.backward()
print(f'Backward pass OK, loss = {loss.item():.4f}')

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(device)
x_big = torch.randn(1, 1, 64, 64, 64, device=device)
print(f'\nBigger input shape:  {tuple(x_big.shape)}')
with torch.no_grad():
    y_big = model(x_big)
print(f'Bigger output shape: {tuple(y_big.shape)}')
peak_big = torch.cuda.max_memory_allocated(device)
print(f'Peak GPU memory (fwd, 64^3): {peak_big / 1024**2:.1f} MiB')

# === Gradient checkpointing equivalence + memory savings ===
print('\n=== Gradient checkpointing ===')
torch.manual_seed(42)
model_plain = make({'name': 'edsr-baseline-3d', 'args': {'n_colors': 1}}).to(device)
torch.manual_seed(42)
model_chkpt = make({'name': 'edsr-baseline-3d', 'args': {
    'n_colors': 1,
    'gradient_checkpointing': True,
    'checkpoint_every': 4,
}}).to(device)
for (n1, p1), (_, p2) in zip(model_plain.named_parameters(), model_chkpt.named_parameters()):
    assert torch.equal(p1, p2), f'param mismatch at {n1} between plain and chkpt models'

# Forward equivalence in train mode (forward path math is identical; only
# the backward memory pattern differs).
model_plain.train(); model_chkpt.train()
x_eq = torch.randn(1, 1, 16, 16, 16, device=device)
y_plain = model_plain(x_eq)
y_chkpt = model_chkpt(x_eq)
max_err = (y_plain - y_chkpt).abs().max().item()
print(f'Train-mode forward |Δ|_max: {max_err:.2e}  (must be ~0)')
assert max_err < 1e-5, 'forward outputs should match exactly between plain and chkpt'

# Backward succeeds in both, gradients finite.
model_plain.zero_grad(); model_chkpt.zero_grad()
target = torch.randn_like(y_plain)
F.mse_loss(y_plain, target).backward()
F.mse_loss(y_chkpt, target).backward()
ok_p = all(torch.isfinite(p.grad).all() for p in model_plain.parameters() if p.grad is not None)
ok_c = all(torch.isfinite(p.grad).all() for p in model_chkpt.parameters() if p.grad is not None)
print(f'Plain grads all-finite: {ok_p};  Chkpt grads all-finite: {ok_c}')
assert ok_p and ok_c, 'gradients must be finite under both modes'

# Per-parameter gradient equivalence (recomputation should reproduce gradients exactly).
g_max_err = 0.0
for (_, p1), (_, p2) in zip(model_plain.named_parameters(), model_chkpt.named_parameters()):
    g_max_err = max(g_max_err, (p1.grad - p2.grad).abs().max().item())
print(f'Per-param grad |Δ|_max: {g_max_err:.2e}  (small numerical drift expected)')
assert g_max_err < 1e-4, 'gradient equivalence failed beyond tolerance'

# Memory comparison at a larger spatial size — only meaningful on CUDA.
if device.type == 'cuda':
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    model_plain.zero_grad()
    x_big2 = torch.randn(1, 1, 48, 48, 48, device=device)
    F.mse_loss(model_plain(x_big2), torch.randn(1, 64, 48, 48, 48, device=device)).backward()
    peak_p = torch.cuda.max_memory_allocated(device)

    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    model_chkpt.zero_grad()
    x_big3 = torch.randn(1, 1, 48, 48, 48, device=device)
    F.mse_loss(model_chkpt(x_big3), torch.randn(1, 64, 48, 48, 48, device=device)).backward()
    peak_c = torch.cuda.max_memory_allocated(device)

    print(f'Peak GPU memory at 48^3 (fwd+bwd, plain): {peak_p / 1024**2:.1f} MiB')
    print(f'Peak GPU memory at 48^3 (fwd+bwd, chkpt): {peak_c / 1024**2:.1f} MiB')
    print(f'Activation memory savings: {100 * (1 - peak_c / peak_p):.1f}%')
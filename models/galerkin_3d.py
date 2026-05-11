# The following code has been commented with the aide of ai.
#
# 3D Galerkin attention block --- the operator-theoretic kernel-integral
# stage of SRNO, described in Section 3.5.3 of the report. The Galerkin
# formulation avoids the O(N^2) QK^T memory cost of standard attention,
# which is essential at 3D token counts.
# Stage 3 of the experimental design (Section 3.8.3) varies the number
# of these blocks (T=2 default, T=3 ablation).

import torch
import torch.nn as nn

from models import register

# Custom LayerNorm matching the upstream 2D implementation; normalises
# over the per-head channel dim only (last axis).
class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)

        out = (x - mean) / (std + self.eps)
        out = self.weight * out + self.bias
        return out

@register('galerkin-3d')
class simple_attn(nn.Module):
    def __init__(self, midc, heads):
        super().__init__()

        self.headc = midc // heads
        self.heads = heads
        self.midc = midc

        # Single 1x1x1 projection produces Q, K, V together (cheaper than
        # three separate convolutions).
        self.qkv_proj = nn.Conv3d(midc, 3*midc, 1)
        # Post-attention point-wise MLP (two 1x1x1 convs with GELU).
        self.o_proj1 = nn.Conv3d(midc, midc, 1)
        self.o_proj2 = nn.Conv3d(midc, midc, 1)

        # LayerNorm on K and V is the Galerkin twist: it gives the K^T V
        # matrix a bounded operator norm, which is what avoids the
        # softmax(QK^T) construction.
        self.kln = LayerNorm((self.heads, 1, self.headc))
        self.vln = LayerNorm((self.heads, 1, self.headc))

        self.act = nn.GELU()

    def forward(self, x, name='0'):
        B, C, D, H, W = x.shape
        bias = x  # residual path for the attention block

        # Flatten the (D, H, W) volume to a token sequence and split into
        # multi-head Q, K, V.
        qkv = self.qkv_proj(x).permute(0, 2, 3, 4, 1).reshape(B, D*H*W, self.heads, 3*self.headc)
        qkv = qkv.permute(0, 2, 1, 3)
        q, k, v = qkv.chunk(3, dim=-1)

        k = self.kln(k)
        v = self.vln(v)


        # Galerkin attention: compute K^T V first (size headc x headc),
        # then Q (K^T V). This is O(N) in token count, vs O(N^2) for
        # standard attention --- the key memory saving in 3D.
        v = torch.matmul(k.transpose(-2,-1), v) / (D*H*W)
        v = torch.matmul(q, v)
        v = v.permute(0, 2, 1, 3).reshape(B, D, H, W, C)

        # Residual + feed-forward block (similar to a transformer encoder).
        ret = v.permute(0, 4, 1, 2, 3) + bias
        bias = self.o_proj2(self.act(self.o_proj1(ret))) + bias

        return bias

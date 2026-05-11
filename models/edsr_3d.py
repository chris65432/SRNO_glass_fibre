# The following code has been commented with the aide of ai.
#
# 3D extension of the EDSR encoder used as the lifting/feature stage of
# the SRNO 3D model. All 2D convolutions are replaced by Conv3d --- see
# Section 3.5.1 of the report. The gradient-checkpointing path described
# in Section 3.6 of the report also lives here and is shown in the
# code-snippet figure attached to that section.

import torch.nn as nn
from argparse import Namespace
from torch.utils.checkpoint import checkpoint

from models import register


# 3D analogue of the conv helper used throughout EDSR.
def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv3d(in_channels, out_channels, kernel_size,
                     padding=(kernel_size // 2), bias=bias)


# Pre-activation residual block: conv -> ReLU -> conv, with a scaled
# skip connection. `res_scale` < 1 stabilises training when stacking many
# blocks (EDSR convention).
class ResBlock(nn.Module):
    def __init__(self, conv, n_feats, kernel_size, bias=True,
                 act=nn.ReLU(True), res_scale=1):
        super().__init__()
        m = [conv(n_feats, n_feats, kernel_size, bias=bias),
             act,
             conv(n_feats, n_feats, kernel_size, bias=bias)]
        self.body = nn.Sequential(*m)
        self.res_scale = res_scale

    def forward(self, x):
        return self.body(x).mul(self.res_scale) + x


# 3D EDSR encoder: head conv -> N residual blocks -> tail conv -> global
# residual skip. Output channel count is `n_feats` (256 in this work).
class EDSR3D(nn.Module):
    def __init__(self, args, conv=default_conv):
        super().__init__()
        n_resblocks = args.n_resblocks
        n_feats = args.n_feats
        kernel_size = 3
        act = nn.ReLU(True)

        # head: input volume -> n_feats channels.
        self.head = nn.Sequential(conv(args.n_colors, n_feats, kernel_size))

        # body: n_resblocks ResBlocks plus a final 3x3x3 conv (tail).
        m_body = [ResBlock(conv, n_feats, kernel_size, act=act,
                           res_scale=args.res_scale)
                  for _ in range(n_resblocks)]
        m_body.append(conv(n_feats, n_feats, kernel_size))
        self.body = nn.Sequential(*m_body)

        self.out_dim = n_feats

        # Trades compute for activation memory by recomputing intermediate
        # activations during backward. Only active when training and enabled.
        # `self.body` structure is unchanged so existing .pth state-dicts load.
        self.use_grad_checkpointing = bool(getattr(args, 'gradient_checkpointing', False))
        self.checkpoint_every = int(getattr(args, 'checkpoint_every', 4))

    def forward(self, x):
        x = self.head(x)
        identity = x  # global EDSR residual skip
        if self.use_grad_checkpointing and self.training:
            # body = [ResBlock x N, tail_conv]; checkpoint ResBlocks in chunks,
            # run tail conv normally. Skipped in eval since there's no backward.
            n_blocks = len(self.body) - 1
            tail_conv = self.body[-1]
            for i in range(0, n_blocks, self.checkpoint_every):
                seg = [self.body[j] for j in range(i, min(i + self.checkpoint_every, n_blocks))]
                # _seg=seg binds the current chunk (avoids late-binding closure).
                def run_seg(h, _seg=seg):
                    for blk in _seg:
                        h = blk(h)
                    return h
                x = checkpoint(run_seg, x, use_reentrant=False)
            x = tail_conv(x)
        else:
            x = self.body(x)
        return x + identity


@register('edsr-baseline-3d')
def make_edsr_baseline_3d(n_resblocks=16, n_feats=64, res_scale=1, n_colors=1,
                          gradient_checkpointing=False, checkpoint_every=4):
    args = Namespace()
    args.n_resblocks = n_resblocks
    args.n_feats = n_feats
    args.res_scale = res_scale
    args.n_colors = n_colors
    args.gradient_checkpointing = gradient_checkpointing
    args.checkpoint_every = checkpoint_every
    return EDSR3D(args)
# The following code has been commented with the aide of ai.
#
# 3D SRNO full model. Wires the encoder, the 8-corner local-ensemble
# feature aggregation, T Galerkin attention blocks, and the MLP decoder
# with the trilinear-grid-sample residual. The whole architecture is
# described in Section 3.5 of the report:
#   - Encoder (EDSR3D):              Section 3.5.1
#   - Local-ensemble aggregation:    Section 3.5.2 (8 corners in 3D vs 4 in 2D)
#   - Galerkin attention (T blocks): Section 3.5.3
#   - Output decoder + residual:     Section 3.5.4
#   - Parameter count:               Section 3.5.5

import torch
import torch.nn as nn
import torch.nn.functional as F

import models
from models.galerkin_3d import simple_attn
from models import register
from utils import make_coord_3d


@register('sronet-3d')
class SRNO3D(nn.Module):

    def __init__(self, encoder_spec, width=256, blocks=16, num_attention_layers=2):
        super().__init__()
        self.width = width
        # T parameter for the attention-depth ablation (Section 3.8.3 of
        # the report). Default 2; the Stage 3 ablation uses 3.
        self.num_attention_layers = num_attention_layers
        self.encoder = models.make(encoder_spec)
        # Channel count: 8 corners x (encoder features + relative coord)
        # plus the 3 cell-size scalars (Section 3.5.2).
        self.conv00 = nn.Conv3d((self.encoder.out_dim + 3) * 8 + 3, self.width, 1)

        # Built as `self.conv{i}` attributes (i = 0..num_attention_layers-1)
        # so that with the default num_attention_layers=2 the module names and
        # state_dict keys match the previous hardcoded `self.conv0`/`self.conv1`
        # exactly, keeping existing Stage 1 / Stage 2 checkpoints loadable.
        for i in range(num_attention_layers):
            setattr(self, f'conv{i}', simple_attn(self.width, blocks))

        # Decoder MLP: two 1x1x1 convs projecting width -> 256 -> 1.
        self.fc1 = nn.Conv3d(self.width, 256, 1)
        self.fc2 = nn.Conv3d(256, 1, 1)

    # Caches the encoder features on the module so query_rgb can reuse
    # them across multiple query batches without re-encoding the LR input.
    def gen_feat(self, inp):
        self.inp = inp
        self.feat = self.encoder(inp)
        return self.feat

    # Produces HR predictions at the supplied query coordinates by
    # gathering features at each of the 8 LR corners around the query and
    # passing them through attention + decoder. See Section 3.5.2.
    def query_rgb(self, coord, cell):
        feat = self.feat
        grid = 0

        pos_lr = make_coord_3d(feat.shape[-3:], flatten=False).cuda() \
            .permute(3, 0, 1, 2) \
            .unsqueeze(0).expand(feat.shape[0], 3, *feat.shape[-3:])

        # Half-voxel offsets along each axis; combined as +/- (rz, ry, rx)
        # they point to the 8 corner LR voxels surrounding each HR query.
        rz = 2 / feat.shape[-3] / 2
        ry = 2 / feat.shape[-2] / 2
        rx = 2 / feat.shape[-1] / 2
        vz_lst = [-1, 1]
        vy_lst = [-1, 1]
        vx_lst = [-1, 1]
        eps_shift = 1e-6

        # Iterate the 8 corners: 2 x 2 x 2 (vs 2 x 2 = 4 in the 2D case).
        rel_coords = []
        feat_s = []
        areas = []
        for vz in vz_lst:
            for vy in vy_lst:
                for vx in vx_lst:

                    coord_ = coord.clone()
                    coord_[:, :, :, :, 0] += vz * rz + eps_shift
                    coord_[:, :, :, :, 1] += vy * ry + eps_shift
                    coord_[:, :, :, :, 2] += vx * rx + eps_shift
                    coord_.clamp_(-1 + 1e-6, 1 - 1e-6)

                    feat_ = F.grid_sample(
                        feat, coord_.flip(-1),
                        mode='nearest', align_corners=False
                    )

                    old_coord = F.grid_sample(
                        pos_lr, coord_.flip(-1),
                        mode='nearest', align_corners=False
                    )
                    rel_coord = coord.permute(0, 4, 1, 2, 3) - old_coord
                    rel_coord[:, 0, :, :, :] *= feat.shape[-3]
                    rel_coord[:, 1, :, :, :] *= feat.shape[-2]
                    rel_coord[:, 2, :, :, :] *= feat.shape[-1]

                    # 'Area' here is actually the 3D analogue: a volume
                    # weight used in the local-ensemble aggregation.
                    area = torch.abs(
                        rel_coord[:, 0, :, :, :]
                        * rel_coord[:, 1, :, :, :]
                        * rel_coord[:, 2, :, :, :]
                    )
                    areas.append(area + 1e-9)

                    rel_coords.append(rel_coord)
                    feat_s.append(feat_)

        rel_cell = cell.clone()
        rel_cell[:, 0] *= feat.shape[-3]
        rel_cell[:, 1] *= feat.shape[-2]
        rel_cell[:, 2] *= feat.shape[-1]

        tot_area = torch.stack(areas).sum(dim=0)

        # Swap diagonally-opposite corners so each corner gets the volume
        # weight of its opposite neighbour (this is the trilinear-interp
        # weighting in disguise). 8-corner extension of the 2D 4-corner
        # ensemble; see Section 3.5.2 of the report.
        for i in range(4):
            j = 7 - i
            tmp = areas[i]
            areas[i] = areas[j]
            areas[j] = tmp

        for index, area in enumerate(areas):
            feat_s[index] = feat_s[index] * (area / tot_area).unsqueeze(1)

        grid = torch.cat(
            [*rel_coords, *feat_s,
             rel_cell.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                     .repeat(1, 1, coord.shape[1], coord.shape[2], coord.shape[3])],
            dim=1,
        )

        # Lifting projection into the working channel width (256), then
        # T Galerkin attention blocks.
        x = self.conv00(grid)
        for i in range(self.num_attention_layers):
            x = getattr(self, f'conv{i}')(x, i)

        # MLP decoder producing the learned per-voxel correction.
        feat = x
        ret = self.fc2(F.gelu(self.fc1(feat)))

        # Add the trilinear-interpolated LR residual: the model learns a
        # correction on top of the classical interpolation baseline
        # (Section 3.5.4 of the report). This residual path is also the
        # 'correctness anchor' tested by validation/check_sronet_3d.py.
        ret = ret + F.grid_sample(
            self.inp, coord.flip(-1),
            mode='bilinear', padding_mode='border', align_corners=False,
        )
        return ret

    def forward(self, inp, coord, cell):
        self.gen_feat(inp)
        return self.query_rgb(coord, cell)
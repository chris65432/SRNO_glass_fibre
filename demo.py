# The following code has been commented with the aide of ai.
#
# Single-image 2D demo script kept from the original SRNO codebase.
# The 3D experiments in this work are run via train.py / test.py with the
# YAML configurations; this script is preserved for reference and as a
# quick visual sanity check.

import argparse
import os
from PIL import Image

import torch
from torchvision import transforms

import models
from utils import make_coord
from test import batched_predict


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='input.png')
    parser.add_argument('--model')
    parser.add_argument('--scale')
    parser.add_argument('--output', default='output.png')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    scale_max = 4
    
    img = transforms.ToTensor()(Image.open(args.input).convert('RGB'))
    model = models.make(torch.load(args.model)['model'], load_sd=True).cuda()
    # Compute HR query grid at the requested upsampling factor and the
    # per-voxel cell-size vector required by SRNO.
    h = int(img.shape[-2] * int(args.scale))
    w = int(img.shape[-1] * int(args.scale))
    scale = h / img.shape[-2]
    coord = make_coord((h, w), flatten=False).cuda()
    cell = torch.ones(1,2).cuda()
    cell[:, 0] *= 2 / h
    cell[:, 1] *= 2 / w

    # Clip the cell factor at scale_max to match the training-time scale range.
    cell_factor = max(scale/scale_max, 1)
    #pred = batched_predict(model, ((img - 0.5) / 0.5).cuda().unsqueeze(0),
    #    coord.unsqueeze(0), cell_factor*cell, bsize=300).squeeze(0)
    pred = model(((img - 0.5) / 0.5).cuda().unsqueeze(0),coord.unsqueeze(0), cell_factor*cell).squeeze(0)
    pred = (pred * 0.5 + 0.5).clamp(0, 1).reshape(3, h, w).cpu()
    transforms.ToPILImage()(pred).save(args.output)

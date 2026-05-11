# The following code has been commented with the aide of ai.
#
# Evaluation entry point. Computes mean test-set PSNR for a trained model
# checkpoint over the deterministically-sampled test region (N=500 patches
# per cell in this work). See Section 3.7 of the report for the evaluation
# methodology and Section 4 for the reported PSNR numbers.

import argparse
import os
import math

import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import datasets
import models
import utils


# Computes the average PSNR over the supplied loader. Predictions are
# de-normalised back into the [0, 1] intensity range before being compared
# against the HR target.
def eval_psnr(loader, model, data_norm=None, verbose=False):
    model.eval()

    if data_norm is None:
        data_norm = {
            'inp': {'sub': [0], 'div': [1]},
            'gt': {'sub': [0], 'div': [1]}
        }
    t = data_norm['inp']
    inp_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1, 1).cuda()
    inp_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1, 1).cuda()
    t = data_norm['gt']
    gt_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1, 1).cuda()
    gt_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1, 1).cuda()

    metric_fn = utils.calc_psnr

    val_res = utils.Averager()

    pbar = tqdm(loader, leave=False, desc='val')
    for batch in pbar:
        for k, v in batch.items():
            batch[k] = v.cuda(non_blocking=True)

        inp = (batch['inp'] - inp_sub) / inp_div
        coord = batch['coord']
        cell = batch['cell']

        # Inference + de-normalisation + clamp to the valid intensity range,
        # then PSNR against the un-normalised HR target.
        with torch.no_grad():
            pred = model(inp, coord, cell)
            pred = pred * gt_div + gt_sub
            pred.clamp_(0, 1)
            res = metric_fn(pred, batch['gt'])

        val_res.add(res.item(), inp.shape[0])

        if verbose:
            pbar.set_description('val {:.4f}'.format(val_res.item()))

    return val_res.item()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',default='./configs/test_srno.yaml')
    parser.add_argument('--model')
    parser.add_argument('--gpu', default='1')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    #print(os.environ['CUDA_VISIBLE_DEVICES'])

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    spec = config['test_dataset']
    dataset = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})
    loader = DataLoader(dataset, batch_size=spec['batch_size'],
        num_workers=8, pin_memory=True, shuffle=False)

    model_spec = torch.load(args.model)['model']
    model = models.make(model_spec, load_sd=True).cuda()


    import time
    t1= time.time()
    res = eval_psnr(loader, model,
        data_norm=config.get('data_norm'),
        verbose=True)
    t2 =time.time()
    print('result: {:.4f}'.format(res), utils.time_text(t2-t1))

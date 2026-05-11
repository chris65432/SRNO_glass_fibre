# The following code has been commented with the aide of ai.
#
# Learning-rate scheduler used during training. Performs a linear warm-up
# from base_lr to (multiplier * base_lr) over the first `total_epoch`
# epochs, then hands off to an inner scheduler (cosine annealing in the
# YAML configuration). See Section 3.6 of the report for the training
# procedure and Section 3.9 for the YAML-driven configuration system.

from torch.optim.lr_scheduler import _LRScheduler
import torch
#import matplotlib.pyplot as plt

class GradualWarmupScheduler(_LRScheduler):
    def __init__(self, optimizer, multiplier, total_epoch, after_scheduler=None):
        self.multiplier = multiplier            # final-to-initial LR ratio
        self.total_epoch = total_epoch          # epochs over which to warm up
        self.after_scheduler = after_scheduler  # scheduler to use after warm-up
        self.finished = False
        super().__init__(optimizer)

    def get_lr(self):
        # After the warm-up window, defer to the inner scheduler.
        if self.last_epoch > self.total_epoch:
            if self.after_scheduler:
                if not self.finished:
                    # Promote inner scheduler's base LRs to the post-warm-up value
                    # so cosine annealing starts from the correct peak.
                    self.after_scheduler.base_lrs = [base_lr * self.multiplier for base_lr in self.base_lrs]
                    self.finished = True
                return self.after_scheduler.get_lr()
            return [base_lr * self.multiplier for base_lr in self.base_lrs]

        # During warm-up: linearly interpolate base_lr -> multiplier*base_lr.
        return [base_lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.) for base_lr in self.base_lrs]


    def step(self, epoch=None, metrics=None):
        if self.finished and self.after_scheduler:
            # Once warm-up is finished, step the inner scheduler with epoch offset.
            if epoch is None:
                self.after_scheduler.step(None)
            else:
                self.after_scheduler.step(epoch - self.total_epoch)
        else:
            return super(GradualWarmupScheduler, self).step(epoch)

'''
if __name__ == '__main__':
    v = torch.zeros(10)
    optim = torch.optim.SGD([v], lr=0.01)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 100, eta_min=0, last_epoch=-1)
    scheduler = GradualWarmupScheduler(optim, multiplier=8, total_epoch=5, after_scheduler=cosine_scheduler)
    a = []
    b = []
    for epoch in range(1, 100):
        scheduler.step(epoch)
        a.append(epoch)
        b.append(optim.param_groups[0]['lr'])
        print(epoch, optim.param_groups[0]['lr'])

    plt.plot(a,b)
    plt.show()
'''

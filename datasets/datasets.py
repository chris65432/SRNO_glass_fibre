# The following code has been commented with the aide of ai.
#
# Lightweight dataset registry used by the YAML-driven configuration system.
# Datasets and wrappers self-register here via the @register decorator, then
# train.py / test.py construct them by name through make(). See Section 3.9
# of the report for the configuration layout.

import copy # for keeping original dataset_args


datasets = {}


# Class decorator: dataset classes annotate themselves with a string name
# (e.g. 'single-volume', 'paired-volumes', 'sr-3d') used in YAML configs.
def register(name): # takes string name
    def decorator(cls): # takes class
        datasets[name] = cls    # uses both via closure mechanism
        return cls
    return decorator


# Instantiates a registered dataset from a {'name': ..., 'args': {...}} spec.
# The optional `args` overrides individual fields without mutating the spec.
def make(dataset_spec, args=None):
    if args is not None:
        dataset_args = copy.deepcopy(dataset_spec['args'])
        dataset_args.update(args)   # overwrite values
    else:
        dataset_args = dataset_spec['args']
    dataset = datasets[dataset_spec['name']](**dataset_args)    # create dataset
    return dataset

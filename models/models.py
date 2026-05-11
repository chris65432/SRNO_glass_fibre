# The following code has been commented with the aide of ai.
#
# Model registry. Mirrors datasets/datasets.py: each model class registers
# itself by name and is instantiated by the YAML-driven configuration
# (Section 3.9 of the report). When load_sd is True, the saved state-dict
# (model weights) is loaded as well --- this is how checkpoints are
# resumed during training and reloaded for evaluation.

import copy


models = {}


def register(name):
    def decorator(cls):
        models[name] = cls
        return cls
    return decorator


def make(model_spec, args=None, load_sd=False):
    if args is not None:
        model_args = copy.deepcopy(model_spec['args'])
        model_args.update(args)
    else:
        model_args = model_spec['args']
    model = models[model_spec['name']](**model_args)
    if load_sd:
        model.load_state_dict(model_spec['sd'])
    return model

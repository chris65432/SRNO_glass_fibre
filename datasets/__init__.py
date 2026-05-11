# The following code has been commented with the aide of ai.
#
# Package init for the datasets module. Exposes the register/make registry
# helpers and imports the image-folder loaders and SR wrappers so they
# self-register at import time.

from .datasets import register, make
from . import image_folder
from . import wrappers

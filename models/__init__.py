# The following code has been commented with the aide of ai.
#
# Package init for the models module. The 2D variants (edsr, rdn, sronet,
# galerkin) are retained from the upstream SRNO codebase for reference;
# the 3D variants (edsr_3d, galerkin_3d, sronet_3d) implement the
# volumetric architecture described in Section 3.5 of the report.

from .models import register, make
from . import edsr, rdn
from . import edsr_3d

from . import sronet, galerkin, galerkin_3d, sronet_3d
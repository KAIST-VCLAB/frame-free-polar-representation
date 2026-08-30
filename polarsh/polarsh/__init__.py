from .config import sys_info, __version__ as __version__
from .util import Tictoc
from .numeric import *
from .sphere import *
from .SH import *
from .image import *
from .vis import *
from .SHCoeff import *
from .grid import *
from .load_data import data_dir

# `grid.MuellerField` / `grid.ScalarField` / `grid.StokesField` are module names that
# collide with the classes of the same name re-exported above. At runtime the class wins,
# but the `import *` wildcard makes type checkers bind the module instead, so e.g.
# `psh.MuellerField` loses its type. Re-export the classes explicitly to disambiguate.
from .grid import (ScalarField as ScalarField, StokesField as StokesField,
                   MuellerField as MuellerField)
import sys
import platform
from importlib.metadata import version as _dist_version, PackageNotFoundError
import numpy, scipy
import numba, quaternionic, spherical
import matplotlib, OpenGL, vispy, jupyter_rfb, ipykernel, ipywidgets

try:
    __version__ = _dist_version("polarsh")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

def sys_info():
    out = '\n'.join([
        'Platform:     %s' % platform.platform(),
        'Python:       %s' % str(sys.version).replace('\n', ' '),
        'PolarSH:      %s' % __version__,
        '# [Numerical computation] ==============',
        'NumPy:        %s' % numpy.__version__,
        'SciPy:        %s' % scipy.__version__,
        'Numba:        %s' % numba.__version__,
        'quaternionic: %s' % quaternionic.__version__,
        'spherical:    %s' % spherical.__version__,
        '# [Visualization] ======================',
        'Matplotlib:   %s' % matplotlib.__version__,
        'PyOpenGL:     %s' % OpenGL.__version__,
        'VisPy:        %s' % vispy.__version__,
        'IPyKernel:    %s' % ipykernel.__version__,
        'IPyWidgets:   %s' % ipywidgets.__version__,
        'jupyter_rfb:  %s' % jupyter_rfb.__version__
    ])

    return out
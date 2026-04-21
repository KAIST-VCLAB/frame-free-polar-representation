import sys
import platform
import numpy, scipy
import numba, quaternionic, spherical
import matplotlib, OpenGL, vispy, jupyter_rfb, ipykernel, ipywidgets

def sys_info():
    out = '\n'.join([
        'Platform:     %s' % platform.platform(),
        'Python:       %s' % str(sys.version).replace('\n', ' '),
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
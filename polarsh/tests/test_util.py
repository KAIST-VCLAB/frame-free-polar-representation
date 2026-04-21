import numpy as np
import polarsh as psh
from tempfile import TemporaryDirectory
def test_ArgFormatter():
    def foo_xyzu(x, y=0, /, z=1, *args, u=2, **kargs):
        return x+y
    
    formatter = psh.util.ArgFormatter(foo_xyzu, "x:{x}, y:{y}, z:{z}, u:{u}")
    assert formatter(-1) == 'x:-1, y:0, z:1, u:2'
    assert formatter(-1, 1) == 'x:-1, y:1, z:1, u:2'
    assert formatter(-1, z=2) == 'x:-1, y:0, z:2, u:2'
    assert formatter(-1, u=3) == 'x:-1, y:0, z:1, u:3'
    assert formatter(10, 20, 30, 1, 1, u=40) == 'x:10, y:20, z:30, u:40'

    def foo_shape(x):
        return x.shape
    
    formatter = psh.util.ArgFormatter(foo_shape, "shape: {x.shape}")
    assert formatter(np.zeros((3, 4, 5))) == 'shape: (3, 4, 5)'
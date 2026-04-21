import numpy as np
from polarsh.numeric import *
import pytest

def test_mul_as_comp():
    x = np.arange(10.0).reshape(5, 2)
    y = x + 0.1
    xy_as_comp = mul_as_comp(x, y)
    
    x_comp = vec2comp(x)
    y_comp = vec2comp(y)
    xy_w_conversion = comp2vec(x_comp * y_comp)
    out = np.empty_like(x)
    mul_as_comp(x, y, out=out)
    assert np.allclose(xy_as_comp, xy_w_conversion)
    assert np.allclose(xy_as_comp, out)

    assert np.allclose(comp2vec(x_comp * 1j), mul_comp_as_comp(x, 1j))
    assert np.allclose(comp2vec(x_comp * y_comp), mul_comp_as_comp(x, y_comp))

def test_indexing_frac():
    for arr in [np.arange(3.0), np.arange(9.0).reshape(3, 3)]:
        assert np.allclose(indexing_frac(arr, 0.0), arr[0])
        assert np.allclose(indexing_frac(arr, 0.25), (3*arr[0] + arr[1])/4)
        assert np.allclose(indexing_frac(arr, 0.5), (arr[0] + arr[1])/2)
        assert np.allclose(indexing_frac(arr, 2.0), arr[2])

        if arr.ndim > 1:
            assert np.allclose(indexing_frac(arr, 0.0, 1.0), arr[0, 1])
            assert np.allclose(indexing_frac(arr, 0.5, 1.0), (arr[0, 1] + arr[1, 1]) / 2)
            assert np.allclose(indexing_frac(arr, 0.5, 0.5), (arr[0,0] + arr[0,1] + arr[1,0] + arr[1,1]) / 4)

if __name__ == "__main__":
    test_mul_as_comp()
    test_indexing_frac()
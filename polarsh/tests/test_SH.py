"""
Test `SHVec` and `SHMat` classes only in the coefficient (frequency) domain,
without using `SphereGrid`, `ScalarField`, `StokesField`, and `MuellerField` classes.
"""
import pytest
from typing import Tuple, List
from itertools import product
import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation
import polarsh as psh

@pytest.fixture()
def F():
    return psh.SphereGridCube(64).CubemapFrameField().F

def test_F2s2SH_l2(F: np.ndarray):
    sht = psh.SHType.COMP
    basis1 = psh.F2s2SH_upto(F, 3, sht)[..., -5:]
    basis2 = psh.F2s2SH_l2(F, sht)
    assert np.allclose(basis1, basis2)

if __name__ == "__main__" and False:
    F()
    test_F2s2SH_l2(F())
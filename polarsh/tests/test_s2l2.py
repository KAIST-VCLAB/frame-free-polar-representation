from typing import Tuple
import pytest
import numpy as np
import polarsh as psh

@pytest.fixture
def stkF_pair() -> psh.StokesField:
    stkF1 = psh.StokesField.from_cubeimage(psh.data_dir/"sponza_64_s%d.exr")
    stkF2 = psh.StokesField.from_cubeimage(psh.data_dir/"cathedral_64_s%d.exr")
    return stkF1, stkF2

def test_s2l2(stkF_pair: Tuple[psh.StokesField, psh.StokesField]):
    stkF1, stkF2 = stkF_pair
    g_idxs = [(0, 0, 0), (1, 10, 10), (2, 20, 20),
              (3, 30, 30), (4, 40, 40), (5, 50, 50)]
    sh_type = psh.SHType.COMP
    print("# S2L2 reconstruction consistency")
    s2l2_1 = stkF1.s2l2repr(sh_type)
    stkF1_rec = psh.StokesField.from_s2l2repr(stkF1.SphFF, s2l2_1)
    assert stkF1.allclose(stkF1_rec)

    print("# Consistency with `SHVec` of a Dirac delta `StokesField`")
    for g_idx in g_idxs:
        stkF_delta = psh.StokesField.from_delta(stkF1.SphFF.F[g_idx],
                                                stkF1.Stk[g_idx])
        shv = stkF_delta.SHCoeff(3, sh_type)
        if sh_type == psh.SHType.REAL:
            LHS = np.sqrt(8*np.pi/5) * shv.coeff[:, 4:9, 1]
            RHS = s2l2_1[*g_idx, :, 1:-1]
            assert np.allclose(LHS, RHS)
        else:
            LHS = np.sqrt(4*np.pi/5) * shv.coeff[:, 4:9, 1:3].reshape(-1, 10)
            RHS = s2l2_1[*g_idx, :, 1:-1]
            assert np.allclose(LHS, RHS)

    print("# Norm-preserving")
    shape_lin = (*stkF1.shape_grid, -1)
    norm_Stk = np.linalg.norm(stkF1.Stk.reshape(shape_lin), 2, -1)
    norm_s2l2 = np.linalg.norm(s2l2_1.reshape(shape_lin), 2, -1)
    assert np.allclose(norm_Stk, norm_s2l2)

    print("# Linear homomorphism")
    s2l2_sum = s2l2_1 + stkF2.s2l2repr(sh_type)
    stkFsum_rec = psh.StokesField.from_s2l2repr(stkF1.SphFF, s2l2_sum)
    stkF_sum = stkF1 + stkF2
    assert stkF_sum.allclose(stkFsum_rec)

if __name__ == "__main__" and False:
    test_s2l2(stkF_pair())
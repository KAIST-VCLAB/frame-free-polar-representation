import numpy as np
import pytest
import polarsh as psh
from polarsh import matmul_vec1d, rotvec2rot
from polarsh.grid import SphereGrid, SphereGridFibonacci, SphereGridEquirect, \
                         SphereGridCube, SphereGridPersp, SphereGridMirrorball, \
                         SphereGridHemispheres, SphereGridOctahedron, ScalarField

np.random.seed(0)

@pytest.fixture()
def scalF_list():
    return [ScalarField.from_cubeimage(psh.data_dir/"sponza_64_s0.exr"),
            ScalarField(SphereGridEquirect(32, 64), np.random.rand(32, 64)),
            ScalarField(SphereGridOctahedron(32), np.random.rand(32, 32, 3, 4)),
            ScalarField(SphereGridMirrorball(32), np.random.rand(32, 32, 4)),
            ScalarField(SphereGridHemispheres(32), np.random.rand(2, 32, 32, 3, 1, 2))]
    
def test_vec2texture(scalF_list: list[ScalarField]):
    for scalF in scalF_list:
        sphG = scalF.SphGrid
        for pad_spherical in [False, True]:
            if pad_spherical and not isinstance(sphG, (SphereGridEquirect, SphereGridCube)):
                continue
            resample_self = sphG.vec2texture(scalF.fval, sphG.vec, pad_spherical=pad_spherical)

            if isinstance(sphG, (SphereGridMirrorball, SphereGridHemispheres)):
                assert hasattr(sphG, 'alpha')
                mask = np.isclose(sphG.alpha, 1.0)
                assert np.allclose(scalF.fval[mask], resample_self[mask])
            else:
                assert np.allclose(scalF.fval, resample_self)

if __name__ == "__main__":
    # test_vec2texture(scalF_list())
    1+1
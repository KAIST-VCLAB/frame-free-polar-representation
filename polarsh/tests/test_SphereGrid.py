import numpy as np
import polarsh as psh
from polarsh.numeric import matmul_vec1d
from polarsh.sphere import rotvec2rot
from polarsh.SH import DomType
from polarsh.grid import SphereGrid, SphereGridFibonacci, SphereGridEquirect, \
                         SphereGridCube, SphereGridPersp, SphereGridMirrorball, \
                         SphereGridHemispheres, SphereGridOctahedron

def test_SphereGrid():
    # ---------- Initialize ----------
    n_samples = 100
    h, w = 10, 20
    edge = 16
    pi4 = 4*np.pi
    atol = 1e-4
    rtol = 1e-2

    # ---------- Main ----------
    print("# ==================================================== #\n"
          "# Test Constructors for subclasses of `psh.SphereGrid` #\n"
          "# ==================================================== #")
    
    print("# ========== DomType.UNI ==========")
    sphG = SphereGridFibonacci(n_samples)
    assert sphG.vec.shape == (n_samples, 3)
    assert sphG.dom_type == DomType.UNI
    assert np.allclose(sphG.weight().sum(), pi4, atol=atol, rtol=rtol)
    print("`SphereGridFibonacci`: \n", sphG)
    
    sphGer = SphereGridEquirect(h, w)
    assert sphGer.vec.shape == (h, w, 3)
    assert sphGer.dom_type == DomType.UNI
    assert np.allclose(sphGer.weight().sum(), pi4, atol=atol, rtol=rtol)
    print("`SphereGridEquirect`: \n", sphGer)

    def sph_area(x_tan_half, y_tan_half):
        x, y = x_tan_half, y_tan_half
        return 4*np.arctan(x*y/np.sqrt(1+x*x+y*y))
    
    def sph_area_from_hwfov(h, w, fov):
        x_tan_half = np.tan(np.deg2rad(fov)/2)
        y_tan_half = x_tan_half * h/w
        return sph_area(x_tan_half, y_tan_half)

    fov = 40
    sphGp = SphereGridPersp(h, w, fov)
    assert sphGp.vec.shape == (h, w, 3)
    assert sphGp.dom_type == DomType.UNI
    assert np.allclose(sphGp.weight().sum(), sph_area_from_hwfov(h, w, fov), atol=atol, rtol=rtol)
    print("`SphereGridPersp`: \n", sphGp)
    
    to_world = rotvec2rot([10, 1, 0.1])
    sphGp2 = SphereGridPersp(h, w, fov, to_world)
    assert np.allclose(matmul_vec1d(to_world, sphGp.vec), sphGp2.vec, atol=atol, rtol=rtol)
    assert np.allclose(sphGp2.weight().sum(), sph_area_from_hwfov(h, w, fov), atol=atol, rtol=rtol)

    fov = 90
    sphGp3 = SphereGridPersp(h, h, fov)
    assert np.allclose(sphGp3.weight().sum(), pi4/6, atol=atol, rtol=rtol)

    sphGm = SphereGridMirrorball(edge)
    assert sphGm.vec.shape == (edge, edge, 3)
    assert sphGm.dom_type == DomType.UNI
    # TODO: SphereGrid.weight() does not work for SphereGridMirrorball
    print("`SphereGridMirrorball`: \n", sphGm)

    sphGo = SphereGridOctahedron(edge)
    assert sphGo.vec.shape == (edge, edge, 3)
    assert sphGo.dom_type == DomType.UNI
    assert np.allclose(sphGo.weight().sum(), pi4, atol=atol, rtol=rtol)
    print("`SphereGridOctahedron`: \n", sphGo)

    sphGc = SphereGridCube(edge)
    assert sphGc.vec.shape == (6, edge, edge, 3)
    assert sphGc.dom_type == DomType.UNI
    assert np.allclose(sphGc.weight().sum(), pi4, atol=atol, rtol=rtol)
    print("`SphereGridHemispheres`: \n", sphGc)

    sphGh = SphereGridHemispheres(edge)
    assert sphGh.vec.shape == (2, edge, edge, 3)
    assert sphGh.dom_type == DomType.UNI
    # TODO: SphereGrid.weight() does not work for SphereGridMirrorball
    print("`SphereGridHemispheres`: \n", sphGh)

    if False:
        print("\n\n# ========== DomType.ISOBI ==========")
        sphG = SphereGrid.from_meshgrid(DomType.ISOBI, np.lin)

        print("\n\n# ========== TODO: DomType.BI ==========")

    
    # ---------- Main2 ----------
    print("# ==================================================== #\n"
          "# =================== Test vec2idx =================== #\n"
          "# ==================================================== #")
    """ 2-param Grids """
    sphG_2param_list: list[SphereGrid] = [sphGer, sphGp, sphGp2, sphGp3, sphGm, sphGo]
    for sphG in sphG_2param_list:
        idx1f, idx2f = sphG.vec2idx(sphG.vec)
        idx1, idx2 = np.floor(idx1f).astype(int), np.floor(idx2f).astype(int)
        # assert np.allclose(idx1+0.5, idx1f)
        # assert np.allclose(idx2+0.5, idx2f)

        shape = sphG.shape
        I, J = np.mgrid[:shape[0], :shape[1]]
        mask = (sphG.alpha == 1) if isinstance(sphG, SphereGridMirrorball) else True
        assert (idx1 == I)[mask].all() and (idx2 == J)[mask].all()
    
    """ 3-param Grids """
    sphG_3param_list: list[SphereGrid] = [sphGh]
    for sphG in sphG_3param_list:
        idx0f, idx1f, idx2f = sphG.vec2idx(sphG.vec)
        idxf = np.stack([idx0f, idx1f, idx2f])
        idx = np.floor(idxf).astype(int)
        # assert np.allclose(idx+0.5, idxf)

        shape = sphG.shape
        mask = (sphG.alpha == 1) if isinstance(sphG, SphereGridHemispheres) else True
        assert (idx == np.mgrid[:shape[0], :shape[1], :shape[2]])[:, mask].all()
    
    """ SphereGridCube"""
    v2ih, v2iw = sphGc.vec2idx(sphGc.vec)
    shape = sphGc.shape
    edge = sphGc.edge
    If, Ih, Iw = np.mgrid[:shape[0], :shape[1], :shape[2]]
    Ih[(If>0) & (If<5)] += edge
    Ih[If==5] += 2*edge
    Iw[(If == 0) | (If == 2) | (If == 5)] += edge
    Iw[If == 3] += 2*edge
    Iw[If == 4] += 3*edge
    assert (np.floor(v2ih).astype(int) == Ih).all()
    assert (np.floor(v2iw).astype(int) == Iw).all()
        

if __name__ == "__main__":
    test_SphereGrid()
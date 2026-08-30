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
from polarsh import DomType, CodType, SHType, level2num, SHVec, SHMat

@pytest.fixture(scope="module")
def level() -> int:
    return 5

@pytest.fixture(scope="module")
def pairs_shv_shm(level: int) -> List[Tuple[SHVec, SHMat]]:
    N = level2num(level, DomType.UNI)
    res = []
    sh_type = SHType.MIX
    for cod_type in list(CodType):
        vcoeff = np.arange(N*int(cod_type))+0.1
        mcoeff = np.arange(N*N*int(cod_type)*int(cod_type))+0.1
        if cod_type != CodType.SCALAR:
            vcoeff = vcoeff.reshape(N, int(cod_type))
            mcoeff = mcoeff.reshape(N, N, int(cod_type), int(cod_type))
        else:
            mcoeff = mcoeff.reshape(N, N)
        
        ch_offset = 0.01*np.arange(3)
        vcoeffs = [vcoeff, vcoeff + np.expand_dims(ch_offset, tuple(np.arange(vcoeff.ndim)+1))]
        mcoeffs = [mcoeff, mcoeff + np.expand_dims(ch_offset, tuple(np.arange(mcoeff.ndim)+1))]
        for vc, mc in zip(vcoeffs, mcoeffs):
            res.append((SHVec(vc, cod_type, sh_type), SHMat(mc, DomType.UNI, cod_type, sh_type)))
    return res

@pytest.fixture()
def rotvecs() -> List[Tuple[float, float, float]]:
    """
    Use tuples for rotvecs rather than lists to make them dictionary keys.
    """
    res = [(0.1, 0, 0), (0, 0.2, 0), (0, 0, 0.3), (1, 0.3, 0.7)]
    return res

def test_SHCoeff_real_comp(pairs_shv_shm: List[Tuple[SHVec, SHMat]]):
    print("# ========== Identity SHMat ==========")
    for dom_type, cod_type in product(DomType, CodType):
        if dom_type == DomType.ISOBI:
            continue
        level = 5
        for sht_i in SHType:
            shm_eye = SHMat.eye(level, dom_type, cod_type, sht_i)
            for sht_f in SHType:
                if sht_i == sht_f:
                    continue
                shm_eye_sht = shm_eye.to_shtype(sht_f)
                assert np.allclose(shm_eye.coeff, shm_eye_sht.coeff)



    for shv, shm in pairs_shv_shm:
        assert shv.sh_type == SHType.MIX

        for sh_type in [SHType.MIX, SHType.COMP]:
            print("# ========== Cycle consistency of `SHVec.to_shtype` and `SHMat.to_shtype` ==========")
            shv_rc = shv.to_shtype(sh_type)
            shm_rc = shm.to_shtype(sh_type)
            shv_rcr = shv_rc.to_shtype(SHType.MIX)
            shm_rcr = shm_rc.to_shtype(SHType.MIX)
            assert shv.allclose(shv_rcr)
            assert shm.allclose(shm_rcr)

            shv_rcrc = shv_rcr.to_shtype(sh_type)
            shm_rcrc = shm_rcr.to_shtype(sh_type)
            assert shv_rc.allclose(shv_rcrc)
            assert shm_rc.allclose(shm_rcrc)
            
            print("# ========== Consistency between `SHVec.to_shtype` and `SHMat @ SHVec` ==========")
            shv2_r = shm @ shv
            shv2_c = shm_rc @ shv_rc
            assert shv2_r.allclose(shv2_c.to_shtype(SHType.MIX))
            assert shv2_c.allclose(shv2_r.to_shtype(sh_type))
    
def test_rotation(level: int, pairs_shv_shm: List[Tuple[SHVec, SHMat]], rotvecs: List[ArrayLike]):
    print("# ========== Identity rotation ==========")
    N = level2num(level, DomType.UNI)
    shm_eye_dict = dict()
    for sh_type in list(SHType):
        for cod_type in list(CodType):
            if cod_type >= CodType.POLAR2 and sh_type == SHType.REAL:
                continue
            shm = SHMat.from_rotation([0, 0, 0], level, cod_type, sh_type)
            shm_eye_dict[(cod_type, sh_type)] = shm

            if cod_type == CodType.SCALAR:
                assert np.allclose(shm.coeff, np.eye(N, N))
            else:
                p = int(cod_type)
                identity = np.moveaxis(np.eye(N*p, N*p).reshape(N, p, N, p), 1, 2)
                assert np.allclose(shm.coeff, identity)
        
    for shv_r, _ in pairs_shv_shm:
        assert shv_r.allclose([0, 0, 0] @ shv_r) # SHVec.__rmatmul__()
        for sh_type in list(SHType):
            if shv_r.cod_type >= CodType.POLAR2 and sh_type == SHType.REAL:
                continue
            if sh_type == shv_r.sh_type:
                shv_curr = shv_r
            else:
                shv_curr = shv_r.to_shtype(sh_type)
            shm = shm_eye_dict[(shv_curr.cod_type, sh_type)]
            assert shv_curr.allclose(shm @ shv_curr) # SHMat.from_rotation() followed by SHMat.__matmul__()
    

    print("# ========== Real-complex consistency of `SHMat.from_rotation` and `SHMat.to_shtype` ==========")
    shm_dict = dict()
    for rotvec in rotvecs:
        for cod_type in list(CodType):
            for sh_type in list(SHType):
                if cod_type >= CodType.POLAR2 and sh_type == SHType.REAL:
                    continue
                shm_dict[(rotvec, cod_type, sh_type)] = SHMat.from_rotation(rotvec, level, cod_type, sh_type)
            assert shm_dict[(rotvec, cod_type, SHType.MIX)].allclose(shm_dict[(rotvec, cod_type, SHType.COMP)].to_shtype(SHType.MIX))
            assert shm_dict[(rotvec, cod_type, SHType.COMP)].allclose(shm_dict[(rotvec, cod_type, SHType.MIX)].to_shtype(SHType.COMP))

    print("# ========== Consistency of `rotvec @ SHVec` and `SHMat.from_rotation() @ SHVec` ==========")
    for shv_r, _ in pairs_shv_shm:
        for sht in SHType:
            if shv_r.cod_type >= CodType.POLAR2 and sht == SHType.REAL:
                continue
            shv = shv_r.to_shtype(sht)
            for rotvec in rotvecs:
                shm = SHMat.from_rotation(rotvec, level, shv.cod_type, sht)
                assert (shm @ shv).allclose(rotvec @ shv)

    print("# ========== Real-complex consistency of `rotvec @ SHVec` ==========")
    for shv_r, _ in pairs_shv_shm:
        shv_c = shv_r.to_shtype(SHType.COMP)
        for rotvec in rotvecs:
            shvrot1_r: SHVec = rotvec @ shv_r
            shvrot1_c: SHVec = rotvec @ shv_c
            shvrot2_r: SHVec = shm_dict[(rotvec, shv_r.cod_type, SHType.MIX)] @ shv_r
            shvrot2_c: SHVec = shm_dict[(rotvec, shv_r.cod_type, SHType.COMP)] @ shv_c
            assert shvrot1_r.allclose(shvrot2_r)
            assert shvrot1_c.allclose(shvrot2_c)
            assert shvrot1_r.allclose(shvrot1_c.to_shtype(SHType.MIX))
            assert shvrot1_c.allclose(shvrot1_r.to_shtype(SHType.COMP))
    
    print("# ========== Composition of rotations ==========")
    for rotvec1 in rotvecs:
        for rotvec2 in rotvecs:
            rotvec12 = (Rotation.from_rotvec(rotvec1) * Rotation.from_rotvec(rotvec2)).as_rotvec()
            for cod_type in list(CodType):
                for sh_type in list(SHType):
                    if cod_type >= CodType.POLAR2 and sh_type == SHType.REAL:
                        continue
                    shm_from_r12 = SHMat.from_rotation(rotvec12, level, cod_type, sh_type)
                    shm_matmul12 = shm_dict[(rotvec1, cod_type, sh_type)] @ shm_dict[(rotvec2, cod_type, sh_type)]
                    assert shm_from_r12.allclose(shm_matmul12)

def test_SHCoeff_tabulate():
    level = 3
    N_UNI = level2num(level, "UNI")
    shape_list = [(), (1,), (3,), (2, 3), (2, 3, 4)]
    
    for dom_type in [None] + list(DomType):
        for cod_type in CodType:
            for i_sh, shape in enumerate(shape_list):
                if dom_type is None:
                    # SHVec
                    shape += (N_UNI,) if cod_type == CodType.SCALAR else (N_UNI, int(cod_type),)
                    coeff = np.arange(np.prod(shape), dtype=float).reshape(shape)
                    shc = SHVec(coeff, cod_type, "REAL")
                else:
                    # SHMat
                    if dom_type == DomType.UNI:
                        shape += (N_UNI, N_UNI)
                    else:
                        shape += (level2num(level, dom_type),)
                    shape += () if cod_type == CodType.SCALAR else (int(cod_type), int(cod_type))
                    coeff = np.arange(np.prod(shape), dtype=float).reshape(shape)
                    shc = SHMat(coeff, dom_type, cod_type, "REAL")

                for level_from in [0, 1, 2]:
                    for ch_show in [None, (), (0,), (0, 0), (0, 0, 0), (0, 0, 0, 0)]:
                        work_well = (ch_show is None) or (len(ch_show) == shc.ndim_chan)
                        try:
                            res_str = shc.tabulate(ch_show, level_show_from=level_from)
                        except Exception as e:
                            if work_well:
                                raise RuntimeError(f"False positive error!: {type(e)}\n{str(e)}")
                        else:
                            if not work_well:
                                raise RuntimeError(f"False negative error!: {ch_show = }\n{shc = }")
                            if ch_show is None:
                                res_none = res_str
                            else:
                                def second_lines(txt: str) -> str:
                                    lines = txt.split()
                                    "\n".join(lines[1:])
                                assert second_lines(res_str) == second_lines(res_none)

def test_SHVec_float_file(level: int, tmp_path):
    """
    Round trip of the headerless `.float` format, i.e. a flat float32 array of shape
    [N(level), cod_type, channel].

    `SHType.REAL` and `SHType.MIX` share this layout since both have real-valued coefficients;
    only the basis convention differs, and the file does not record which one it is.
    `SHType.COMP` is complex and hence unsupported.
    """
    N = level2num(level, DomType.UNI)
    itemsize = np.dtype(np.float32).itemsize

    def make_coeff(cod_type: CodType) -> np.ndarray:
        # [channel=3, N, p], distinct value per entry so that a transposed write would be caught
        return 1e-3 * (np.arange(3*N*int(cod_type), dtype=np.float64) + 0.1).reshape(3, N, int(cod_type))

    print("# ========== Round trip of `SHVec.save` and `SHVec.from_float_file` ==========")
    for cod_type in [CodType.POLAR2, CodType.POLAR3, CodType.POLAR4]:
        coeff = make_coeff(cod_type)
        for sh_type in [SHType.REAL, SHType.MIX]:
            file = tmp_path / f"shv_{cod_type}_{sh_type.str4}.float"
            shv = SHVec(coeff, cod_type, sh_type)
            shv.save(file)

            assert file.stat().st_size == N * int(cod_type) * 3 * itemsize

            shv_read = SHVec.from_float_file(file, cod_type, sh_type)
            assert shv_read.cod_type == cod_type
            assert shv_read.sh_type == sh_type
            assert shv_read.coeff.shape == shv.coeff.shape
            assert np.allclose(shv_read.coeff, shv.coeff, rtol=1e-6, atol=0)

    print("# ========== `level_out` and `cod_type_out` of `SHVec.save` ==========")
    coeff = make_coeff(CodType.POLAR4)
    shv = SHVec(coeff, CodType.POLAR4, SHType.MIX)
    for level_out in range(1, level+1):
        N_out = level2num(level_out, DomType.UNI)
        file = tmp_path / f"shv_cut_L{level_out}.float"
        shv.save(file, level_out=level_out, cod_type_out=CodType.POLAR3)

        assert file.stat().st_size == N_out * 3 * 3 * itemsize

        shv_read = SHVec.from_float_file(file, CodType.POLAR3, SHType.MIX)
        assert np.allclose(shv_read.coeff, shv.cut(level_out, CodType.POLAR3).coeff,
                           rtol=1e-6, atol=0)

    print("# ========== `SHType.COMP` is rejected ==========")
    shv_comp = SHVec(make_coeff(CodType.POLAR3), CodType.POLAR3, SHType.COMP)
    with pytest.raises(AssertionError):
        shv_comp.save(tmp_path / "shv_COMP.float")

def test_SHVec_from_float_file_suffix(tmp_path):
    """ `from_float_file` has to reject a non-`.float` name rather than raising `AttributeError`. """
    file = tmp_path / "shv.npy"
    file.write_bytes(b"")
    with pytest.raises(ValueError):
        SHVec.from_float_file(file, CodType.POLAR3, SHType.MIX)

if __name__ == "__main__" and False:
    level = level()
    pairs_shv_shm = pairs_shv_shm(level)
    test_SHCoeff_real_comp(pairs_shv_shm)
    test_rotation(level, pairs_shv_shm, rotvecs())
    test_SHCoeff_tabulate()
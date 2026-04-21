from __future__ import annotations
from enum import Enum
from typing import Tuple, List, Union, IO, Optional

import numpy as np
from numpy.typing import ArrayLike as _ArrayLike
from matplotlib import pyplot as plt

from .util import tuple_add

ArrayLike = _ArrayLike
###############################################################################
# > Python Support                                                          < #
###############################################################################
global EPSILON
EPSILON = 1.0e-7

# MEMORY_PER_PASS = 80*(1024**3) # 80GiB
# MEMORY_PER_PASS = 24*(1024**3) # 24GiB
MEMORY_PER_PASS = 8*(1024**3) # 8GiB

def set_epsilon(eps):
    global EPSILON
    EPSILON = eps

class AngType(Enum):
    ''' Enumeration type for angles '''
    RAD = 0 # radian
    DEG = 1 # degree

    @classmethod
    def _missing_(cls, value):
        value = value.upper()
        for member in cls:
            if str(member).split('.')[-1] == value:
                return member
        return None

def assert_error_bound(val:       float, # or ArrayLike
                       eps:       Optional[float] = None,
                       name:      Optional[str]   = "",
                       allow_nan: Optional[bool]  = False,
                       quiet:     Optional[bool]  = True):
    if not quiet:
        print("\n# assert error bound:")
    ## Deal with default eps
    global EPSILON
    if eps is None:
        eps = EPSILON
    
    if np.isscalar(val):
        scalar = abs(val)
    else:
        val_abs = abs(val)
        if allow_nan:
            if not quiet:
                n_nan, n_total = np.sum(np.isnan(val)), val.size
                print(f"[WARNING] # of NaN: {n_nan}/{n_total} ({n_nan/n_total*100:.6f}%)")
            min_val = np.nanmin(val_abs)
            max_val = np.nanmax(val_abs)
            mean_val = np.nanmean(val_abs)
        else:
            min_val = np.min(val_abs)
            max_val = np.max(val_abs)
            mean_val = np.mean(val_abs)
        rms_val = rms(val_abs, allow_nan=allow_nan)
        scalar = max_val

    if not quiet:
        if np.isscalar(val):
            print(f"{name}: scalar {val}")
        else:
            print(f"{name}: shape={val.shape}, ", end="")
            print("min=%s\tmean=%s\trms=%s\tmax=%s" % (min_val, mean_val, rms_val, max_val) )
    assert scalar < eps, f"{name} ({scalar}) is larger than the tolerance."



###############################################################################
# > NumPy Support                                                           < #
###############################################################################
def rowvec(x):
    return np.asarray(x).reshape((1,-1))
def colvec(x):
    return np.asarray(x).reshape((-1,1))
def vec1d(x):
    return np.asarray(x).reshape((-1,))

def npunstack(a: ArrayLike, axis: int = -1
           ) -> ArrayLike:
    '''
    NumPy-Unstack

    Reference
    ---------
    https://stackoverflow.com/questions/64097426/is-there-unstack-in-numpy
    '''
    return np.moveaxis(a, axis, 0)

unit_x = np.array([1, 0, 0])
unit_y = np.array([0, 1, 0])
unit_z = np.array([0, 0, 1])
J_conj = np.array([[1,0], [0,-1]])
## NOTE For any complex array z, following holds:
## >>> np.allclose( J_conj @ comp2vec(z), comp2vec(z.conj()) )

def meansq(a:         ArrayLike,
           axis:      int = None,
           keepdims:  bool = np._NoValue,
           allow_nan: bool = False
          )        -> ArrayLike:
    sq = np.abs(a)**2
    if allow_nan:
        return np.nanmean(sq, axis=axis, keepdims=keepdims)
    else:
        return np.mean(sq, axis=axis, keepdims=keepdims)

def rms(a:         ArrayLike, /,
        axis:      int = None,
        keepdims:  bool = np._NoValue, *,
        allow_nan: bool = False
       )        -> ArrayLike:
    sq = np.abs(a)**2
    if allow_nan:
        return np.sqrt(np.nanmean(sq, axis=axis, keepdims=keepdims))
    else:
        return np.sqrt(np.mean(sq, axis=axis, keepdims=keepdims))

def mse2psnr(mse: ArrayLike, peak: Optional[float] = 1.0) -> np.ndarray:
    """
    The common peak signal-to-noise ratio.

    Parameters
    ----------
    mse: array_like
    peak: float, default: 1.0

    Return
    ------
    np.ndarray
        Has same shape of the `mse` argument.
    """
    return -10 * (np.log10(mse) - 2*np.log10(peak))

def floorint(arr: ArrayLike, dtype: Optional[np.dtype] = int):
    res = np.empty_like(arr, dtype)
    res[...] = np.floor(arr)
    return res

def ceilint(arr: ArrayLike, dtype: Optional[np.dtype] = int):
    res = np.empty_like(arr, dtype)
    res[...] = np.ceil(arr)
    return res

def indexing_frac(arr:      ArrayLike,
                  *indices: ArrayLike,
                  clip:     Optional[bool] = False
                 ) -> np.ndarray:
    """
    Parameters
    ----------
    arr: array_like
        Target array to be fractionally indexed
    *indices: array_like for each
        Shapes of ``arr`` and each of ``indices`` are constrained so that
        they well defines ``arr[indices2[0], indices2[1], ...]``, where
        ``indices2[i]`` is either floor and ceil of ``indices[i]``. i.e.,
        the following constrains should hold:
        * ``len(indices) <= arr.ndim``
        * ``max(indices[i]) < arr.shape[i]``
        * ``indices[0]``, ``indices[1]``, ... are broadcastable.
    clip: bool, default: False
        If True, indices will be clipped into the valid range. 
        Otherwise, it raise an error if out-of-range indices were given.

    Return
    ------
    np.ndarray
        Its shape will be the same as ``arr[indices[0], indices[1], ...]``,
        obtained by assuming each indices are integers. i.e., the shape is:
        ``[*np.broadcast_shapes(indices[0].shape, ...), arr.shape[len(indices):]]``
        

    Notes
    -----
    Recursive implementation for ``len(indices) <= arr.ndim``.

    Examples
    --------
    For ``arr[n]``, ``indices`` takes values from the closed interval ``[0, n-1]`` so that

    >>> arr = np.arange(3.0)
    >>> indexing_frac(arr, 0.0) == arr[0]
    True
    >>> indexing_frac(arr, 0.5) == (arr[0] + arr[1])/2
    True
    >>> indexing_frac(arr, 2.0) == arr[2]
    True
    >>> arr = np.arange(4).reshape(2, 2)
    >>> indexing_frac(arr, 0.5, 0.5) == (arr[0,0] + arr[0,1] + arr[1,0] + arr[1,1])/4
    True
    """
    # ---------- Initialize ----------
    arr = np.asarray(arr)
    D = len(indices)
    assert (D > 0) and (D <= arr.ndim)
    D_int = 0
    indices = list(indices)
    for i, I in enumerate(indices):
        indices[i] = np.asarray(I)
        if np.issubdtype(indices[i].dtype, np.integer):
            D_int += 1
        else:
            idxf = indices[i]
            length = arr.shape[i]
            break

    # ---------- Base case ----------
    if D_int == D:
        return arr[*indices]
    
    # ---------- Recursion ----------
    idxi0 = floorint(idxf)
    idxi1 = ceilint(idxf)
    if clip:
         np.clip(idxi0, 0, length-1, out=idxi0)
         np.clip(idxi1, 0, length-1, out=idxi1)

    arr0 = indexing_frac(arr, *indices[:D_int], idxi0, *indices[D_int+1:], clip=clip)
    arr1 = indexing_frac(arr, *indices[:D_int], idxi1, *indices[D_int+1:], clip=clip)

    alpha = np.where(idxi0 == idxi1, 1.0, idxf - idxi0)
    alpha = np.expand_dims(alpha, tuple(range(alpha.ndim, arr1.ndim)))
    arr1 *= alpha
    alpha *= -1
    alpha += 1
    arr1 += arr0 * alpha
    return arr1


def is_zerovec(vec:      ArrayLike, /, # [*, n] (axis:-1)
               axis:     int = -1,
               keepdims: bool = False
               )      -> ArrayLike: # [*] (axis:-1, keepdims:False), [*, 1] (axis:-1, keepdims:True)
    ## Return a boolean mask whether each vector is the zero-vector exactly.
    return np.logical_and.reduce(vec == 0.0, axis=axis, keepdims=keepdims)

def vecdot(a: ArrayLike, b: ArrayLike, /, axis=-1):
    a = np.asarray(a)
    b = np.asarray(b)
    return (a*b).sum(axis)

def normalize(vec: ArrayLike, /,
              axis: Optional[int] = -1, *,
              out: Optional[np.ndarray] = None,
              where: Optional[ArrayLike] = True
             ) -> ArrayLike:
    """
    [WARN] The result with `where` mask might be meaningless
           unless `where.all(axis) == where.any(axis)`
    """
    if where is True and out is None:
        return vec / np.linalg.norm(vec, axis=axis, keepdims=True)
    else:
        return np.divide(vec,
                         np.linalg.norm(vec, axis=axis, keepdims=True),
                         out=out,
                         where=where)

def normalize_safe(vec: ArrayLike, /, axis: int = -1) -> ArrayLike:
    """
    Normalizes vectors, but return zero for the zero vectors.
    [WARN] Deciding use it should require carefully check your context.
    """
    vec = np.asarray(vec)
    norm = np.linalg.norm(vec, axis=axis, keepdims=True)
    mask = np.broadcast_to(norm != 0.0, vec.shape)
    res = np.divide(vec, norm, where=mask)
    res[~mask] = 0.0
    return res


def powmag(mat: ArrayLike, exponent: ArrayLike) -> ArrayLike:
    '''
    Taking power of only the magnitue, keeping the sign (might be complex)
    '''
    sign = signcomplex(mat)
    return np.where(mat == 0.0, 0.0, np.power(abs(mat), exponent) * sign)

def matmul_vec1d(mat: ArrayLike, # [*, m, n]
                 vec: ArrayLike, # [*, n]
                )  -> ArrayLike: # [*, m]
    """
    Product of a matrix `mat` and a vector `vec`
    when considering `vec.shape[:-1]` axes indicate just enumerating data for vectorized computation.
    If `vec.ndim == 1`, the result will be simply identical to `mat @ vec`.
    """
    return (mat @ np.expand_dims(vec, -1)).squeeze(-1)



###############################################################################
# > Complex Number Helpers                                                  < #
###############################################################################

def signcomplex(mat: ArrayLike) -> ArrayLike:
    mat = np.asarray(mat)
    return np.divide(mat, np.abs(mat),
                     where = mat!=0.0,
                     out = np.full(mat.shape, 0.0, dtype=mat.dtype))

def comp2vec(x:    ArrayLike,  # * complex
             axis: int = -1,
             *,
             out:  Optional[np.ndarray] = None
            )   -> ArrayLike: # *x2 real (default axis)
    assert np.iscomplexobj(x)
    if out is None:
        out = np.stack([x.real, x.imag], axis=axis)
    else:
        assert out.shape[axis] == 2
        il, ir = index_lr_along_axis(axis)
        out[(*il, 0, *ir)] = x.real
        out[(*il, 1, *ir)] = x.imag
    return out


def vec2comp(x:             ArrayLike, # [*,2] real (default axis)
             axis:          int = -1,
             *,
             allow_complex: Optional[bool] = False,
             out:           Optional[np.ndarray] = None
            )   -> np.ndarray: # [*] complex
    x = np.asarray(x)
    if not allow_complex:
        # assert np.isrealobj(x)
        assert np.isreal(x).all()
    # if not np.isrealobj(x):
    #     print(f"{x.imag.min() = }, {x.imag.max() = }")
    #     assert False
    x_reg = np.moveaxis(x, axis, -1)
    assert x_reg.shape[-1] == 2
    if out is None:
        out = x_reg[...,1]*1j
        out += x_reg[...,0]
    else:
        assert np.iscomplexobj(out)
        out[:] = x_reg[...,1]
        out[:] *= 1j
        out[:] += x_reg[...,0]
    return out

def comp2mat(x:    ArrayLike, # [*] complex
             axes: Tuple[int,int] = (-2,-1)
            )   -> ArrayLike: # [*,2,2] real (default axis)
    r'''
    A field-isomorphic embedding of :math:`\mathbb{C}` into :math:`\mathbb{R}^{2\times2}`.
    '''
    assert np.iscomplexobj(x)
    res = np.array([[x.real, -x.imag], [x.imag, x.real]])
    return np.moveaxis(res, (0,1), axes)

def mat2comppair(x:    ArrayLike, # [*,2,2] real (default axis)
                 axes: Tuple[int,int] = (-2,-1)
                )   -> Tuple[ArrayLike,ArrayLike]: # [*] complex for each
    '''
    Examples
    --------
    ``x`` can be written in terms of ``z1`` and ``z2`` as follows:
    
    >>> x = np.array([[z1.real + z2.real, -z1.imag + z2.imag],
                      [z1.imag + z2.imag, z1.real - z2.real]])

    Following should be satisfied for any array x[...,2,2]:

    >>> z1, z2 = mat2comppair(x)
    >>> np.allclose( comp2mat(z1) + comp2mat(z2) @ J_conj, x)
    '''
    x = np.asarray(x)
    assert np.isrealobj(x)
    x = np.moveaxis(x, axes, (-2,-1))
    assert x.shape[-2:] == (2,2)
    
    # z1r = (x[...,0,0] + x[...,1,1]) / 2
    # z1i = (x[...,1,0] - x[...,0,1]) / 2
    # z1 = z1r + 1j*z1i
    # del z1r, z1i
    z1 = 1j*(x[...,1,0] - x[...,0,1]) / 2
    z1 += (x[...,0,0] + x[...,1,1]) / 2
    
    # z2r = (x[...,0,0] - x[...,1,1]) / 2
    # z2i = (x[...,1,0] + x[...,0,1]) / 2
    # z2 = z2r + 1j*z2i
    # del z2r, z2i
    z2 = 1j*(x[...,1,0] + x[...,0,1]) / 2
    z2 += (x[...,0,0] - x[...,1,1]) / 2
    return z1, z2

def mul_as_comp(x: ArrayLike, y: ArrayLike, /,
                axis: Optional[int] = -1, *,
                out:  Optional[np.ndarray] = None
               ) -> np.ndarray:
    """
    If `np.isrealobj(x)` and `np.isrealobj(y)`, then this function is equivalent to:
    ```python
    comp2vec(vec2comp(x, axis) * vec2comp(y, axis), axis)
    ```
    However, this function is a extension for complex arrays `x` and `y`.
    """
    # ---------- Initialize ----------
    assert (x is not out) and (y is not out)
    x = np.asarray(x)
    y = np.asarray(y)
    assert {x.shape[axis], y.shape[axis]} == {2}
    if out is None:
        shape = np.broadcast_shapes(x.shape, y.shape)
        dtype = common_dtype(x, y)
        out = np.empty(shape, dtype)
    
    
    # ---------- Main ----------
    idx_real = indexing_along_axis(0, axis)
    idx_imag = indexing_along_axis(1, axis)
    out[idx_real] = x[idx_real] * y[idx_real]
    out[idx_real] -= x[idx_imag] * y[idx_imag]
    out[idx_imag] = x[idx_real] * y[idx_imag]
    out[idx_imag] += x[idx_imag] * y[idx_real]
    return out

def mul_comp_as_comp(x: ArrayLike, y_comp: ArrayLike, /,
                     axis: Optional[int] = -1, *,
                     out:  Optional[np.ndarray] = None
                    ) -> np.ndarray:
    x = np.asarray(x)
    y_comp = np.asarray(y_comp)
    shape_x = list(x.shape)
    shape_x.pop(axis)
    shape_y = np.broadcast_shapes(shape_x, y_comp.shape)
    y = comp2vec(np.broadcast_to(y_comp, shape_y), axis)
    return mul_as_comp(x, y, axis, out=out)
    

###############################################################################
# >                                                                         < #
###############################################################################

def interval_length(param_range: ArrayLike, lb: float, ub: float
                   ) -> np.ndarray:
    """
    For a 1D array `param_range`, compute integration weight `res`
    
    Constraint
    ----------
    `param_range`: increasing order
    `lb <= param_range[0] <= param_range[-1] <= ub`
    `res.sum() == ub - lb`
    
    TODO: testing
    """
    lb_mod = vec1d(2*lb - param_range[0])  # 'mod' named after 'modified'
    ub_mod = vec1d(2*ub - param_range[-1])
    pre = np.concatenate([lb_mod, param_range[:-1]])
    nex = np.concatenate([param_range[1:], ub_mod])
    return (nex-pre)/2

def parse_cfg_pass(cfg_pass: Tuple[int, int]):
    i_pass, n_pass = cfg_pass
    assert type(n_pass) is int and n_pass >= 1
    assert type(i_pass) is int and i_pass >= 0 and i_pass < n_pass
    return i_pass, n_pass

def slice_pass(array_list: List[ArrayLike], # same sizes of arrays
               cfg_pass:   None | Tuple[int, int]
              )         -> List[ArrayLike]:
    if cfg_pass is None:
        return array_list
    else:
        i_pass, n_pass = parse_cfg_pass(cfg_pass)
        res_list = []
        for idx,arr in enumerate(array_list):
            arr_1d = arr.view().reshape(-1)
            if idx == 0:
                N_grid = arr_1d.size
                i = N_grid*i_pass // n_pass
                j = N_grid*(i_pass+1) // n_pass
            else:
                assert N_grid == arr_1d.size
            res_list.append(arr_1d[i:j])
        return res_list

def common_dtype(x: Union[ArrayLike, np.dtype], y: Union[ArrayLike, np.dtype]) -> np.dtype:
    ## Return a common super-dtype for given two `numpy.ndarray`s
    if isinstance(x, (type, np.dtype)):
        x = np.zeros(1, x)
    if isinstance(y, (type, np.dtype)):
        y = np.zeros(1, y)
    return (np.asarray(x).flat[0] + np.asarray(y).flat[0]).dtype

def pltsavemat(x: ArrayLike, filename: str):
    plt.matshow(x)
    plt.colorbar()
    plt.savefig(filename)



###############################################################################
# > Broadcasting Helpers for NumPy Arrays                                   < #
###############################################################################

def index_lr_along_axis(axis: int) -> tuple[tuple, tuple]:
    if axis >= 0:
        il = np.s_[:,] * axis
        ir = tuple()
    else:
        il = (...,)
        ir = np.s_[:,] * (-axis-1)
    return il, ir

def indexing_along_axis(i: ArrayLike, axis: int) -> tuple:
    il, ir = index_lr_along_axis(axis)
    return (*il, i, *ir)

def prebc_chan(sh1:       Tuple[int,],
               sh2:       Tuple[int,],
               nd_common: int,
               chan_tdot: bool
               )       -> Tuple[Tuple, Tuple, Tuple]:
    '''
    Named after "prepare braodcasting channel"

    Parameters
    ----------
    sh1 == (*g, *c1)
    sh2 == (*g, *c2)
    nd_common == \|*g\|
    
    Returns
    -------
    sh_ch12 == np.broadcast_shapes(c1, c2) | c1 + c2
    ax_exp1: tuple of nonnegative integers
    ax_exp2: tuple of nonnegative integers
    ax_exp_common: tuple of nonnegative integers

    Examples
    --------
    Pseudo example (readibility rather than runnability)
    
    >>> sh1 = g + c1; sh2 = g + c2; nd_common = len(g)
    >>> arr1 = np.zeros(sh1)
    >>> arr2 = np.zeros(sh2)
    >>> arrg = np.zeros(g)
    >>>
    >>> sh_12, ax_exp1, ax_exp2, ax_exp_common = prebc_chan(sh1, sh2, nd_common, chan_tdot)
    >>> # All following three arrays are broadcastable
    >>> np.expand_dims(arr1, ax_exp1)
    >>> np.expand_dims(arr2, ax_exp2)
    >>> np.expand_dims(arrg, ax_exp_common)
    '''
    sh_ch1 = sh1[nd_common:]
    sh_ch2 = sh2[nd_common:]
    ax_ch1 = range(nd_common, len(sh1))
    ax_ch2 = range(nd_common, len(sh2))
    if chan_tdot:
        sh_ch12 = sh_ch1 + sh_ch2
        ax_exp1 = tuple_add(ax_ch2, len(ax_ch1))
        ax_exp2 = tuple(ax_ch1)
        ax_exp_common = ax_exp2 + ax_exp1
    else:
        sh_ch12 = np.broadcast_shapes(sh_ch1, sh_ch2)
        ax_exp1 = tuple(range(nd_common, nd_common+len(sh_ch12)-len(sh_ch1)))
        ax_exp2 = tuple(range(nd_common, nd_common+len(sh_ch12)-len(sh_ch2)))
        ax_exp_common = tuple(range(nd_common, nd_common+len(sh_ch12)))
    return sh_ch12, ax_exp1, ax_exp2, ax_exp_common



###############################################################################
# > Argument regularizers                                                   < #
###############################################################################

def radian_regularize(angle_type, *arrays):
    if angle_type == AngType.RAD:
        return arrays
    else: # AngType.DEG
        assert angle_type == AngType.DEG, f"Invalid angle_type:{angle_type}"
        res = []
        for arr in arrays:
            if arr is None:
                res.append(arr)
            else:
                res.append(np.deg2rad(arr))
        return res

def radian_deregularize(angle_type, *arrays):
    if angle_type == AngType.RAD:
        return arrays
    else: # AngType.DEG
        assert angle_type == AngType.DEG, f"Invalid angle_type:{angle_type}"
        res = []
        for arr in arrays:
            res.append(np.rad2deg(arr))
        return res

def angle_convert(angle_type_from, angle_type_to, *arrays):
    assert isinstance(angle_type_from, AngType) and isinstance(angle_type_to, AngType), f"Invalid angle_types:{angle_type_from}, {angle_type_to}"
    if angle_type_from == angle_type_to:
        return arrays
    else:
        if angle_type_from == AngType.RAD and angle_type_to == AngType.DEG:
            func_conv = np.rad2deg
        else: # angle_type_from == 1 and angle_type_to == 0:
            func_conv = np.deg2rad
        res = []
        for arr in arrays:
            if arr is None:
                res.append(arr)
            else:
                res.append(func_conv(arr))
        return res
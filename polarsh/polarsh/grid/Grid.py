from __future__ import annotations
from time import time
from typing import Type, List, Optional, Sequence, Callable, Literal
from collections.abc import Iterator
import math
from tqdm import tqdm
import numpy as np
import numpy.typing as npt
from scipy.spatial import SphericalVoronoi
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial.transform import Rotation as scipyRotation
import quaternionic as quat

import vispy
import vispy.scene
import vispy.geometry

from ..numeric import *
from ..sphere import *
from ..SH import *
from ..image import *
from ..SHCoeff import SH_indexing
from polarsh import vputil


class SphereGrid:
    """
    A point set on the unit sphere :math:`\hat{\mathbb S}^2`.
    This class indicates spherical pixels for describing spherical functions.
    `ScalarField`, `SphereFrameField`, `StokesField`, and `MuellerField` have an instance of this class
    as their attributes. See `the relavent tutorial`_ for usage and visualization.
    
    .. _the relavent tutorial: ../tutorial/1_spherical_functions.html

    Parameters
    ----------
    dom_type: DomType
    params: Sequence of array_like
        Argument `params` (sequence of broadcastable arrays) depends the value of `dom_type`:

        (1) ``SphereGrid(DomType.UNI, ang_type, theta, phi)``
        (2) ``SphereGrid(DomType.ISOBI, ang_type, phi_d, theta_d, theta_h)``
        (3) ``SphereGrid(DomType.BI, ang_type, theta_i, phi_i, theta_o, phi_o)`` NOTE [NOT IMPLEMENTED]
    quick: bool (default: `False`)
        Do not activate this parameter for general users. It will be used internally for other methods such as `ScalarField.SHCoeff`.
    
    See Also
    --------
    SphereGridEquirect : A subclass for equirectangular grids.
    SphereGridMirrorball: A subclass for mirror ball (chrome ball) representation.
    SphereGridOctahedron: A subclass for the octahedron mapping.
    SphereGridHemispheres: A subclass for a mapping that projects two hemispheres orthographically.
    SphereGridPersp: A subclass for a perspective image.
    SphereGridCube: A subclass for the cube mapping, which consists of six perspecitve images.
    SphereGridFibonacci: A subclass for the fibonacci sphere.
    
    Notes
    -----
    Two conventions for incident directions:

    (1) ``m2s``: material to source,
        more common in computer graphics when we does not consider polarization
    (2) ``s2m``: source to material == direction of light propagation,
        important for polarimetric states
    
    Independently to use of incident direction convention,
    the half-way vectors always indicates the half-way of ``vec_i_m2s`` and ``vec_o``.
    
    For DomType.ISOBI(2), ``phii_m2s == phi_d`` and ``phio == 0``
    """

    def __init__(self,
                 dom_type: DomType,
                 ang_type: AngType,
                 *params:  Sequence[npt.ArrayLike],
                 quick:    Optional[bool] = False
                 ):
        """
        
        """
        dom_type = DomType(dom_type)
        self.dom_type = dom_type if dom_type != DomType.ISOBI2 else DomType.ISOBI
        ang_type = AngType(ang_type)
        self.ang_type = ang_type

        self.grid_list = np.broadcast_arrays(*params)
        self.shape = self.grid_list[0].shape
        self.size = self.grid_list[0].size
        self.ndim = len(self.shape)
        self.axes = tuple(range(self.ndim))
        if not quick:
            self.grid_list_1d = [grid.view().reshape(-1) for grid in self.grid_list]

        # ---------- Cached attributes ----------
        """
        Attributes below will have non-None value after self.weight(),
        self.ThetaPhiFrameField(), self.GeodesicFrameField(), self.RusinkiewiczFrameField(),
        self.CubemapFrameField(), self.TD17FrameField() are called, respectively.
        """
        self._weight: Union[None, np.ndarray] = None
        self._canMF: Union[None, SphereFrameField] = None
        self._ptMF: Union[None, SphereFrameField] = None
        self._geoMF: Union[None, SphereFrameField] = None
        self._rusMF: Union[None, SphereFrameField] = None
        self._cubeMF: Union[None, SphereFrameField] = None
        self._TD17MF: Union[None, SphereFrameField] = None

        """
        `self._unrotated is not None` only if `self` was constructed by `SphereGrid.apply_rotaion()`
        Conversely, the result of `self.apply_rotation()` will be stored in `self.__cached_rotated`
        """
        self._unrotated: Union[None, SphereGrid] = None
        self.__cache_rotated: dict[Tuple, SphereGrid] = {}
        # ----------------------------------------

        self.VisObj_list = [] # for `ScalarField.visualization()` and `StokesField.visualization()`
        if dom_type == DomType.UNI:
            self.theta_grid = self.grid_list[0] # [*]
            self.phi_grid = self.grid_list[1]   # [*]
            if not quick:
                self.vec = sph2vec(self.theta_grid, self.phi_grid, ang_type=ang_type)
        elif dom_type == DomType.BI:
            raise NotImplementedError()
        else: # DomType.ISOBI
            self.phid_grid = self.grid_list[0]   # [*]
            self.thetad_grid = self.grid_list[1] # [*]
            self.thetah_grid = self.grid_list[2] # [*]

            sph_params = rus2sph(self.phid_grid, self.thetad_grid, self.thetah_grid,
                                 ang_type=ang_type)
            assert len(sph_params) == 3
            self.thetai_m2s, self.thetao, self.phii_m2s = sph_params
            self.phio = np.zeros(self.phii_m2s.shape)

            if not quick:
                self.veci_m2s = sph2vec(self.thetai_m2s, self.phii_m2s, ang_type=ang_type)
                self.veco = sph2vec(self.thetao, self.phio, ang_type=ang_type)

            ## Convert incident m2s to s2m
            pi = np.pi if ang_type == AngType.RAD else 180.0
            self.thetai_s2m = pi - self.thetai_m2s
            self.phii_s2m = self.phii_m2s + pi
            if not quick:
                self.veci_s2m = -self.veci_m2s
            
            if False:
                nz1 = np.sum(self.thetai_m2s==0)
                nz2 = np.sum(self.thetai_s2m==0)
                nz3 = np.sum(self.thetao==0)
                if nz1 or nz2 or nz3:
                    print(f"\n# [WARN:SphereGrid init] there is {nz1}, {nz2} and {nz3} zeros for thetai and thetao, resp.")
    

    @classmethod
    def from_meshgrid(cls,
                      dom_type: DomType,
                      ang_type: AngType,
                      *params:  Sequence[npt.ArrayLike]
                     ) ->       SphereGrid:
        """
        Argument `params` (sequence of 1D arrays) depends the value of `dom_type`:

        (1) ``SphereGrid(DomType.UNI, ang_type, theta, phi)``
        (2) ``SphereGrid(DomType.ISOBI, ang_type, phi_d, theta_d, theta_h)``
        (3) ``SphereGrid(DomType.UNI, ang_type, theta_i, phi_i, theta_o, phi_o)`` NOTE [NOT IMPLEMENTED]
        """
        params = list(params)
        for i in range(len(params)):
            params[i] = np.asarray(params[i])
            if params[i].ndim != 1:
                raise ValueError(f"Given shape of params[{i}] is {params[i].shape}, but it should have `ndim == 1`.")
        params_grid = np.meshgrid(*params, indexing='ij')
        SphGrid = cls(dom_type, ang_type, *params_grid)

        # ---------- Compute weights ----------        
        if dom_type == DomType.UNI:
            th_rad, ph_rad = radian_regularize(ang_type, *params_grid)
            th_range, ph_range = radian_regularize(ang_type, *params)

            dth = interval_length(th_range, 0, np.pi) # TODO: generalize to cyclic shifting
            dph = interval_length(ph_range, 0, 2*np.pi)
            dth, dph = np.meshgrid(dth, dph, indexing='ij')
            Jacob = np.sin(th_rad)
            SphGrid._weight = Jacob*dth*dph
        elif dom_type == DomType.BI:
            raise NotImplementedError()
        else: # dom_type in [DomType.ISOBI, DomType.ISOBI2]
            ## NOTE It computes J(subspace measure from R^6 / phi_d, theta_d, theta_h),
            ##      2pi from int_0^2pi{d phi_h} should be computed outside of here,
            ##      such as `SphereGrid.SHio_iso_upto`
            pd_rad, td_rad, th_rad = radian_regularize(ang_type, *params_grid)
            pd_range, td_range, th_range = radian_regularize(ang_type, *params)

            dpd = interval_length(pd_range, -np.pi, np.pi) # TODO: generalize to cyclic shifting
            dtd = interval_length(td_range, 0, np.pi/2)
            dth = interval_length(th_range, 0, np.pi/2) # NOTE currently BRDF only, TODO: generalize to BSDF
            dpd, dtd, dth = np.meshgrid(dpd, dtd, dth, indexing='ij')
            Jacob = 4*np.sin(th_rad)*np.sin(td_rad)*np.cos(td_rad)
            SphGrid._weight = Jacob*dpd*dtd*dth
        return SphGrid
    
    @classmethod
    def from_delta(cls,
                   dom_type: DomType,
                   ang_type: AngType,
                   *params:  Sequence[npt.ArrayLike],
                  ) -> SphereGrid:
        r"""
        Construct a `SphereGrid` instance with a single point.
        Its primary usage is to represent Dirac delta spherical functions.
        
        Parameters
        ----------
        dom_type: DomType
        params: Sequence of array_like
            Similar to the default constructor `SphereGrid()`, Argument ``params`` (sequence of broadcastable arrays) depends the value of ``dom_type``:

            (1) ``SphereGrid(DomType.UNI, ang_type, theta, phi)``
            (2) ``SphereGrid(DomType.ISOBI, ang_type, phi_d, theta_d, theta_h)``
            (3) ``SphereGrid(DomType.BI, ang_type, theta_i, phi_i, theta_o, phi_o)`` NOTE [NOT IMPLEMENTED]
        
        Return
        ------
        sphG_delta: SphereGrid
        
        See Also
        --------
        SphereFrameField.from_delta
        ScalarField.from_delta
        StokesField.from_delta
        MuellerField.from_delta
        
        Notes
        -----
        The main feature of this method is related to which value ``sphG_delta.weight()`` should become
        to represent a Dirac delta function. For example, a scalar field object ``scalF = psh.ScalarField(sphG_delta, fval)``
        with a single scalar value ``fval: float`` should represent a Dirac delta function
        :math:`f_0\delta(\hat\omega, \hat\omega_0)`, where :math:`\hat\omega_0` and :math:`f_0` denote
        ``sphG_delta.vec`` and ``fval``, respectively. Then its integral over the sphere should be:
        
        .. math:: \int_{\hat{\mathbb S}^2}{f_0\delta(\hat\omega, \hat\omega_0) \mathrm d \hat\omega} = f_0.

        In ``polarsh``, the integral of the scalar field is computed as follows:

        .. math:: \mathtt{scalF.integral()} = \sum_i f(\hat \omega_i) \Delta\hat\omega_i = f_0 \cdot \mathtt{sphG.weight()}.

        Then we observe that ``sphG_delta.weight() == 1``.
        
        This derivation assumed ``dom_type == DomType.UNI``. For ``dom_type == DomType.BI``, the weight value still becomes one for the same reason.

        However, for ``dom_type == DomType.ISOBI``, one may consider several choices of Dirac delta weights.
        ``polarsh`` aims to make the returned instance of ``sphG_delta = SphereGrid.from_delta(DomType.ISOBI, ...)`` the following Dirac delta function:

        .. math:: \mathtt{\text{sphG_delta}}(\hat\omega_i,\hat\omega_o) = f_0\int_{0}^{2\pi}{\delta(\vec R_{\hat z_g}(\phi)\hat\omega_i,\hat\omega_{i,0})\delta(\vec R_{\hat z_g}(\phi)\hat\omega_o,\hat\omega_{i,0})\mathrm d \phi}.

        Then its integral over the produce of two spherical domains is:

        .. math:: \int_{\hat{\mathbb S}^2 \times\hat{\mathbb S}^2}{\mathtt{\text{sphG_delta}}(\hat\omega_i,\hat\omega_o)\mathrm d \hat\omega_i\mathrm d\hat\omega_o} = 2\pi f_0.

        We still get ``sphG_delta.wegiht() == 1``.
        """
        for i, param in enumerate(params):
            param = np.asarray(param)
            assert param.size == 1, (
                f"Each parameter should be a single value. "
                f"Invalid shape for the {i}-th parameter: {param.shape}"
            )
        sphG = cls(dom_type, ang_type, *params)
        sphG._weight = np.ones(sphG.shape)
        if False and sphG.dom_type in [DomType.ISOBI, DomType.ISOBI2]:
            _, theta_d, theta_h = params
            sphG._weight *= 4 * np.sin(theta_h) * np.sin(theta_d) * np.cos(theta_d)
        return sphG

    @property
    def x(self) -> np.ndarray:
        return self.vec[..., 0]
    @property
    def y(self) -> np.ndarray:
        return self.vec[..., 1]
    @property
    def z(self) -> np.ndarray:
        return self.vec[..., 2]
    
    def __repr__(self) -> str:
        result  = (
            f"{type(self).__name__}[\n" # Overrided
            f"  dom_type = {repr(self.dom_type)},\n"
            f"  shape = [{str(self.shape)[1:-1]}],\n"
             "]"
        )
        return result

    def weight(self) -> np.ndarray: # *
        """
        DomType.UNI:   scipy.spatial.SphericalVoronoi
        DomType.BI:    Not implemented yet
        DomType.ISOBI: mesh grid assumption

        NOTE See MuellerField.dot_domain too
        """
        if self._weight is None:
            if self.dom_type == DomType.UNI:
                sphVor = SphericalVoronoi(self.vec.reshape(-1, 3))
                W = sphVor.calculate_areas().reshape(self.shape)
            elif self.dom_type == DomType.BI:
                raise NotImplementedError()
            else: # self.dom_type in [DomType.ISOBI, DomType.ISOBI2]
                raise NotImplementedError()
            self._weight = W
        return self._weight

    def copy_weight(self, SphGrid):
        assert self.shape == SphGrid.shape, f"Two SphereGrid instances should have the same shape, but currently: {self.shape}, {SphGrid.shape}"
        if SphGrid._weight is not None:
            self._weight = SphGrid.weight()
    
    def iter_partition(self, n: int) -> Iterator[SphereGridSlice]:
        assert isinstance(n, int)
        assert n > 0
        d = math.ceil(self.size / n)
        for i in range(n):
            yield SphereGridSlice(self, np.s_[i*d : (i+1)*d])

    def apply_rotation(self, rotation: RotationLike) -> SphereGrid:
        """
        The result will be cached
        """
        R = rotation2quat(rotation)
        rotvec = rotation if np.asarray(rotation).shape == (3,) else R.to_rotation_vector
        rotvec_tup = tuple(rotation) if np.asarray(rotation).shape == (3,) else tuple(R.to_rotation_vector)
        rotation = R.to_rotation_matrix
        
        if not rotvec_tup in self.__cache_rotated:
            if self.dom_type == DomType.UNI:
                vec_f = matmul_vec1d(rotation, self.vec)
                theta_f, phi_f = vec2sph(vec_f, ang_type=self.ang_type)
                SphGrid = SphereGrid(self.dom_type, self.ang_type, theta_f, phi_f)
                SphGrid.copy_weight(self)
                for visobj in self.VisObj_list:
                    SphGrid.VisObj_list.append(visobj.apply_rotation(rotation))
                SphGrid._unrotated = self
            else:
                raise NotImplementedError()
            self.__cache_rotated[rotvec_tup] = SphGrid
        return self.__cache_rotated[rotvec_tup]

    def upsample(self, usamp: int) -> SphereGrid:
        assert isinstance(usamp, int)
        assert usamp > 0
        if usamp == 1:
            return self
        raise NotImplementedError("Must be overrided.")
    
    def downsample_fval(self, fval: npt.ArrayLike) -> np.ndarray:
        """
        Downsample given function values into ``self.shape``.
        This method only performs simple downsampling by averaging the same size of patches in ``fval``,
        so that ``fval.shape[:self.ndim]`` should consist of multiplese of ``self.shape``.

        Parameters
        ----------
        fval: array_like[*g2, *c]
            ``fval.shape[i]`` for ``i < self.shape`` should be a multiple of ``self.shape[i]``.
        
        Return
        ------
        np.ndarray[*g, *c]

        Examples
        --------
        >>> sphG = psh.SphereGridEquirect(16, 32)
        >>> print(sphG.shape)
        (16, 32)
        >>> fval = np.arange(64*64*3.0).reshape(64, 64, 3)
        >>> fval_dsamp = sphG.downsample_fval(fval)
        >>> print(fval_dsamp.shape)
        (16, 32, 3)
        >>> assert np.allclose(fval_dsamp, fval.rehsape(16, 4, 32, 2, 3).mean((1, 2)))
        """
        if self._unrotated is None:
            raise NotImplementedError("Must be overrided.")
        else:
            return self._unrotated.downsample_fval(fval)

    def as_image(self, fval: npt.ArrayLike) -> np.ndarray:
        assert fval.shape[:self.ndim] == self.shape
        raise NotImplementedError("Must be overrided.")

    def pad_spherical(self, fval: npt.ArrayLike) -> np.ndarray:
        """
        Apply spheriacal padding on given ``fval`` such that accessing ``fval`` with
        indices within ``-1 <= idx < 0`` or ``img_size <= idx < img_size+1`` produces
        values at relavent positions on ``fval``.
        
        Parameters
        ----------
        fval: array_like
            ``fval.shape[:2]`` should match with the shape of outputs of ``self.as_image()``.
            In other words, ``fval.shape[:2] == sef.shape`` for `SphereGridEquirect`, `SphereGridMirrorball`, 
            `SphereGridHemispheres`, and `SphereGridOctahedron`, while ``fval.shape[:2] == (3*edge, 4*edge)`` for
            the ``SphereGridCube(edge)`` instance.
        
        Return
        ------
        fval_pad: np.ndarray
            ``fval_pad.shape[i] == fval.shape[i] +2`` for ``i in range(2)``.

        Examples
        --------
        ```
        >>> sphG = psh.SphereGridEquirect(16, 32)
        >>> img = np.arange(16*32.0).reshape(16, 32)
        >>> img_pad = sphG.pad_spherical(img)
        >>> print(img_pad.shape)
        (18, 34)
        >>> assert np.allclose(img_pad[1:-1, 1:-1], img)
        >>> assert np.allclose(img_pad[0, :], img_pad[1, ::-1])
        >>> assert np.allclose(img_pad[:, 0], img_pad[:, -2])
        ```
        """
        raise NotImplementedError("This method must be overrided in subclasses. "
                                  f"{type(self)} class does not have its implementation.")

    def eval_texture(self, fval: npt.ArrayLike, *indices: npt.ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        """
        Slightly different from `polarsh.numeric.indexing_frac`, this method maps [0, N] into [0, N-1].

        Parameters
        ----------
        fval: array_like[*g, *c]
            Grid shape ``g`` for ``self``, and any channel shape ``c`` allowed.
        *indices: array_like[int] for each
            Index arrays ``indices[i]`` must be broadcastable. Currently all overrided method in subclasses requires exactly two arguments for ``*indices``.
        pad_spherical: bool, default: False

        Return
        ------
        np.ndarray[*sh, *c]
            where, ``sh = np.broadcast_shapes(indices[0], indices[1])``

        Examples
        --------
        e.g., for ``arr[N, ...]``,

        >>> np.allclose(self.eval_texture(arr, 0.0), arr[0])
        True
        >>> np.allclose(self.eval_texture(arr, 0.5), arr[0])
        True
        >>> np.allclose(self.eval_texture(arr, 1.0), (arr[0] + arr[1]) / 2)
        True
        >>> np.allclose(self.eval_texture(arr, N), arr[N-1])
        True
        """
        raise NotImplementedError("Must be overrided.")
    
    def vec2idx(self, vec: npt.ArrayLike) -> np.ndarray:
        """
        Parameters
        ----------
        vec: array_like[*, 3]

        Returns
        -------
        idx_h: np.ndarray[*]
        idx_w: np.ndarray[*]

        Notes
        -----
        For `psh.SphereGridCube`, return values are in ``(0, 0)`` to ``(3*edge, 4*edge)``, not ``(6, edge, edge)``.
        """
        raise NotImplementedError(f"Use an overrided method.")
    
    def vec2texture(self, fval: npt.ArrayLike, vec: npt.ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        """
        Parameters
        ----------
        fval: array_like[*g, *c]
            ``fval.shape[:self.ndim] == self.shape``
        vec: array_like[*g2, 3]
            Any shape with the length 3 along the last axis, i.e.,
            ``vec.shape[-1] == 3``.
        
        Return
        ------
        fval_res: np.ndarray[*g2, *c]
            Its shape will be ``self.shape + vec.shape[:-1]``.

        See Also
        --------
        ScalarField.resample_on
        ScalarField.eval_at
        SphereGrid.eval_texture

        Notes
        -----
        For `SphereGridCube` instance with the edge size ``edge``, the ``fval`` parameter in `SphereGrid.vec2texture` should have
        a shape ``[6, edge, edge, ...]``, but the parameter with the same name in ``SphereGrid.eval_texture`` should have
        a shape ``[3*edge, 4*edge, ...]`` or ``[3*edge+2, 4*edge, ...]```.

        Thus, `SphereGridCube` override this method, but not other subclasses.
        `SphereGridPersp` also override this method to zero-pad pixels outside of the field of view.
        """
        return self.eval_texture(fval, *self.vec2idx(vec), pad_spherical=pad_spherical)

    def ThetaPhiFrameField(self, quiet: Optional[bool]=True) -> SphereFrameField:
        if self._canMF is None: 
            if self.dom_type == DomType.UNI:
                F = sph2Ftp(self.theta_grid, self.phi_grid, vec=self.vec, ang_type=self.ang_type)
                self._canMF = SphereFrameField(self, F, quiet=quiet)
            else: # self.dom_type == DomType.BI or DomType.ISOBI:
                Fi = sph2Ftp(self.thetai_s2m, self.phii_s2m, vec=self.veci_s2m, ang_type=self.ang_type)
                Fo = sph2Ftp(self.thetao, self.phio, vec=self.veco, ang_type=self.ang_type)
                self._canMF = SphereFrameField(self, Fi, Fo, quiet=quiet)
        return self._canMF
    
    def PhiThetaFrameField(self, quiet: Optional[bool]=True) -> SphereFrameField:
        if self._ptMF is None: 
            if self.dom_type == DomType.UNI:
                F = sph2Fpt(self.theta_grid, self.phi_grid, vec=self.vec, ang_type=self.ang_type)
                self._ptMF = SphereFrameField(self, F, quiet=quiet)
            else: # self.dom_type == DomType.BI or DomType.ISOBI:
                Fi = sph2Fpt(self.thetai_s2m, self.phii_s2m, vec=self.veci_s2m, ang_type=self.ang_type)
                Fo = sph2Fpt(self.thetao, self.phio, vec=self.veco, ang_type=self.ang_type)
                self._ptMF = SphereFrameField(self, Fi, Fo, quiet=quiet)
        return self._ptMF

    def GeodesicFrameField(self, quiet: bool=True) -> SphereFrameField:
        '''
        Moving frame obtained using parallel transport from the zenith
        along geodesics
        '''
        if self._geoMF is None: 
            if self.dom_type == DomType.UNI:
                F = sph2Fgeo(self.theta_grid, self.phi_grid)
                self._geoMF = SphereFrameField(self, F, quiet=quiet)
            else: # self.dom_type == DomType.BI or DomType.ISOBI:
                raise NotImplementedError()
        return self._geoMF
    
    def RusinkiewiczFrameField(self, quiet: bool=True) -> SphereFrameField:
        '''
        Moving_frame
        [SB 2018]
        '''
        if not (hasattr(self, 'phid_grid') and hasattr(self, 'thetad_grid') and hasattr(self, 'thetah_grid')):
            raise ValueError(f"Fields `phid_grid`, `thetad_grid`, and `thetah_gird` must be exist.")
        if self._rusMF is None:
            Fo = rotz(-np.pi/2)
            Fi = roty(np.pi) @ Fo
            Fi = roty(self.thetad_grid) @ Fi
            Fo = roty(-self.thetad_grid) @ Fo
            Rhd = roty(self.thetah_grid) @ rotz(self.phid_grid)
            if hasattr(self, 'phih_grid'):
                Rhd = rotz(self.phih_grid) @ Rhd
            Fi = Rhd @ Fi
            Fo = Rhd @ Fo
            self._rusMF = SphereFrameField(self, Fi, Fo, quiet=quiet)
        return self._rusMF

    def PerspectiveFrameField(self, up: npt.ArrayLike, quiet: Optional[bool]=True) -> SphereFrameField:
        '''
        See the docstring of `SphereFrameField_args_from_persp` in this file.
        NOTE this moving frame yields singular points on every point in a great circle. Only useful for partial solid angles.
        '''
        if self.dom_type != DomType.UNI:
            raise NotImplementedError()
        up = np.asarray(up).squeeze()
        if up.shape != (3,):
            raise ValueError(f"Invaild shape of `up` ({up.shape}). It must be (3,).")
        Fx = normalize(np.cross(up, self.vec))
        Fy = normalize(np.cross(self.vec, Fx))
        
        F = np.stack([Fx, Fy, self.vec], -1)
        return SphereFrameField(self, F, quiet=quiet)
    
    def CubemapFrameField(self, quiet: Optional[bool]=True) -> SphereFrameField:
        """
        TODO: Add an argument `to_world`.
        """
        if self._cubeMF is None:
            if self.dom_type != DomType.UNI:
                raise NotImplementedError()
            F = vec2Fcube(self.vec)
            self._cubeMF = SphereFrameField(self, F, quiet=quiet)
        return self._cubeMF
    
    def TD17FrameField(self) -> SphereFrameField:
        """
        A numerically stable moving frame.

        Reference:
        * "Building an Orthonormal Basis, Revisited" by Tom Duff, James Burgess, Per Christensen, Christophe Hery, Andrew Kensler, Max Liani, and Ryusuke Villemin (JCGT Vol 6, No 1, 2017)
        * func:`coordinate_system` in https://github.com/mitsuba-renderer/mitsuba3/blob/master/include/mitsuba/core/vector.h
        """
        if self._TD17MF is None:
            if self.dom_type == DomType.UNI:
                F = vec2FTD17(self.vec)
                self._TD17MF = SphereFrameField(self, F)
            else:
                Fi = vec2FTD17(self.veci_s2m)
                Fo = vec2FTD17(self.veco)
                self._TD17MF = SphereFrameField(self, Fi, Fo)
        return self._TD17MF
    
    def standardFrameField(self) -> SphereFrameField:
        """
        Reference:
        * Section E of Supplemental Document of
        "Frame-Free Directional Mueller Calculus using Polarized Spherical Harmonics"
        by Shinyoung Yi, Jiwoong Na, Seungmin Hwang, Inseung Hwang, and Min H. Kim
        (ACM Trans. Graph. Vol 44, No 6 2025 https://dl.acm.org/doi/abs/10.1145/3763276)
        """
        raise TypeError("This method should be called from its subclasses.")

    def project_UNI(self) -> Tuple[SphereGrid, SphereGrid]:
        assert self.dom_type != DomType.UNI
        sphGi = SphereGrid(DomType.UNI, self.ang_type, self.thetai_s2m, self.phii_s2m)
        sphGo = SphereGrid(DomType.UNI, self.ang_type, self.thetao, self.phio)
        return sphGi, sphGo

    def SH_upto(self,          # *g := self.shape
                level:    int, # =: L
                sh_type:  SHType = SHType.COMP,
                rotated:  Optional[npt.ArrayLike] = None,
               ) ->       np.ndarray: # [*g,N(L)] | [|*g|,N(L)]
        sh_type = SHType(sh_type)
        if self.dom_type == DomType.UNI:
            return sph2SH_upto(self.theta_grid, self.phi_grid, level, sh_type, ang_type=self.ang_type, rotated=rotated)
        else:
            raise NotImplementedError()
    
    def SHi_upto(self,         # *g := self.shape
                 level:   int, # =: L
                 sh_type: SHType = SHType.COMP,
                )      -> npt.ArrayLike: # [*g,N] | [|*g|,N] where N:=N(L, DUNI)
        '''
        NOTE Use s2m convention.
        '''
        assert self.dom_type != DomType.UNI
        return sph2SH_upto(self.thetai_s2m, self.phii_s2m, level, sh_type, ang_type=self.ang_type)
    
    def SHo_upto(self,         # *g := self.shape
                 level:   int, # =: L
                 sh_type: SHType = SHType.COMP,
                )      -> npt.ArrayLike: # [*g,N] | [|*g|,N] where N:=N(L, DUNI)
        assert self.dom_type != DomType.UNI
        return sph2SH_upto(self.thetao, self.phio, level, sh_type, ang_type=self.ang_type)
    
    def SHi_phii0_upto(self,         # *g := self.shape
                       level:   int, # =: L
                       sh_type: SHType = SHType.COMP,
                      )      -> npt.ArrayLike: # [*g,N] | [|*g|,N] where N:=N(L, DUNI)
        '''
        NOTE Use s2m convention.
        '''
        assert self.dom_type in [DomType.ISOBI, DomType.ISOBI2]
        return sph2SH_upto(self.thetai_s2m, 0, level, sh_type, ang_type=self.ang_type)
    
    def SHo_phii0_upto(self,         # *g := self.shape
                       level:   int, # =: L
                       sh_type: SHType = SHType.COMP,
                      )      -> npt.ArrayLike: # [*g,N] where N:=N(L, DUNI)
        assert self.dom_type in [DomType.ISOBI, DomType.ISOBI2]
        return sph2SH_upto(self.thetao, -self.phii_s2m, level, sh_type, ang_type=self.ang_type)
    
    def s2SHi_upto(self,         # *g := self.shape
                   level:   int, # =: L
                   sh_type: SHType = SHType.COMP,
                  )      -> npt.ArrayLike: # [*g,N] | [|*g|,N] where N:=N(L, DUNI)
        '''
        NOTE Use s2m convention.
        '''
        assert self.dom_type != DomType.UNI
        return sph2s2SH_upto(self.thetai_s2m, self.phii_s2m, level, sh_type, ang_type=self.ang_type)
    
    def s2SHo_upto(self,         # *g := self.shape
                   level:   int, # =: L
                   sh_type: SHType = SHType.COMP,
                  )      -> npt.ArrayLike: # [*g,N] | [|*g|,N] where N:=N(L, DUNI)
        assert self.dom_type != DomType.UNI
        return sph2s2SH_upto(self.thetao, self.phio, level, sh_type, ang_type=self.ang_type)
    
    def s2SHi_phii0_upto(self,         # *g := self.shape
                         level:   int, # =: L
                         sh_type: SHType = SHType.COMP,
                        )      -> npt.ArrayLike: # [*g,N] | [|*g|,N] where N:=N(L, DUNI)
        '''
        NOTE Use s2m convention.
        '''
        assert self.dom_type in [DomType.ISOBI, DomType.ISOBI2]
        return sph2s2SH_upto(self.thetai_s2m, 0, level, sh_type, ang_type=self.ang_type)
    
    def s2SHo_phii0_upto(self,         # *g := self.shape
                         level:   int, # =: L
                         sh_type: SHType = SHType.COMP,
                        )      -> npt.ArrayLike: # [*g,N] where N:=N(L, DUNI)
        assert self.dom_type in [DomType.ISOBI, DomType.ISOBI2]
        return sph2s2SH_upto(self.thetao, -self.phii_s2m, level, sh_type, ang_type=self.ang_type)
    
    def SHio_iso_upto(self,         # *g := self.shape
                      level:   int, # =: L
                      spin2:   Tuple[bool,bool],
                      sh_type: SHType = SHType.COMP,
                     )      -> npt.ArrayLike | Tuple[npt.ArrayLike, npt.ArrayLike]: # [*g,N]
        '''
        Return Y so that s2SH coefficient of a Mueller matrix M is:
            int <Y, M> d(phi_d, theta_d, theta_h)
        Complex spin2-SH w.r.t. the canonical moving frame.
        
        Parameters
        ----------
        level:    int (=: L)
        spin2:    (bool, bool), incident and outgoing resp.
        sh_type:  SHType
        
        Returns
        -------
        Y:        array_like[*g, N],                    if spin2 != (True,True)
        (Y1, Y2): (array_like[*g, N], array_like[*g, N]), if spin2 == (True,True)
            - N := N(L, DomType.ISOBI) NOTE always `DomType.ISOBI` even if `self.dom_type == DomType.ISOBI2`.
            - When a 2x2 target Mueller matrix M is decomposed into
                M = R^{2x2}(Y1) + R^{2x2}(Y2) @ [[1,0],[0,-1]],
                Y1 and Y2 will be inner producted to a and b, resp.
        
        NOTE Refer to `2022.08.30. Factorizing 3-parameter BSDF.md`.
        '''
        assert self.dom_type in [DomType.ISOBI, DomType.ISOBI2]
        if sh_type == SHType.REAL:
            raise NotImplementedError()
        lms = level2lms(level, DomType.ISOBI)
        li, lo, m = lms[:,0], lms[:,1], lms[:,2]
        if spin2 != (False, True):
            Yi = self.s2SHi_upto(level, sh_type.for_spin2) if spin2[0] else \
                 self.SHi_upto(level, sh_type.for_spin0)
            Yo = self.s2SHo_upto(level, sh_type.for_spin2) if spin2[1] else \
                 self.SHo_upto(level, sh_type.for_spin0)
        else: # spin2 == (False, True)
            Yi = self.SHi_phii0_upto(level, sh_type.for_spin0)
            Yo = self.s2SHo_phii0_upto(level, sh_type.for_spin2)
        
        Yi_idxing = lambda l, m: SH_indexing(Yi, DomType.UNI, l, m)
        Yo_idxing = lambda l, m: SH_indexing(Yo, DomType.UNI, l, m)
        
        if spin2 == (False, False):
            ## Scalar to scalar
            if sh_type == SHType.COMP:
                ## (mi, mo) == (m, m)
                return 2*np.pi * Yi_idxing(li, m).conj() * Yo_idxing(lo, m)
            else:
                ## (mi, mo) == (m, |m|)
                Y = np.pi * Yi_idxing(li, m).conj() * Yo_idxing(lo, abs(m))
                Y[..., m == 0] *= 2
                return Y
        
        elif spin2 == (True, False):
            ## Vector to scalar
            if sh_type == SHType.COMP: raise NotImplementedError()
            ## (mi, mo) == (m, |m|)
            Y = np.pi * Yi_idxing(li, m) * Yo_idxing(lo, abs(m))
            Y[..., m == 0] *= 2
            return Y
            
        elif spin2 == (False, True):
            ## Scalar to vector
            if sh_type == SHType.COMP: raise NotImplementedError()
            ## (mi, mo) == (|m|, m)
            Y = np.pi * Yi_idxing(li, abs(m)) * Yo_idxing(lo, m)
            Y[..., m == 0] *= 2
            return Y
        
        else:
            ## Vector to vector
            assert spin2 == (True, True)
            ## NOTE independent of `sh_type`
            ## (mi, mo) == (m, m) for Y1, and == (m, -m) for Y2
            Y1 = 2*np.pi * Yi_idxing(li, m).conj() * Yo_idxing(lo, m)
            Y2 = 2*np.pi * Yi_idxing(li, m)        * Yo_idxing(lo, -m)
            return Y1, Y2

    
    def dsamp_index_exp(self, dsamp: int):
        """
        `np.index_exp` for downsampling the sphere grid.
        The primary usage is visualization.
        This method will be overrided.
        """
        if self._unrotated is None:
            idx_exp = ()
            for i in self.axes:
                idx_exp += np.index_exp[::dsamp]
        else:
            idx_exp = self._unrotated.dsamp_index_exp(dsamp)
        return idx_exp
    
    def visualize(self,
                  marker_size: Optional[float] = 3.0,
                  marker_dsamp: Optional[int] = 1,
                  title: Optional[str] = None,
                  help: Optional[bool] = None):
        canvas, view, help_buffer = vputil.gen_vispy_canvas()
        axes, event_a = vputil.gen_vispy_axes(view.scene)
        sphere = vispy.scene.visuals.Sphere(radius=0.999999, parent=view.scene)

        idx_exp = self.dsamp_index_exp(marker_dsamp)
        grid = vispy.scene.visuals.Markers(parent=view.scene)
        grid.set_data(self.vec[idx_exp].reshape(-1, 3),
                      edge_width=0,
                      face_color=(0., 0., 0., 0.8),
                      size=marker_size)

        @canvas.events.key_press.connect
        def on_key_press(event):
            if event.key == "a":
                event_a()
        
        if help is None:
            help = vputil._vis_options_vispy['help']
        if help:
            help_buffer.update(vputil.HelptextEnum.A_global_axes)
        
        if title is not None:
            vputil.vispy_attach_title(view, title)
        return canvas

class SphereGridSlice(SphereGrid):
    def __init__(self,
                 sphG: SphereGrid,
                 s_:   slice,
                ):
        params = [grid[s_] for grid in sphG.grid_list_1d]
        super().__init__(sphG.dom_type, sphG.ang_type, *params, quick=True)
        self.parent = sphG
        self.slice = s_
        for grid_s, grid in zip(self.grid_list, sphG.grid_list):
            assert (grid_s.base is grid) or (grid_s.base is grid.base)

    @property
    def vec(self) -> np.ndarray:
        return self.parent.vec[self.slice]

class SphereGridEquirect(SphereGrid):
    __obj_cache = {}

    def __new__(cls, h: int, w: int, *args, **kargs):
        if (h, w) in cls.__obj_cache:
            return cls.__obj_cache[(h, w)]
        else:
            obj = super().__new__(cls)
            return obj
    
    def __init__(self, h: int, w: int):
        if (h, w) in self.__obj_cache:
            assert self is self.__obj_cache[(h, w)]
            return
        else:
            self.__obj_cache[(h, w)] = self
        
        self.h = h
        self.w = w
        self.theta_range, self.phi_range = linspace_tp(h, w)
        
        params_grid = np.meshgrid(self.theta_range, self.phi_range, indexing='ij')
        super().__init__(DomType.UNI, AngType.RAD, *params_grid)
        self.__compute_weight()
        self.VisObj_list.append(vputil.visUVSphere)
    
    def __compute_weight(self):
        if not self._weight is None:
            raise RuntimeError("The weight is already computed.")
        dth = interval_length(self.theta_range, 0, np.pi) # TODO: generalize to cyclic shifting
        dph = interval_length(self.phi_range, 0, 2*np.pi)
        dth, dph = np.meshgrid(dth, dph, indexing='ij')
        Jacob = np.sin(self.theta_grid)
        self._weight = Jacob*dth*dph
    
    @classmethod
    def clear_cache(cls):
        cls.__obj_cache.clear()

    def upsample(self, usamp: int) -> SphereGridEquirect:
        assert isinstance(usamp, int)
        assert usamp > 0
        if usamp == 1:
            return self
        else:
            return SphereGridEquirect(self.h*usamp, self.w*usamp)
    
    def downsample_fval(self, fval: npt.ArrayLike) -> np.ndarray:
        dsamp_h = fval.shape[0] // self.h
        dsamp_w = fval.shape[1] // self.w
        shape_grid, shape_chan = fval.shape[:2], fval.shape[2:]
        assert shape_grid == (self.h * dsamp_h, self.w * dsamp_w), f"Invalid shape:\n\t{fval.shape = } but {self.shape = }"
        if shape_grid == self.shape:
            return fval

        res = fval.reshape(self.h, dsamp_h, self.w, dsamp_w, *shape_chan)
        return np.mean(res, (1, 3))
    
    def as_image(self, fval: npt.ArrayLike) -> np.ndarray:
        assert fval.shape[:self.ndim] == self.shape
        return fval
    
    def pad_spherical(self, fval: npt.ArrayLike) -> np.ndarray:
        assert fval.shape[:2] == (self.h, self.w)
        shape_res = (self.h+2, self.w+2, *fval.shape[2:])
        fval_res = np.zeros(shape_res)
        fval_res[1:-1, 1:-1] = fval
        
        # Up and Down
        fval_res[0, 1:-1] = fval[0, ::-1]
        fval_res[-1, 1:-1] = fval[-1, ::-1]

        # Left and Right
        fval_res[:, 0] = fval_res[:, -2]
        fval_res[:, -1] = fval_res[:, 1]

        return fval_res

    def eval_texture(self, fval: npt.ArrayLike, *indices: npt.ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        idx_h, idx_w = indices
        
        mask_assert = (idx_h < 0) | (idx_h > self.h)
        if mask_assert.any():
            wh = np.where(mask_assert)
            i_err = [I[0] for I in wh]
            raise ValueError(f"The first argument must be in the closed interval [0, {self.h=}], but there is an invalid element.\n"
                             f"e.g. idx_h{i_err} = {idx_h[*i_err]}")
        
        idx_w = idx_w % self.w
        if pad_spherical:
            return indexing_frac(self.pad_spherical(fval), idx_h+0.5, idx_w+0.5, clip=True)
        else:
            return indexing_frac(fval, idx_h-0.5, idx_w-0.5, clip=True)

    def vec2idx(self, vec: npt.ArrayLike) -> np.ndarray:
        """
        Parameters
        ----------
        vec[*, 3]: assumed to be normalized

        Return
        ------
        idx_h[*, float], idx_w[*, float]: discretization will be done by flooring.
        """
        theta, phi = vec2sph(vec)
        idx_h = theta * self.h / np.pi
        idx_w = phi * self.w / (2*np.pi)
        idx_w = np.where(idx_w < 0, idx_w + self.w, idx_w)
        assert ((idx_h >= 0) & (idx_h <= self.h)).all()
        assert ((idx_w >= 0) & (idx_w <= self.w)).all()
        return idx_h, idx_w
    
    def standardFrameField(self) -> SphereFrameField:
        return self.PhiThetaFrameField()
    

class SphereGridMirrorball(SphereGrid):
    __obj_cache = {}

    def __new__(cls, size: int, *args, **kargs):
        if size in cls.__obj_cache:
            return cls.__obj_cache[size]
        else:
            obj = super().__new__(cls)
            return obj
    
    def __init__(self, size: int):
        '''
        To avoid NaN values, pixels outside of the ball mask have
        the same value as the nearest position inside the mask.
        '''
        if size in self.__obj_cache:
            assert self is self.__obj_cache[size]
            return
        else:
            self.__obj_cache[size] = self
        
        # ---------- Main 1 ----------
        # y, x = np.mgrid[1:-1:size*1j, -1:1:size*1j]
        pixhalf = 1/size
        x, y = np.meshgrid(np.linspace(-1, 1, size, endpoint=False) + pixhalf,
                           np.linspace(1, -1, size, endpoint=False) - pixhalf, indexing='xy')
        
        # ---------- Compute alpha channel ----------
        r_out = np.sqrt((np.abs(x) + pixhalf)**2 + (np.abs(y) + pixhalf)**2)
        r_in  = np.sqrt((np.abs(x) - pixhalf)**2 + (np.abs(y) - pixhalf)**2)
        self.alpha = np.select([r_out <= 1, r_in < 1],
                          [1, (1-r_in) / (r_out-r_in)], 0)
        
        # ---------- Main 2 ----------
        r_sq = x**2 + y**2
        r_sq = np.where(r_sq > 1, 1, r_sq)
        z = np.sqrt(1-r_sq)
        theta_mir, phi_mir = vec2sph(np.stack([x, y, z], -1))
        
        # ---------- m2s to s2m ----------
        # super().__init__(DomType.UNI, AngType.RAD, np.pi - theta_mir*2, phi_mir + np.pi)
        super().__init__(DomType.UNI, AngType.RAD, theta_mir*2, phi_mir)
        self.size = size
    
    @classmethod
    def clear_cache(cls):
        cls.__obj_cache.clear()

    def upsample(self, usamp: int) -> SphereGridMirrorball:
        assert isinstance(usamp, int)
        assert usamp > 0
        if usamp == 1:
            return self
        else:
            return SphereGridMirrorball(self.size*usamp)
    
    def downsample_fval(self, fval: npt.ArrayLike) -> np.ndarray:
        dsamp = fval.shape[0] // self.size
        shape_grid, shape_chan = fval.shape[:2], fval.shape[2:]
        assert shape_grid == (self.size * dsamp, self.size * dsamp), f"Invalid shape:\n\t{fval.shape = } but {self.shape = }"
        if shape_grid == self.shape:
            return fval

        res = fval.reshape(self.size, dsamp, self.size, dsamp, *shape_chan)
        return np.mean(res, (1, 3))
    
    def as_image(self, fval: npt.ArrayLike) -> np.ndarray:
        assert fval.shape[:self.ndim] == self.shape
        alpha_bd = np.expand_dims(self.alpha, tuple(range(self.ndim, fval.ndim)))
        shape_a = list(fval.shape)
        shape_a[self.ndim] = 1
        alpha_bd = np.broadcast_to(alpha_bd, shape_a)
        return np.concatenate([fval, alpha_bd], self.ndim)
    
    def eval_texture(self, fval: npt.ArrayLike, *indices: npt.ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        idx_h, idx_w = indices
        
        mask_assert = (idx_h < 0) | (idx_h > self.size) | (idx_w < 0) | (idx_w > self.size)
        if mask_assert.any():
            wh = np.where(mask_assert)
            i_err = [I[0] for I in wh]
            raise ValueError(f"The first argument must be in the closed interval [0, {self.h=}], but there is an invalid element.\n"
                             f"e.g. idx_h{i_err} = {idx_h[*i_err]}")
        
        if pad_spherical:
            return indexing_frac(self.pad_spherical(fval), idx_h+0.5, idx_w+0.5, clip=True)
        else:
            return indexing_frac(fval, idx_h-0.5, idx_w-0.5, clip=True)
    
    def vec2idx(self, vec: npt.ArrayLike) -> np.ndarray:
        """
        Input
        -----
        vec[*, 3]: assumed to be normalized

        Return
        ------
        idx_h[*, float], idx_w[*, float]: discretization will be done by flooring.
        """
        theta, phi = vec2sph(vec)
        # x, y, _ = npunstack(sph2vec((np.pi - theta)/2, phi + np.pi))
        x, y, _ = npunstack(sph2vec(theta/2, phi))
        idx_h = (-y+1) * self.size / 2
        idx_w = (x+1) * self.size / 2
        assert ((idx_h >= 0) & (idx_h <= self.size)).all()
        assert ((idx_w >= 0) & (idx_w <= self.size)).all()
        return idx_h, idx_w
    
    def standardFrameField(self) -> SphereFrameField:
        return self.GeodesicFrameField()
    
class SphereGridOctahedron(SphereGrid):
    __obj_cache = {}

    def __new__(cls, size: int, *args, **kargs):
        if size in cls.__obj_cache:
            return cls.__obj_cache[size]
        else:
            obj = super().__new__(cls)
            return obj
    
    def __init__(self, size: int):
        if size in self.__obj_cache:
            assert self is self.__obj_cache[size]
            return
        else:
            self.__obj_cache[size] = self
        
        # ---------- Main ----------
        pixhalf = 1/size
        x, y = np.meshgrid(np.linspace(-1, 1, size, endpoint=False) + pixhalf,
                           np.linspace(1, -1, size, endpoint=False) - pixhalf, indexing='xy')
        abs_xy = np.abs(x) + np.abs(y)
        z = 1 - abs_xy
        mask_lower = z < 0
        factor_lower = z[mask_lower]
        x[mask_lower] += factor_lower * np.where(x[mask_lower] >= 0, 1, -1)
        y[mask_lower] += factor_lower * np.where(y[mask_lower] >= 0, 1, -1)
        
        # `vec2sph` internally performs normalization
        super().__init__(DomType.UNI, AngType.RAD, *vec2sph(np.stack([x, y, z], -1)))
        self.size = size
    
    @classmethod
    def clear_cache(cls):
        cls.__obj_cache.clear()

    def upsample(self, usamp: int) -> SphereGridOctahedron:
        assert isinstance(usamp, int)
        assert usamp > 0
        if usamp == 1:
            return self
        else:
            return SphereGridOctahedron(self.size*usamp)
    
    def downsample_fval(self, fval: npt.ArrayLike) -> np.ndarray:
        dsamp = fval.shape[0] // self.size
        shape_grid, shape_chan = fval.shape[:2], fval.shape[2:]
        assert shape_grid == (self.size * dsamp, self.size * dsamp), f"Invalid shape:\n\t{fval.shape = } but {self.shape = }"
        if shape_grid == self.shape:
            return fval

        res = fval.reshape(self.size, dsamp, self.size, dsamp, *shape_chan)
        return np.mean(res, (1, 3))
    
    def as_image(self, fval: npt.ArrayLike) -> np.ndarray:
        return fval
    
    def eval_texture(self, fval: npt.ArrayLike, *indices: npt.ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        idx_h, idx_w = indices
        
        mask_assert = (idx_h < 0) | (idx_h > self.size) | (idx_w < 0) | (idx_w > self.size)
        if mask_assert.any():
            wh = np.where(mask_assert)
            i_err = [I[0] for I in wh]
            raise ValueError(f"The first argument must be in the closed interval [0, {self.h=}], but there is an invalid element.\n"
                             f"e.g. idx_h{i_err} = {idx_h[*i_err]}")
        
        if pad_spherical:
            return indexing_frac(self.pad_spherical(fval), idx_h+0.5, idx_w+0.5, clip=True)
        else:
            return indexing_frac(fval, idx_h-0.5, idx_w-0.5, clip=True)
    
    def vec2idx(self, vec: npt.ArrayLike) -> np.ndarray:
        """
        Input
        -----
        vec[*, 3]: assumed to be normalized

        Return
        ------
        idx_h[*, float], idx_w[*, float]: discretization will be done by flooring.
        """
        vec = vec / np.abs(vec).sum(-1, keepdims=True) # project onto the octahedron
        x, y, z = npunstack(vec)
        mask_negz = z < 0
        factor_m = z[mask_negz]
        x[mask_negz] -= factor_m * np.where(x[mask_negz] >= 0, 1, -1)
        y[mask_negz] -= factor_m * np.where(y[mask_negz] >= 0, 1, -1)
        idx_h = (-y+1) * self.size / 2
        idx_w = (x+1) * self.size / 2
        assert ((idx_h >= 0) & (idx_h <= self.size)).all()
        assert ((idx_w >= 0) & (idx_w <= self.size)).all()
        return idx_h, idx_w
    
    def standardFrameField(self) -> SphereFrameField:
        return self.GeodesicFrameField()

class SphereGridHemispheres(SphereGrid):
    __obj_cache = {}

    def __new__(cls, size: int, *args, **kargs):
        if size in cls.__obj_cache:
            return cls.__obj_cache[size]
        else:
            obj = super().__new__(cls)
            return obj
    
    def __init__(self, size: int):
        '''
        To avoid NaN values, pixels outside of the ball mask have
        the same value as the nearest position inside the mask.
        '''
        if size in self.__obj_cache:
            assert self is self.__obj_cache[size]
            return
        else:
            self.__obj_cache[size] = self
        
        # ---------- Main 1 (m2s coordinates) ----------
        # y, x = np.mgrid[1:-1:size*1j, -1:1:size*1j]
        pixhalf = 1/size
        x, y = np.meshgrid(np.linspace(-1, 1, size, endpoint=False) + pixhalf,
                           np.linspace(1, -1, size, endpoint=False) - pixhalf, indexing='xy')
        
        # ---------- Compute alpha channel ----------
        r_out = np.sqrt((np.abs(x) + pixhalf)**2 + (np.abs(y) + pixhalf)**2)
        r_in  = np.sqrt((np.abs(x) - pixhalf)**2 + (np.abs(y) - pixhalf)**2)
        self.alpha = np.select([r_out <= 1, r_in < 1],
                          [1, (1-r_in) / (r_out-r_in)], 0)
        self.alpha = np.stack([self.alpha, self.alpha]) # [2, size, size]
        # ---------- Main 2 ----------
        r_sq = x**2 + y**2
        r_sq = np.where(r_sq > 1, 1, r_sq)
        z = np.sqrt(1-r_sq)
        vec_m2s = np.stack([np.stack([x, y, z], -1),
                            np.stack([x, -y, -z], -1)])
        theta, phi = vec2sph(-vec_m2s)
        
        # ---------- m2s to s2m ----------
        super().__init__(DomType.UNI, AngType.RAD, theta, phi)
        self.size = size

    def dsamp_index_exp(self, dsamp: int):
        """
        `np.index_exp` for downsampling the sphere grid.
        The primary usage is visualization.
        """
        return np.index_exp[:, ::dsamp, ::dsamp]
    
    @classmethod
    def clear_cache(cls):
        cls.__obj_cache.clear()

    def upsample(self, usamp: int) -> SphereGridHemispheres:
        assert isinstance(usamp, int)
        assert usamp > 0
        if usamp == 1:
            return self
        else:
            return SphereGridHemispheres(self.size*usamp)
    
    def downsample_fval(self, fval: npt.ArrayLike) -> np.ndarray:
        dsamp = fval.shape[1] // self.size
        shape_grid, shape_chan = fval.shape[:3], fval.shape[3:]
        assert shape_grid == (2, self.size * dsamp, self.size * dsamp), f"Invalid shape:\n\t{fval.shape = } but {self.shape = }"
        if shape_grid == self.shape:
            return fval

        res = fval.reshape(2, self.size, dsamp, self.size, dsamp, *shape_chan)
        return np.mean(res, (2, 4))
    
    def as_image(self, fval: npt.ArrayLike) -> np.ndarray:
        """
        Parameters
        ----------
        fval[2, size, size, *c]

        Return
        ------
        res[size, 2*size, c[0]+1, *c[1:]]
        """
        assert fval.shape[:self.ndim] == self.shape # [2, size, size, ...]
        alpha_bd = np.expand_dims(self.alpha, tuple(range(self.ndim, fval.ndim))) # [2, size, size, 1, ..., 1]
        shape_a = list(fval.shape)
        shape_a[self.ndim] = 1
        alpha_bd = np.broadcast_to(alpha_bd, shape_a)
        
        fval_alpha = np.concatenate([fval, alpha_bd], self.ndim) # [2, size, size, c[0]+1, *c[1:]]
        return np.concatenate([fval_alpha[0], fval_alpha[1]], 1)
    
    def eval_texture(self, fval: npt.ArrayLike, *indices: npt.ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        idx_f, idx_h, idx_w = indices
        idx_f = np.asarray(idx_f)
        assert np.issubdtype(idx_f.dtype, np.integer), f"Invalid dtype: {idx_f.dtype = }"
        
        mask_assert = (idx_f < 0) | (idx_f >= 2)
        mask_assert |= (idx_h < 0) | (idx_h > self.size) | (idx_w < 0) | (idx_w > self.size)
        if mask_assert.any():
            wh = np.where(mask_assert)
            i_err = [I[0] for I in wh]
            raise ValueError(f"The first argument must be in the closed interval [0, {self.h=}], but there is an invalid element.\n"
                             f"e.g. idx_h{i_err} = {idx_h[*i_err]}")
        
        if pad_spherical:
            return indexing_frac(self.pad_spherical(fval), idx_f, idx_h+0.5, idx_w+0.5, clip=True)
        else:
            return indexing_frac(fval, idx_f, idx_h-0.5, idx_w-0.5, clip=True)
    
    def vec2idx(self, vec: npt.ArrayLike) -> np.ndarray:
        """
        Input
        -----
        vec[*, 3]: assumed to be normalized

        Return
        ------
        idx_f[*, int], idx_h[*, float], idx_w[*, float]: discretization will be done by flooring.
        """
        x, y, z = npunstack(vec)
        idx_f = np.where(z <= 0, 0, 1)
        idx_h = (np.where(idx_f == 0, y, -y) + 1) * self.size / 2
        idx_w = (-x+1) * self.size / 2
        assert ((idx_f >= 0) & (idx_f < 2)).all()
        assert ((idx_h >= 0) & (idx_h <= self.size)).all()
        assert ((idx_w >= 0) & (idx_w <= self.size)).all()
        return idx_f, idx_h, idx_w
    
    def standardFrameField(self) -> SphereFrameField:
        return self.TD17FrameField()

class SphereGridPersp(SphereGrid):
    def __init__(self,
                 h: int,
                 w: int,
                 fov_x_deg: float,
                 to_world: npt.ArrayLike = np.eye(3) # Transform
                ):
        theta, phi, _ = SphereFrameField_args_from_persp(h, w, fov_x_deg, to_world)
        super().__init__(DomType.UNI, AngType.RAD, theta, phi)
        self.h = h
        self.w = w
        self.to_world = to_world

        self.fov_x_deg = fov_x_deg
        self.fov_x_rad = np.deg2rad(fov_x_deg)
        self.fov_x_tan = np.tan(self.fov_x_rad/2)*2
        self.fov_y_tan = self.fov_x_tan * h/w
        self.fov_y_rad = np.arctan(self.fov_y_tan/2)*2
        self.fov_y_deg = np.rad2deg(self.fov_y_rad)

        self.__compute_weight()
        self.VisObj_list = self.__compute_VisObj_list()
    
    def __compute_weight(self):
        if not self._weight is None:
            raise RuntimeError("The weight is already computed.")
        '''
        NOTE # Derivation of equations
        sphere = {r in R3 | |r|=1}
        image plane = {(x,y,1)}
        projection: P(x,y)=(x,y,1)/|x,y,1| in sphere
        See the appropriate markdown document
        '''
        ### Cumulative sqrt(det J.T@J)
        CumDetJ = lambda x,y: np.arctan(x*y/np.sqrt(1+x*x+y*y))
        
        h, w = self.h, self.w
        i = colvec(np.arange(h))
        j = rowvec(np.arange(w))
        i,j = np.broadcast_arrays(i,j)

        x0 = 2/w*j - 1; x1 = 2/w*(j+1) - 1
        y0 = 2/h*i - 1; y1 = 2/h*(i+1) - 1
        x0 *= self.fov_x_tan/2; x1 *= self.fov_x_tan/2
        y0 *= self.fov_y_tan/2; y1 *= self.fov_y_tan/2

        W = CumDetJ(x1,y1)+CumDetJ(x0,y0)-CumDetJ(x0,y1)-CumDetJ(x1,y0)
        self._weight = np.broadcast_to(W, self.shape)
    
    def __compute_VisObj_list(self) -> List[vputil.VisObj]:
        """
        Used in `ScalarField.visualize()`
        """
        def imageplane2sphere(vertices, to_world = np.eye(3), depth = 1):
            # vertices[N, 3]
            vert_res = vertices + np.array([0, 0, depth])
            vert_res = matmul_vec1d(to_world, vert_res)
            return normalize(vert_res, -1)
        create_plane = vispy.geometry.create_plane

        tan_x, tan_y = self.fov_x_tan, self.fov_y_tan
        z = int(np.ceil(self.w * 2 / self.fov_x_tan))
        vertices_hw, indices_hw, _ = create_plane(tan_x, tan_y, self.w, self.h)
        vertices_zw, indices_zw, _ = create_plane(tan_x, 2, self.w, z)
        vertices_hz, indices_hz, _ = create_plane(2, tan_y, z, self.h)
        
        delta_tf_list = [np.eye(3), roty(np.pi),
                            rotx(np.pi/2), rotx(-np.pi/2),
                            roty(np.pi/2), roty(-np.pi/2)]

        vertices_list = [vertices_hw, vertices_hw, vertices_zw, vertices_zw, vertices_hz, vertices_hz]
        indices_list = [indices_hw, indices_hw, indices_zw, indices_zw, indices_hz, indices_hz]
        depth_list = np.repeat([1, tan_y/2, tan_x/2], 2)

        return [vputil.VisObj(imageplane2sphere(vertices['position'], self.to_world @ tf, depth),
                                              indices,
                                              vertices['texcoord'])
                for tf, vertices, indices, depth
                in zip(delta_tf_list, vertices_list, indices_list, depth_list)]

    def upsample(self, usamp: int) -> SphereGridPersp:
        assert isinstance(usamp, int)
        assert usamp > 0
        if usamp == 1:
            return self
        else:
            return SphereGridPersp(self.h*usamp, self.w*usamp, self.fov_x_deg, self.to_world)
    
    def downsample_fval(self, fval: npt.ArrayLike) -> np.ndarray:
        dsamp_h = fval.shape[0] // self.h
        dsamp_w = fval.shape[1] // self.w
        shape_grid, shape_chan = fval.shape[:2], fval.shape[2:]
        assert shape_grid == (self.h * dsamp_h, self.w * dsamp_w), f"Invalid shape:\n\t{fval.shape = } but {self.shape = }"
        if shape_grid == self.shape:
            return fval

        res = fval.reshape(self.h, dsamp_h, self.w, dsamp_w, *shape_chan)
        return np.mean(res, (1, 3))
    
    def as_image(self, fval: npt.ArrayLike) -> np.ndarray:
        assert fval.shape[:self.ndim] == self.shape
        return fval
    
    def eval_texture(self, fval: npt.ArrayLike, *indices: npt.ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        idx_h, idx_w = indices
        
        mask_assert = (idx_h < 0) | (idx_h > self.h) | (idx_w < 0) | (idx_w > self.w)

        """
        Currently this function fill zero values for points
        outside of the field of view of the perspective image.
        However, the author has been realized that the zero padding should be
        handled in other methods within the pipeline:
        `vec2texture()` -> `vec2idx()` and `eval_texture()`
        """
        res = indexing_frac(fval, idx_h-0.5, idx_w-0.5, clip=True)
        res[mask_assert] = 0.0
        return res
    
    def vec2idx(self, vec: npt.ArrayLike) -> np.ndarray:
        """
        Parameters
        ----------
        vec[*, 3]: array_like
            Assumed to be normalized.
            Elements having values orthogonal to the camera-front axis produce NaNs.

        Return
        ------
        idx_h[*, float], idx_w[*, float]: array_like
            Discretization will be done by flooring.
        """
        vec = matmul_vec1d(np.linalg.inv(self.to_world), vec)
        vec2d = vec[..., :2] / vec[..., 2:]
        vec2d *= [-self.w/self.fov_x_tan, self.h/self.fov_y_tan]
        vec2d += [self.w/2, self.h/2]
        return vec2d[..., 1], vec2d[..., 0]
    
    def vec2texture(self, fval: npt.ArrayLike, vec: npt.ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        assert self.shape == fval.shape[:self.ndim]
        shape_res = vec.shape[:-1] + fval.shape[self.ndim:]
        res = np.zeros(shape_res)

        local_z = matmul_vec1d(np.linalg.inv(self.to_world), vec)[..., 2]
        mask_in = local_z > 0

        res[mask_in] = self.eval_texture(fval, *self.vec2idx(vec[mask_in]), pad_spherical=pad_spherical)
        return res
    
    def standardFrameField(self) -> SphereFrameField:
        return self.PerspectiveFrameField(self.to_world[:, 1])

class SphereGridCube(SphereGrid):
    __obj_cache = {}

    def __new__(cls, edge: int, *args, **kargs):
        if edge in cls.__obj_cache:
            return cls.__obj_cache[edge]
        else:
            obj = super().__new__(cls)
            return obj
    
    def __init__(self, edge: int):
        '''
        env_tfs:
            Up
        Left Front Right Back
            Down
        world x,y,z == Right, Front, Up
        '''
        ## 'env_tf' is a transform which
        ##          maps frame generated by 'SphereFrameField_from_persp'
        ##          to env. frame describe above
        if edge in self.__obj_cache:
            assert self is self.__obj_cache[edge]
            return
        else:
            self.__obj_cache[edge] = self
        
        thetas = []; phis = [] #; Fs = []
        for row in env_tfs:
            for env_tf in row:
                if env_tf is None:
                    continue
                theta, phi, F = SphereFrameField_args_from_persp(edge, edge, 90, env_tf)
                thetas.append(theta); phis.append(phi) #; Fs.append(F)
        
        super().__init__(DomType.UNI, AngType.RAD, np.stack(thetas), np.stack(phis))
        self.edge = edge
        self.alpha = envmap_unfold(np.ones(self.shape))
        self.__compute_weight()
        self.VisObj_list.append(vputil.visCubeSphere)
    
    def dsamp_index_exp(self, dsamp: int):
        """
        `np.index_exp` for downsampling the sphere grid.
        The primary usage is visualization.
        """
        return np.index_exp[:, ::dsamp, ::dsamp]
    
    def __compute_weight(self): # Store the weight attr. only if it is not computed yet.
        if not self._weight is None:
            raise RuntimeError("The weight is already computed.")
        '''
        NOTE # Derivation of equations
        sphere = {r in R3 | |r|=1}
        image plane = {(x,y,1)}
        projection: P(x,y)=(x,y,1)/|x,y,1| in sphere
        See the appropriate markdown document
        '''
        ### Cumulative sqrt(det J.T@J)
        CumDetJ = lambda x,y: np.arctan(x*y/np.sqrt(1+x*x+y*y))
        
        h, w = self.edge, self.edge
        i = colvec(np.arange(h))
        j = rowvec(np.arange(w))
        i,j = np.broadcast_arrays(i,j)
        x0 = 2/w*j - 1; x1 = 2/w*(j+1) - 1
        y0 = 2/h*i - 1; y1 = 2/h*(i+1) - 1
        W = CumDetJ(x1,y1)+CumDetJ(x0,y0)-CumDetJ(x0,y1)-CumDetJ(x1,y0)
        self._weight = np.broadcast_to(W, self.shape)
    
    @classmethod
    def clear_cache(cls):
        cls.__obj_cache.clear()
    
    def upsample(self, usamp: int) -> SphereGridCube:
        assert isinstance(usamp, int)
        assert usamp > 0
        if usamp == 1:
            return self
        else:
            return SphereGridCube(self.edge*usamp)
    
    def downsample_fval(self, fval: npt.ArrayLike) -> np.ndarray:
        dsamp = fval.shape[1] // self.edge
        shape_grid, shape_chan = fval.shape[:3], fval.shape[3:]
        assert shape_grid == (6, self.edge*dsamp, self.edge*dsamp), f"Invalid shape:\n\t{fval.shape = } but {self.shape = }"
        if shape_grid == self.shape:
            return fval

        res = fval.reshape(6, self.edge, dsamp, self.edge, dsamp, *shape_chan)
        return np.mean(res, (2, 4))
    
    def as_image(self, fval: npt.ArrayLike) -> np.ndarray:
        assert fval.shape[:self.ndim] == self.shape
        fval_2d = envmap_unfold(fval)
        alpha = np.expand_dims(self.alpha, tuple(range(2, fval_2d.ndim)))
        shape_bd = list(fval_2d.shape)
        shape_bd[2] = 1
        alpha = np.broadcast_to(alpha, shape_bd)
        return np.concatenate([fval_2d, alpha], 2)
    
    def pad_spherical(self, fval: npt.ArrayLike) -> np.ndarray:
        edge = self.edge
        assert fval.shape[:2] == (3*edge, 4*edge)

        shape_res = (3*edge + 2, 4*edge + 2, *fval.shape[2:])
        fval_res = np.zeros(shape_res)
        fval_res[1:-1, 1:-1] = fval

        # Up and Down
        fval_res[0, edge+1:2*edge+1] = fval[edge, 3*edge:4*edge][::-1]
        fval_res[-1, edge+1:2*edge+1] = fval[2*edge-1, 3*edge:4*edge][::-1]

        # Left and Right
        fval_res[edge+1:2*edge+1, 0] = fval[edge:2*edge, -1]
        fval_res[edge+1:2*edge+1, -1] = fval[edge:2*edge, 0]

        # Inner - left
        fval_res[edge, :edge] = fval_res[:edge, edge+1]
        fval_res[:edge, edge] = fval_res[edge+1, :edge]

        fval_res[2*edge+1, :edge] = fval_res[2*edge+2:, edge+1][::-1]
        fval_res[2*edge+2:, edge] = fval_res[2*edge, :edge][::-1]

        # Inner - middle-right
        fval_res[edge, 2*edge+2:3*edge+1] = fval_res[1:edge, 2*edge][::-1]
        fval_res[1:edge, 2*edge+1] = fval_res[edge+1, 2*edge+2:3*edge+1]

        fval_res[2*edge+1, 2*edge+2:3*edge+1] = fval_res[2*edge+2:-1, 2*edge]
        fval_res[2*edge+2:-1, 2*edge+1] = fval_res[2*edge, 2*edge+2:3*edge+1]

        # Inner - rightmost
        fval_res[edge, 3*edge+1:-1]     = fval_res[1, edge+1:2*edge+1][::-1]
        fval_res[2*edge+1, 3*edge+1:-1] = fval_res[-2, edge+1:2*edge+1][::-1]

        # Cornels
        I_cornel = np.array([0, edge, 2*edge+1, -1])

        cornel_inner = np.array([False, True, True, False])
        cornel_in_4x4 = cornel_inner[:, None] | cornel_inner[None, :] # [4, 4]

        II_cornel = np.array(np.broadcast_arrays(I_cornel[:, None], I_cornel[None, :]))[:, cornel_in_4x4]
        assert II_cornel.shape == (2, 12) # h-and w-indices for the 12 cornel pixels.

        I_adjac = np.array([1, edge+1, 2*edge, -2])
        """
        [NOTE]
        ```python
        fval_res[I_adjac[:, None], I_cornel[None, :]][cornel_in_4x4] = ...
        ```
        cannot change `fval_res`'s elements, 
        since `fval_res[I_adjac[:, None], I_cornel[None, :]]` returns a copied array.
        """
        # [3*edge, 4*edge, *c] -> [12, *c]
        fval_res[*II_cornel] = (
            fval_res[I_adjac[:, None], I_cornel[None, :]][cornel_in_4x4] +
            fval_res[I_cornel[:, None], I_adjac[None, :]][cornel_in_4x4]
        ) / 2

        return fval_res

    def eval_texture(self, fval: npt.ArrayLike, *indices: npt.ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        
        idx_h, idx_w = indices
        mask_assert = (idx_h < 0) | (idx_h > 3*self.edge) | (idx_w < 0) | (idx_w > 4*self.edge)
        if mask_assert.any():
            wh = np.where(mask_assert)
            i_err = [I[0] for I in wh]
            # [TODO] Inaccurate error message below
            raise ValueError(f"The first argument must be in the closed interval [0, {self.edge=}], but there is an invalid element.\n"
                             f"e.g. idx_h{i_err} = {idx_h[*i_err]}")
        
        # return indexing_frac(fval, idx_f, idx_h-0.5, idx_w-0.5, clip=True)
        if pad_spherical:
            return indexing_frac(self.pad_spherical(fval), idx_h+0.5, idx_w+0.5, clip=True)
        else:
            # Do not interpolate with dummy pixels outside of the cross
            idx_h, idx_w = idx_h.copy(), idx_w.copy()

            mask_diag = idx_h > idx_w
            mask_andi = idx_h > 3*self.edge - idx_w
            adjust_h = np.logical_xor(mask_andi, mask_diag)
            adjust_w = ~adjust_h

            idx_min, idx_max = self.edge+0.5, 2*self.edge-0.5
            idx_w[adjust_w] = np.clip(idx_w[adjust_w], idx_min, idx_max)
            idx_h[adjust_h] = np.clip(idx_h[adjust_h], idx_min, idx_max)

            idx_h -= 0.5
            idx_w -= 0.5
            return indexing_frac(fval, idx_h, idx_w, clip=True)

    def vec2texture(self, fval: npt.ArrayLike, vec: npt.ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        fval = envmap_unfold(fval)
        return self.eval_texture(fval, *self.vec2idx(vec), pad_spherical=pad_spherical)
    
    def vec2idx(self, vec: npt.ArrayLike) -> np.ndarray:
        """
        Paramaeters
        -----------
        vec: array_like[*, 3]
            assumed to be normalized

        Returns
        -------
        idx_f: np.ndarray[*, int]
        idx_h: np.ndarray[*, float]
            discretization will be done by flooring.
        idx_w: np.ndarray[*, float]
            discretization will be done by flooring.
        """
        x, y, z = npunstack(vec)
        xy_max = np.maximum(np.abs(x), np.abs(y))

        mask1 = z >= xy_max  # Ray propagates from ground to the sky, `idx_f == 5`
        mask2 = z <= -xy_max

        def get_persp_idx(x_cam, y_cam, z_cam
                         ) -> Tuple[np.ndarray, np.ndarray]:
            x_img = x_cam / z_cam # closed interval [-1, 1]
            y_img = y_cam / z_cam # closed interval [-1, 1]
            x_img -= 1
            y_img += 1
            edge_half = self.edge / 2
            x_img *= -edge_half
            y_img *= edge_half
            return y_img, x_img

        # idx_f = np.empty_like(mask1, dtype=int)
        idx_h = np.empty_like(mask1, dtype=float)
        idx_w = np.empty_like(mask1, dtype=float)
        # ========== `idx_f == 5` or `0` ==========
        # idx_f[mask1] = 5
        idx_h[mask1], idx_w[mask1] = get_persp_idx(x[mask1], y[mask1], z[mask1])
        idx_h[mask1] += 2 * self.edge
        idx_w[mask1] += self.edge

        # idx_f[mask2] = 0
        idx_h[mask2], idx_w[mask2] = get_persp_idx(x[mask2], -y[mask2], -z[mask2])
        idx_w[mask2] += self.edge

        # ========== `idx_f == 1` to `4` ==========
        mask_mid = ~(mask1 | mask2)
        
        mask_curr = (y <= x) & (-y < x)
        mask = mask_mid & mask_curr
        mask_mid &= ~mask_curr
        # idx_f[mask] = 1
        idx_h[mask], idx_w[mask] = get_persp_idx(y[mask], z[mask], x[mask])
        idx_h[mask] += self.edge

        mask_curr = (y <= -x) & (y < x)
        mask = mask_mid & mask_curr
        mask_mid &= ~mask_curr
        # idx_f[mask] = 2
        idx_h[mask], idx_w[mask] = get_persp_idx(x[mask], z[mask], -y[mask])
        idx_h[mask] += self.edge
        idx_w[mask] += self.edge

        mask_curr = (x <= y) & (x < -y)
        mask = mask_mid & mask_curr
        mask_mid &= ~mask_curr
        # idx_f[mask] = 3
        idx_h[mask], idx_w[mask] = get_persp_idx(-y[mask], z[mask], -x[mask])
        idx_h[mask] += self.edge
        idx_w[mask] += 2*self.edge

        mask = mask_mid
        # idx_f[mask] = 4
        idx_h[mask], idx_w[mask] = get_persp_idx(-x[mask], z[mask], y[mask])
        idx_h[mask] += self.edge
        idx_w[mask] += 3*self.edge
        
        # assert idx_f.min() >= 0 and idx_f.max() < 6
        assert np.minimum(idx_h.min(), idx_w.min()) >= 0
        # assert np.maximum(idx_h.max(), idx_w.max()) <= self.edge
        assert idx_h.max() <= 3*self.edge
        assert idx_w.max() <= 4*self.edge
        # return idx_f, idx_h, idx_w
        return idx_h, idx_w
    
    def standardFrameField(self) -> SphereFrameField:
        return self.CubemapFrameField()
    
class SphereGridFibonacci(SphereGrid):
    __obj_cache = {}

    def __new__(cls, n_samples: int, *args, **kargs):
        if n_samples in cls.__obj_cache:
            return cls.__obj_cache[n_samples]
        else:
            obj = super().__new__(cls)
            return obj

    def __init__(self, n_samples: int):
        if n_samples in self.__obj_cache:
            assert self is self.__obj_cache[n_samples]
            return
        else:
            self.__obj_cache[n_samples] = self
        
        theta, phi = fibonacci_sphere(n_samples, out_type='sph')
        super().__init__(DomType.UNI, AngType.RAD, theta, phi)
        self.n_samples = n_samples
    
    @classmethod
    def clear_cache(cls):
        cls.__obj_cache.clear()


def cat_adaptive(param_list: List):
    typ = consistent_type(param_list)
    
    if typ == type(None):
        return None
    elif typ == np.ndarray:
        return np.stack(param_list)
    elif typ == SphereGrid:
        return SphereGrid_cat(param_list)
    else:
        raise TypeError(f"Invalid type {typ}.")


def SphereGrid_cat(SGrids: List) -> SphereGrid:
    for i,SGrid in enumerate(SGrids):
        if i == 0:
            dom_type = SGrid.dom_type
            ang_type = SGrid.ang_type
            params_list = [SGrid.grid_list]
        else:
            assert dom_type == SGrid.dom_type, "Domain types of arguments must be same."
            params_curr = SGrid.grid_list
            params_curr = angle_convert(SGrid.ang_type, ang_type, *params_curr)
            params_list.append(params_curr)
    ## params_list[idx_array][idx_param], idx_param = THETA|PHI, ...
    
    params_res = [np.stack(param_list) for param_list in zip(*params_list)]
    return SphereGrid(dom_type, ang_type, *params_res)

class SphereFrameField:
    '''
    Attributes
    ----------
    SphGrid: SphereGrid
    shape:   Tuple == SphGrid.shape =: *
    Fi:      array_like[*,3,3]
    Fo:      array_like[*,3,3]

    
    Notes
    -----
    Q. Why isn't it a subclass of `SphereGrid`?:
    A. Determining two sets of floating-point numbers is known as not simple. 
    Current implementation enable comparing sphere grids of moving frames by reference, i.e. 
    `smf1.SphGrid is smf2.SphGrid`
    '''
    def __init__(self,
                 SphGrid:   SphereGrid, # SphGrid.params[i].shape: *
                 Fi:        npt.ArrayLike,  # *x3x3
                 Fo:        Optional[npt.ArrayLike] = None,  # *x3x3
                 *,
                 allow_nan: Optional[bool] = False,
                 quick:     Optional[bool] = False,
                 quiet:     Optional[bool] = True):
        #* F is a frame, linear map (local coord. vec.) -> (geom. vec. == world coord. vec.)
        assert isinstance(SphGrid, SphereGrid), f"SphGrid should be an instance of SphereGrid, but currently: {type(SphGrid)}"
        self.SphGrid: SphereGrid = SphGrid
        self.shape: Tuple = SphGrid.shape
        self.size: int = SphGrid.size
        self.ndim: int = SphGrid.ndim

        param0 = np.expand_dims(SphGrid.grid_list[0], axis=(-1,-2))
        if Fo is None:
            assert SphGrid.dom_type == DomType.UNI
            _param0, Fi = np.broadcast_arrays(param0, Fi)
        else:
            assert SphGrid.dom_type != DomType.UNI
            _param0, Fi, Fo = np.broadcast_arrays(param0, Fi, Fo)
        assert param0.shape[:-2] == _param0.shape[:-2], f"Broadcasing a grid parameter (currently {param0.shape}) and F(s) should not change the shape of the grid param, but it changed to {_param0.shape}."
        
        if Fo is None:
            self.F: np.ndarray = Fi

            if not quick:
                assert_frame(Fi, name="F", allow_nan=allow_nan, quiet=quiet)
            
                #* Direction assertion
                err3 = np.linalg.norm(SphGrid.vec - self.z, axis=-1)
                assert_error_bound(err3, name="Direction error of z-axis of the frame",
                                   allow_nan=allow_nan, eps=2.0e-7, quiet=quiet)
                # NOTE Empirical error bound 2.0e-7 was obtained under testing `MuellerField.from_SB20()`
        else:
            self.Fi: np.ndarray = Fi
            self.Fo: np.ndarray = Fo
            
            if not quick:
                assert_frame(Fi, name="Fi", allow_nan=allow_nan, quiet=quiet)
                assert_frame(Fo, name="Fo", allow_nan=allow_nan, quiet=quiet)
            
                #* Direction assertion
                _, _, err3 = align_azimuth((SphGrid.veci_s2m, SphGrid.veco), (self.zi, self.zo))
                assert_error_bound(err3, name="Out-of-azimuthal error of z-axes of frames", allow_nan=allow_nan, quiet=quiet)
    
    @classmethod
    def from_equirect(cls, h: int, w: int):
        sphG = SphereGridEquirect(h, w)
        return sphG.PhiThetaFrameField()
    
    @classmethod
    def from_mirrorball(cls, size: int):
        sphG = SphereGridMirrorball(size)
        return sphG.GeodesicFrameField()

    @classmethod
    def from_persp(cls,
                   h: int,
                   w: int,
                   fov_x_deg: float,
                   to_world: npt.ArrayLike = np.eye(3) # Transform
                  ): # s2m SphFF
        sphG = SphereGridPersp(h, w, fov_x_deg, to_world)
        return sphG.PerspectiveFrameField(to_world[:, 1])
    
    @classmethod
    def from_cube(cls, edge: int):
        sphG = SphereGridCube(edge)
        return sphG.CubemapFrameField()

    @classmethod
    def from_frames(cls,
                    Fi:        npt.ArrayLike,        # [*,3,3]
                    Fo:        Optional[npt.ArrayLike] = None, # [*,3,3]
                    allow_nan: bool = False,
                    quiet:     bool = True
                   ) ->        SphereFrameField:
        '''
        Generate `SphereFrameField` instance from frames.
        Parameters
        ----------
        Fi:        array_like[*,3,3]
        Fo:        array_like[*,3,3], optional
        allow_nan: bool, optional
        quiet:     bool, optional
        
        Return
        ------
        SphereFrameField
        '''
        theta_i, phi_i = vec2sph(Fi[...,2])
        param_list = [theta_i, phi_i]
        if Fo is None:
            dom_type = DomType.UNI
        else:
            dom_type = DomType.BI
            theta_o, phi_o = vec2sph(Fo[...,2])
            param_list += [theta_o, phi_o]
        sgrid = SphereGrid(dom_type, AngType.RAD, *param_list)
        return cls(sgrid, Fi, Fo, allow_nan=allow_nan, quiet=quiet)

    @classmethod
    def from_delta(cls,
                   Fi:        npt.ArrayLike,
                   Fo:        Optional[npt.ArrayLike] = None,
                   dom_type:  Optional[Literal[DomType.ISOBI, DomType.BI]] = None, 
                  ) ->        SphereFrameField:
        '''
        Generate `SphereFrameField` with a single (pair of) local frame.
        
        Parameters
        ----------
        Fi:        array_like[3,3]
        Fo:        array_like[3,3], optional
        dom_type: DomType.ISOBI or DomType.BI
            Not need to be specified as `dom_type == DomType.UNI`
            since it can be done automatically whenever ``Fo`` is not given.
        
        Return
        ------
        SphereFrameField

        See Also
        --------
        SphereGrid.from_delta
        ScalarField.from_delta
        StokesField.from_delta
        MuellerField.from_delta
        '''
        Fi = np.asarray(Fi).squeeze()
        assert Fi.shape == (3, 3), f"Invalid shape: {Fi.shape = }"
        
        if Fo is None:
            assert dom_type is None, f"Invalid arguments: {type(Fo) = }, {dom_type = }"
            dom_type = DomType.UNI
            
            param_list = [*vec2sph(Fi[:, 2], 0)]
        else:
            dom_type = DomType(dom_type)
            assert dom_type in [DomType.ISOBI, DomType.BI], f"Invalid {dom_type = }"
            Fo = np.asarray(Fo).squeeze()
            assert Fo.shape == (3, 3), f"Invalid shape: {Fo.shape = }"

            if dom_type == DomType.ISOBI:
                param_list = vec2rus(-Fi[:, 2], Fo[:, 2])[:3]
            else:
                raise NotImplementedError()
        sphG = SphereGrid.from_delta(dom_type, AngType.RAD, *param_list)
        return SphereFrameField(sphG, Fi, Fo)

    def __repr__(self):
        result = "SphereFrameField[\n"
        result += f"  dom_type = {repr(self.SphGrid.dom_type)},\n"
        result += f"  shape = [{str(self.shape)[1:-1]}],\n"
        result += "]"
        return result
    
    def iter_partition(self, n: int) -> Iterator[SphereFrameField]:
        assert isinstance(n, int)
        assert n > 0
        # d = math.ceil(self.size / n)
        # gen_sphG = self.SphGrid.iter_partition(n)

        if self.dom_type == DomType.UNI:
            F_1d = self.F.view().reshape(-1, 3, 3)
            # for i in range(n):
            #     yield SphereFrameField(next(gen_sphG), F_1d[i*d : (i+1)*d], quick=True)
            for sphG_slice in self.SphGrid.iter_partition(n):
                yield SphereFrameField(sphG_slice, F_1d[sphG_slice.slice], quick=True)
    
    def apply_rotation(self, rotation: RotationLike):
        SphGrid_f = self.SphGrid.apply_rotation(rotation)
        if self.SphGrid.dom_type == DomType.UNI:
            rotation = rotation2quat(rotation).to_rotation_matrix
            F_f = rotation @ self.F
            SphFF_f = SphereFrameField(SphGrid_f, F_f)
        else:
            raise NotImplementedError()
        return SphFF_f

    @property
    def dom_type(self):
        return self.SphGrid.dom_type

    #* *x3 geometric vector of each local frame axes
    @property
    def x(self):
        assert self.dom_type == DomType.UNI
        return self.F[...,:,0]
    @property
    def y(self):
        assert self.dom_type == DomType.UNI
        return self.F[...,:,1]
    @property
    def z(self):
        assert self.dom_type == DomType.UNI
        return self.F[...,:,2]
    @property
    def xi(self):
        assert self.dom_type in [DomType.ISOBI, DomType.BI]
        return self.Fi[...,:,0]
    @property
    def yi(self):
        assert self.dom_type in [DomType.ISOBI, DomType.BI]
        return self.Fi[...,:,1]
    @property
    def zi(self):
        assert self.dom_type in [DomType.ISOBI, DomType.BI]
        return self.Fi[...,:,2]
    @property
    def xo(self):
        assert self.dom_type in [DomType.ISOBI, DomType.BI]
        return self.Fo[...,:,0]
    @property
    def yo(self):
        assert self.dom_type in [DomType.ISOBI, DomType.BI]
        return self.Fo[...,:,1]
    @property
    def zo(self):
        assert self.dom_type in [DomType.ISOBI, DomType.BI]
        return self.Fo[...,:,2]

    def project_UNI(self) -> Tuple[SphereFrameField, SphereFrameField]:
        assert self.dom_type != DomType.UNI
        sphGi, sphGo = self.SphGrid.project_UNI()
        Fi, Fo = self.Fi, self.Fo
        if self.dom_type == DomType.ISOBI:
            _, R, _ = align_azimuth([self.zi, self.zo],
                                    [self.SphGrid.veci_s2m, self.SphGrid.veco])
            Fi = R @ Fi
            Fo = R @ Fo
        
        sphFFi = SphereFrameField(sphGi, Fi, allow_nan=np.isnan(Fi).any())
        sphFFo = SphereFrameField(sphGo, Fo, allow_nan=np.isnan(Fo).any())
        return sphFFi, sphFFo

    def s2SH_upto(self,          # *g := self.shape
                  level:    int, # =: L
                  sh_type:  SHType = SHType.COMP,
                  rotated:  Optional[npt.ArrayLike] = None,
                 ) ->       np.ndarray[complex]: # [*g,N(L)] | [|*g|,N(L)]
        sh_type = SHType(sh_type)
        if self.dom_type == DomType.UNI:
            return F2s2SH_upto(self.F, level, sh_type, rotated=rotated)
        else:
            raise NotImplementedError()

    def visualize(self,
                  sphere_color: Optional[Tuple[float]] = None, # (0.99, 0.99, 0.99, 1)
                  marker_size:  Optional[float] = 3.0,
                  marker_dsamp: Optional[int]   = 1,
                  arrow_size:   Optional[float] = None, # 0.05
                  arrow_dsamp:  Optional[int]   = None,
                  title:        Optional[str] = None,
                  # Initial states
                  XYZ_visible:  Optional[Literal['x', 'xy', 'xyz']] = 'xyz',
                  help:         Optional[bool]  = None):
        # ---------- Parameters ----------
        if sphere_color is None:
            sphere_color = vputil._vis_options_vispy['sphere_color_light']
        if arrow_size is None:
            arrow_size = vputil._vis_options_vispy['arrow_size']
        if arrow_dsamp is None:
            arrow_dsamp = vputil._vis_options_vispy['arrow_dsamp']
        if help is None:
            help = vputil._vis_options_vispy['help']

        # ---------- Main ----------
        canvas, view, help_buffer = vputil.gen_vispy_canvas()
        axes, event_a = vputil.gen_vispy_axes(view.scene) # Global Axes
        sphere = vispy.scene.visuals.Sphere(radius=0.999999, #0.999999,
                                            color=sphere_color,
                                            parent=view.scene)

        idx_marker = self.SphGrid.dsamp_index_exp(marker_dsamp)
        grid = vispy.scene.visuals.Markers(parent=view.scene)
        grid.set_data(self.SphGrid.vec[idx_marker].reshape(-1, 3),
                      edge_width=0,
                      face_color=(0., 0., 0., 0.8),
                      size=marker_size)
        
        idx_arrow = self.SphGrid.dsamp_index_exp(arrow_dsamp)
        inst_pos = self.z[idx_arrow].reshape(-1, 3)
        inst_tf  = arrow_size * self.F[idx_arrow].reshape(-1, 3, 3)
        
        def gen_instmesh(color, inst_tf):
            return vispy.scene.visuals.InstancedMesh(
                vputil.visArrow.vertices,
                vputil.visArrow.faces,
                color=color,
                instance_positions=inst_pos,
                instance_transforms=inst_tf,
                parent=view.scene
            )
        
        arrowX = gen_instmesh('red', inst_tf @ roty(np.pi/2))
        arrowY = gen_instmesh('green', inst_tf @ rotx(-np.pi/2))
        arrowZ = gen_instmesh('blue', inst_tf)

        XYZ_visible = [['x', 'xy', 'xyz'].index(XYZ_visible.lower())]

        

        def set_XYZ_visible(index: Literal[0, 1, 2]):
            arrowY.visible = (index >= 1)
            arrowZ.visible = (index >= 2)
        set_XYZ_visible(XYZ_visible[0])

        @canvas.events.key_press.connect
        def on_key_press(event):
            match event.key:
                case "a":
                    event_a()
                case "g":
                    grid.visible = not grid.visible
                case "f":
                    XYZ_visible[0] = (XYZ_visible[0] + 1) % 3
                    arrowY.visible = (XYZ_visible[0] >= 1)
                    arrowZ.visible = (XYZ_visible[0] >= 2)

        if help:
            help_buffer.update(vputil.HelptextEnum.A_global_axes,
                               vputil.HelptextEnum.G_sphere_grids,
                               vputil.HelptextEnum.F_frame_field)
        
        if title is not None:
            # plot.vispy_attach_title(canvas, title)
            vputil.vispy_attach_title(view, title)
        return canvas
    
        

def assert_frame(F:         npt.ArrayLike, # *x3x3
                 name:      str = "F",
                 allow_nan: bool = False,
                 quiet:     bool = True
                )        -> None: # For SphereFrameField.__init__
    ## Shape assertion
    assert F.shape[-2:] == (3,3), f"Shape of {name} should end with (3,3), but currently: {F.shape}"
    err = orthogonal_error(F)
    ## Orthogonality assertion
    assert_error_bound(err, name=f"Orthogonality error of {name}", allow_nan=allow_nan, quiet=quiet)

def SphereFrameField_cat(SMFs: List) -> SphereFrameField:
    dom_type = consistent_value([SMF.SphGrid.dom_type for SMF in SMFs])
    if dom_type == DomType.UNI:
        extractors = [lambda SMF:SMF.SphGrid, lambda SMF:SMF.F]
    else:
        extractors = [lambda SMF:SMF.SphGrid, lambda SMF:SMF.Fi, lambda SMF:SMF.Fo]

    ## params_res == [SphGrid, F] or [SphGrid, Fi, Fo]
    params_res = [cat_adaptive([ext(SMF) for SMF in SMFs])
                     for ext in extractors]
    return SphereFrameField(*params_res)

def SphereFrameField_args_from_persp(h: int,
                                     w: int,
                                     fov_x_deg: float,
                                     to_world: Optional[npt.ArrayLike] = np.eye(3), # Transform
                                     pixel_center: Optional[bool] = True
                                    ): # s2m SphFF
    '''
    Mitsuba 3's perspecctive frame field.
    source: https://github.com/mitsuba-renderer/mitsuba3/blob/master/src/integrators/stokes.cpp#L104

    Parameters
    ----------
    h, w: int
        Height and width for image resolution
    fov_x_deg: float
        Field-of-view along image width, in degree units.
    to_world: array_like[3, 3]
        Camera-to-world matrix for the came pose. It follows +Y-up -Z-forward convention same as OpenGL and Blender.

        .. code-block:: text

              ^ y
              | (xy image plane)
              o -- > x
             /
            z
    '''
    tanx_half = np.tan(fov_x_deg/2*np.pi/180)
    # tany_half = tanx_half * h/w
    if pixel_center:
        pix_size = tanx_half*2/w
    else:
        pix_size = tanx_half*2/(w-1)

    pplane_x = (np.arange(w).reshape(1,-1) - (w-1)/2)*pix_size
    pplane_y = (np.arange(h-1,-1,-1).reshape(-1,1) - (h-1)/2)*pix_size
    pplane_z = np.full((h,w), -1) # projective plane
    pplane_x, pplane_y, pplane_z = np.broadcast_arrays(pplane_x, pplane_y, pplane_z)
    pplane = np.stack([pplane_x, pplane_y, pplane_z], axis=-1)
    pplane = normalize(pplane)
    pplane = matmul_vec1d(to_world, pplane)
    
    local_y = to_world @ unit_y # `== R_tf[...,:,1]`
    ## NOTE source-to-material incident radiance
    Fx = normalize(np.cross(local_y, -pplane))
    Fy = normalize(np.cross(-pplane, Fx))
    F = np.stack([Fx, Fy, -pplane], -1)

    theta, phi = vec2sph(-pplane)
    return theta, phi, F
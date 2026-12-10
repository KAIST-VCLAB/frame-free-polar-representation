from __future__ import annotations
from time import time
from typing import Optional, Sequence, Callable
import math
from tqdm import tqdm
import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import LinearNDInterpolator

import vispy
import vispy.scene
import vispy.geometry

from ..numeric import *
from ..sphere import *
from ..SH import *
from ..image import *
from polarsh import SHVec, SHConv, SHConv_MIX
from polarsh import vputil
from .Grid import *

class ScalarField:
    def __init__(self,
                 sphG: SphereGrid, # sphG.shape: *g
                 fval: ArrayLike,  # [*g,*c] values of the scalar field 
                ):
        self.SphGrid = sphG
        assert self.SphGrid.dom_type == DomType.UNI
        self.shape_grid = self.SphGrid.shape
        self.axes_grid = tuple(range(len(self.shape_grid)))
        assert fval.shape[:len(self.shape_grid)] == self.shape_grid, f"The front part of fval.shape ({fval.shape}) should be equal to self.shape_grid ({self.shape_grid})"
        self.shape_chan = fval.shape[len(self.shape_grid):]
        self.axes_chan = tuple(range(len(self.shape_grid), fval.ndim))
        self.ndim_grid = len(self.shape_grid)
        self.ndim_chan = len(self.shape_chan)

        self.fval = fval
    
    @classmethod
    def from_image(cls,
                   filename:  Union[str, Path], # exr file
                   fov_x_deg: float,
                   to_world:  ArrayLike = np.eye(3)
                  )        -> ScalarField:
        filename = str(filename)
        img = imread(filename)
        h,w,c = img.shape
        sphG = SphereGridPersp(h, w, fov_x_deg, to_world)
        return cls(sphG, img)

    @classmethod
    def from_cubeimage(cls,
                       filename: Union[str, Path] # exr file
                      )       -> ScalarField:
        filename = str(filename)
        img = imread(filename)
        h,w,c = img.shape
        edge = cubemap_hw2edge(h, w)
        sphG = SphereGridCube(edge)
        return cls(sphG, envmap_stack(img))
    
    @classmethod
    def from_equirectimage(cls,
                           filename: Union[str, Path] # exr file
                          )       -> ScalarField:
        filename = str(filename)
        img = imread(filename)
        h,w,c = img.shape
        sphG = SphereGridEquirect(h, w)
        return cls(sphG, img)

    @classmethod
    def from_delta(cls,
                   vec:  ArrayLike,
                   fval: float
                  ) ->   ScalarField:
        vec = np.asarray(vec).squeeze()
        assert vec.shape == (3,), f"Invalid shape: {vec.shape = }"
        sphG = SphereGrid.from_delta(DomType.UNI, AngType.RAD,
                                     *vec2sph(vec, AngType.RAD))
        return cls(sphG, fval)

    @classmethod
    def from_SH_upto(cls,
                     level:   int,
                     sphG:    Union[SphereGrid, SphereFrameField],
                     sh_type: SHType,
                     rotated: Optional[ArrayLike] = None
                    ) ->      ScalarField:
        """
        Construct ScalarField for spin-2 SH basis functions ($\overset{\leftrightarrow}{Y}_{lm1}$)
        where each (l,m)-index is considered as a channel of the ScalarField instance.
        """
        if isinstance(sphG, SphereFrameField):
            sphG = sphG.SphGrid
        assert isinstance(sphG, SphereGrid), f"`sphG` should be an instance of `SphereGrid` or `SphereFrameField`, but {type(sphG)=} is given."
        assert sphG.dom_type == DomType.UNI, f"Invalid domain type of `SphereGrid`: {sphG.dom_type=}"

        fval = sphG.SH_upto(level, sh_type, rotated=rotated)
        return cls(sphG, fval)
    
    @classmethod
    def from_SHCoeff(cls,
                     shv:      SHVec,
                     sphG:     Union[SphereGrid, SphereFrameField],
                     *,
                     out_fval: Optional[np.ndarray] = None,
                     quiet:    Optional[bool] = True,
                    ) ->    ScalarField:
        if not quiet:
            t = time()
            print("\n## [Function start] ScalarField.from_SHcoeff")
        assert shv.cod_type == CodType.SCALAR
        if isinstance(sphG, SphereFrameField):
            sphG = sphG.SphGrid
        assert isinstance(sphG, SphereGrid)
        assert sphG.dom_type == DomType.UNI
        ## Assert SHcoeff[...,1:3] is virtually real

        ## Deal with sh_type
        if shv.sh_type == SHType.COMP: dtype = np.complex128
        else:                          dtype = np.float64
        
        n_grid = math.prod(sphG.shape) # NOTE np.int is weaker to overflow
        shape_chan = shv.coeff.shape[:-1]
        shape_res = sphG.shape + shape_chan
        if out_fval is None:
            fval = np.empty(sphG.shape + shape_chan, dtype = dtype)
        else:
            assert out_fval.shape == shape_res, f"{out_fval.shape = } and {shape_res = } must be equal."
            assert common_dtype(dtype, out_fval.dtype) == out_fval.dtype
            fval = out_fval
        fval_short = fval.reshape(n_grid, *shape_chan)
        
        full_memory = n_grid * shv.N * 16
        n_pass = math.ceil(full_memory / MEMORY_PER_PASS)
        itr = sphG.iter_partition(n_pass)
        if not quiet and n_pass > 1:
            itr = tqdm(itr, total=n_pass, desc="Separate passes due to memory")
        
        for sphG_slice in itr:
            ## SHgrid[Ng', N(L)]
            ## SHcoeff[*c, N(L)]
            
            SHgrid = sphG_slice.SH_upto(shv.level, shv.sh_type)
            
            # temp[Ng', *c]
            temp = np.tensordot(SHgrid, shv.coeff, axes = (-1, -1))
            del SHgrid
            fval_short[sphG_slice.slice, ...] = temp
            del temp
        
        scalF = cls(sphG, fval)
        if not quiet:
            print(f"## [Function end] time: {time()-t} seconds.")
        return scalF
    
    @classmethod
    def zeros_like(cls,
                   scalF: ScalarField
                  ) ->    ScalarField:
        return cls(scalF.SphGrid, np.zeros_like(scalF.fval))
    
    def __repr__(self):
        def str2(tup: tuple) -> str:
            return str(tup)[1:-1]
        
        result = "ScalarField[\n"
        result += f"  dom_type = {repr(self.SphGrid.dom_type)},\n"
        result += f"  fval.shape = [g:{str2(self.shape_grid)} | c:{str2(self.shape_chan)}],\n"
        result += "]"
        return result
    
    def __add__(self, scalF: ScalarField) -> ScalarField:
        """
        TODO: Broadcasting for `shape_chan`'s??
        """
        assert isinstance(scalF, ScalarField), f"Invalid argument type: {type(scalF) = }"
        assert self.SphGrid is scalF.SphGrid, f"`SphGrid` attributes of `self` and `scalF` must be identical," + \
                                              f" but {self.SphGrid=} and {scalF.SphGrid=} are given."
        return ScalarField(self.SphGrid, self.fval + scalF.fval)
    def __sub__(self, scalF: ScalarField) -> ScalarField:
        """
        TODO: Broadcasting for `shape_chan`'s??
        """
        assert isinstance(scalF, ScalarField), f"Invalid argument type: {type(scalF) = }"
        assert self.SphGrid is scalF.SphGrid, f"`SphGrid` attributes of `self` and `scalF` must be identical," + \
                                              f" but {self.SphGrid=} and {scalF.SphGrid=} are given."
        return ScalarField(self.SphGrid, self.fval - scalF.fval)
    def __mul__(self, x: Union[float, ScalarField]) -> ScalarField:
        if isinstance(x, ScalarField):
            assert self.SphGrid is x.SphGrid, f"`SphGrid` attributes of `self` and `x` must be identical," + \
                                              f" but {self.SphGrid=} and {x.SphGrid=} are given."
            return ScalarField(self.SphGrid, self.fval * x.fval)
        else:
            assert np.isscalar(x)
            assert np.isrealobj(x)
            return ScalarField(self.SphGrid, self.fval * x)
    def __div__(self, x: Union[float, ScalarField]) -> ScalarField:
        if isinstance(x, ScalarField):
            assert self.SphGrid is x.SphGrid, f"`SphGrid` attributes of `self` and `x` must be identical," + \
                                              f" but {self.SphGrid=} and {x.SphGrid=} are given."
            return ScalarField(self.SphGrid, self.fval / x.fval)
        else:
            assert np.isscalar(x)
            assert np.isrealobj(x)
            return ScalarField(self.SphGrid, self.fval / x)
    def __iadd__(self, scalF: ScalarField) -> ScalarField:
        assert isinstance(scalF, ScalarField), f"Invalid argument type: {type(scalF) = }"
        assert self.SphGrid is scalF.SphGrid, f"`SphGrid` attributes of `self` and `scalF` must be identical," + \
                                              f" but {self.SphGrid=} and {scalF.SphGrid=} are given."
        self.fval += scalF.fval
        return self
    def __isub__(self, scalF: ScalarField) -> ScalarField:
        assert isinstance(scalF, ScalarField), f"Invalid argument type: {type(scalF) = }"
        assert self.SphGrid is scalF.SphGrid, f"`SphGrid` attributes of `self` and `scalF` must be identical," + \
                                              f" but {self.SphGrid=} and {scalF.SphGrid=} are given."
        self.fval -= scalF.fval
        return self
    def conj(self) -> ScalarField:
        return ScalarField(self.SphGrid, self.fval.conj())
    
    def allclose(self, scalF: ScalarField, rtol: Optional[float]=1e-05, atol: Optional[float]=1e-08) -> bool:
        if not isinstance(scalF, ScalarField):
            raise TypeError(f"Invalid type: {type(ScalarField)=}. The type must be `ScalarField`.")
        if not self.SphGrid is scalF.SphGrid:
            raise ValueError(f"`.SphGrid: SphereGrid` attributes of two operands must be the identical instance.")
        return np.allclose(self.fval, scalF.fval, rtol=rtol, atol=atol)
    
    @property
    def chan(self) -> _ScalarField_channel_indexer:
        return _ScalarField_channel_indexer(self)

    def eval_at(self, vec: ArrayLike, pad_spherical: Optional[bool] = False) -> np.ndarray:
        """
        Parameters
        ----------
        vec: array_like[*, 3]
            Unit vectors for ray directions
        pad_spherical: bool, default: False
            Flag whether spherical padding will be activated.
        
        Return
        ------
        np.ndarray[*, self.shape_chan]

        Notes
        -----
        Currently interpolation is done in the parameter space of each subclass of `SphereGrid`.


        This method internally call several another methods in `psh.SphereGrid` and `psh.ScalarField`.

        ```
        sphG = scalF

        scalF.eval_at(vec)
        == sphG.vec2texture(scalF.fval, vec)
        == sphG.eval_texture(scalF.fval, *sphG.vec2idx())
        ```
        """
        return self.SphGrid.vec2texture(self.fval, vec, pad_spherical=pad_spherical)
    
    @property
    def image(self) -> np.ndarray:
        return self.SphGrid.as_image(self.fval)
    
    def save_image(self, filename: Union[str,Path]): # filename must contain one '%d'
        filename = str(filename)
        imwrite(filename, self.image)
    
    def fval_weighted(self):
        return self.fval * np.expand_dims(self.SphGrid.weight(), self.axes_chan)


    def multiply_grid(self, mat: ArrayLike) -> ScalarField:
        mat = np.asarray(mat)
        return ScalarField(self.SphGrid, self.fval * np.expand_dims(mat, self.axes_chan ))
    def multiply_chan(self, mat: ArrayLike) -> ScalarField:
        mat = np.asarray(mat)
        return ScalarField(self.SphGrid, self.fval * mat)

    def apply_rotation(self, rotation: RotationLike) -> ScalarField:
        SphGrid_f = self.SphGrid.apply_rotation(rotation)
        return ScalarField(SphGrid_f, self.fval)
    
    
    def inner(self,                 # *g, *c1 := self.shape_grid, self.shape_chan
              scalF:   ScalarField, # *g, *c2 := scalF.shape_grid, scalF.shape_chan
              chan_tdot: Optional[bool] = False, # False | True
             )        -> ArrayLike: # [*c1|*c2, p] | [*c1, *c2, p]
        '''
        Compute the inner product <self, scalF> as scalar fields on S^2.
        
        params:
            self.fval[*g, *c1]:  ArrayLike
            scalF.fval[*g, *c2]: ArrayLike
            chan_tdot:           bool
        return:
            INNER[*c]: ArrayLike,
        
        where *c == `np.broadcast_shape(*c1, *c2)` if `chan_tdot` == False
                 == `*c1 + *c2`                    if      "      == True
        '''
        assert self.SphGrid is scalF.SphGrid

        if chan_tdot:
            # INNER[*c1, *c2]
            return np.tensordot(self.fval_weighted().conj(), scalF.fval, axes=(self.axes_grid, self.axes_grid))
        else:
            # INNER[*c1|*c2]    (broadcast `*c1` and `*c2`)
            prebc = prebc_chan(self.fval.shape, scalF.fval.shape,
                           len(self.shape_grid), chan_tdot)
            _, ax_exp_self, ax_exp_arg, _ = prebc

            fval_selfw = np.expand_dims(self.fval_weighted(), ax_exp_self)
            fval_arg = np.expand_dims(scalF.fval, ax_exp_arg)
            return np.sum(fval_selfw.conj() * fval_arg, axis=self.axes_grid)


    def integral(self) -> Union[np.float64, np.complex128]:
        return np.sum(self.fval_weighted(), self.axes_grid)


    def __color_for_plot(self,
                         chan_id: Optional[Union[int, Sequence[int]]] = None,
                         scale: Optional[float] = 1.0,
                         gamma: Optional[float] = None,
                         cmap:  Optional[Union[str, vputil.Colormap, Callable]] = vputil._vis_options['cmap']
                        ) ->      np.ndarray:
        color_cfg = dict(scale=scale, cmap=cmap)
        if gamma is not None:
            color_cfg['gamma'] = gamma
        gamma_for_rgb = 1/2.2 if gamma is None else gamma

        if chan_id is None:
            if self.shape_chan == (3,):
                return np.clip(self.fval[..., :], 0, 1)**gamma_for_rgb
            elif np.prod(self.shape_chan) == 1:
                return vputil.apply_colormap_sgn(self.fval, axis=None, **color_cfg)
            else:
                raise ValueError(f"Only supports channel shape (), (1,), and (3,) for `ScalarField` instance, but {self.shape_chan} given.")
            
        
        elif isinstance(chan_id, int) or (hasattr(chan_id, 'shape') and chan_id.shape == ()):
            return vputil.apply_colormap_sgn(self.fval[..., chan_id], axis=None, **color_cfg)
        
        elif hasattr(chan_id, "__len__"):
            if len(chan_id) == 2:
                return vputil.apply_colormap2d(self.fval[..., chan_id], **color_cfg)
            elif len(chan_id) == 3:
                return np.clip(self.fval[..., chan_id], 0, 1)**gamma_for_rgb
            else:
                raise ValueError(f"`chan_id` must be an integer or a tuple of two or three integers, but ({type(chan_id)}) {chan_id=} given.")
        else:
            raise ValueError(f"`chan_id` must be an integer or a tuple of two or three integers, but ({type(chan_id)}) {chan_id=} given.")
    
    def gen_vispy_objs(self,
                       parent,
                       chan_id:      Optional[Union[int, Sequence[int]]] = None,
                       marker_size:  Optional[float] = 5.0,
                       marker_dsamp: Optional[int] = 1,
                       scale:        Optional[float] = 1.0,
                       gamma:        Optional[float] = None,
                       cmap:         Optional[Union[str, vputil.Colormap, Callable]] = vputil._vis_options['cmap']):
        # -------------------- Base sphere --------------------
        sphere = vispy.scene.visuals.Sphere(radius=0.99,
                                            color=(0.99, 0.99, 0.99, 1.0),
                                            parent=parent)
        
        # -------------------- Colored markers --------------------
        color = self.__color_for_plot(chan_id, scale, gamma, cmap)

        idx_exp = self.SphGrid.dsamp_index_exp(marker_dsamp)
        grid = vispy.scene.visuals.Markers(parent=parent)

        if color.shape[-1] == 3:
            alpha = np.broadcast_to(0.8, self.shape_grid)[idx_exp].reshape(-1, 1)
            color_texture = np.concatenate([color[idx_exp].reshape(-1, 3), alpha],
                                           -1)
        elif color.shape[-1] == 4:
            color_texture = color[idx_exp].reshape(-1, 4)
        else:
            raise ValueError(f"Invalid shape: {color.shape = }. The last axis must be 3 or 4.")
        np.clip(color_texture, 0, 1, out=color_texture)
        
        grid.set_data(self.SphGrid.vec[idx_exp].reshape(-1, 3),
                      edge_width=0,
                      face_color=color_texture,
                      size=marker_size)
        
        # -------------------- (Textured) meshes --------------------
        flag_texture = bool(self.SphGrid.VisObj_list)
        sphere.visible = not flag_texture
        grid.visible = not flag_texture

        if flag_texture:
            meshes = []
            visobj_list = self.SphGrid.VisObj_list
            for i, visobj in enumerate(visobj_list):
                mesh = vispy.scene.visuals.Mesh(visobj.vertices,
                                                visobj.faces,
                                                color='white' if i==0 else (0.99, 0.99, 0.99, 1),
                                                parent=parent)
                meshes.append(mesh)
                mesh.set_gl_state(preset='opaque')
            
            edge_perhaps = self.shape_grid[1]
            if self.shape_grid == (6, edge_perhaps, edge_perhaps): # isinstance(self.SphGrid, SphereGridCube), generalized for rotated
                img = envmap_unfold(color)
            else:
                img = color
            img = img.astype(np.float32)
            texture = vispy.visuals.filters.TextureFilter(img, visobj_list[0].texcoords)
            meshes[0].attach(texture)

        # -------------------- Keyboard event --------------------
        if flag_texture:
            def func_toggle_mode():
                sphere.visible = not sphere.visible
                grid.visible = not grid.visible
                for mesh in meshes:
                    mesh.visible = not mesh.visible
        else:
            func_toggle_mode = None
        
        # -------------------- End --------------------
        if not flag_texture:
            return sphere, grid, func_toggle_mode
        else:
            return sphere, grid, meshes, func_toggle_mode

    def visualize(self,
                  chan_id:      Optional[Union[int, Sequence[int]]] = None,
                  marker_size:  Optional[float] = 5.0,
                  marker_dsamp: Optional[int] = 1,
                  scale:        Optional[float] = 1.0,
                  gamma:        Optional[float] = None,
                  cmap:         Optional[Union[str, vputil.Colormap, Callable]] = vputil._vis_options['cmap'],
                  title:        Optional[str] = None,
                  help:         Optional[bool] = None):
        canvas, view, help_buffer = vputil.gen_vispy_canvas()
        axes, event_a = vputil.gen_vispy_axes(view.scene)
        sphere, grid, *wrap_meshes, event_v = self.gen_vispy_objs(view.scene,
                                                            marker_size=marker_size,
                                                            marker_dsamp=marker_dsamp,
                                                            chan_id=chan_id,
                                                            scale=scale,
                                                            gamma=gamma,
                                                            cmap=cmap)

        @canvas.events.key_press.connect
        def on_key_press(event):
            if event.key == "a":
                event_a()
            elif event.key == "v":
                if event_v is not None:
                    event_v()

        if title is not None:
            vputil.vispy_attach_title(view, title)

        if help is None:
            help = vputil._vis_options_vispy['help']
        if help:
            help_list = []
            if not event_v is None:
                help_list.append(vputil.HelptextEnum.V_texture_mode)
            help_list.append(vputil.HelptextEnum.A_global_axes)
            help_buffer.update(*help_list)
            
        return canvas

    
    '''
    ########################################################################
    # >>                            Resampling                          << #
    ########################################################################
    '''
    def resample_on(self,
                    sphG:          SphereGrid,
                    usamp:         Optional[int] = 1,
                    pad_spherical: Optional[bool] = False
                   ) ->            ScalarField:
        assert isinstance(usamp, int) and usamp > 0
        sphG_usamp = sphG.upsample(usamp)
        fval_tar_usamp = self.eval_at(sphG_usamp.vec, pad_spherical=pad_spherical)
        return ScalarField(sphG, sphG.downsample_fval(fval_tar_usamp))


    '''
    ########################################################################
    # >>                          SH Coefficient                        << #
    ########################################################################
    '''
    def SHCoeff(self, # .fval[*g, *c], where *g := shape_grid, *c := shape_chan
                level:     int,
                sh_type:   Optional[SHType] = SHType.COMP,
                quiet:     Optional[bool] = True,
                *,
                out_coeff: Optional[np.ndarray] = None
               ) ->        SHVec: # [*c, N(L)]
        ## NOTE via iteration rather than vectorization
        ##      for O(|grid| + N(L)) memory
        if not quiet:
            t = time()
            print("\n## [Function start] ScalarField.SHCoeff")
        sh_type = SHType(sh_type)
        assert sh_type != SHType.MIX, f"{sh_type=} is not available here."

        ## SphFF.F: shape_grid x 3 x 3
        ## Stk:     shape_grid x shape_chan x 4
        
        n_grid = math.prod(self.shape_grid) # NOTE np.int is more weak to overflow
        N_lm = level2num(level, DomType.UNI)
        shape_re = (n_grid,) + self.shape_chan
        fval_self = self.fval_weighted().view().reshape(shape_re) # [Ng,*c]
        
        full_memory = n_grid * N_lm * 16
        n_pass = math.ceil(full_memory / MEMORY_PER_PASS)
        
        if sh_type == SHType.COMP:
            res_dtype = np.complex128
        else:
            res_dtype = np.float64
        res_shape = self.shape_chan + (N_lm,)
        if out_coeff is None:
            res = np.zeros(self.shape_chan + (N_lm,), dtype=res_dtype)
        else:
            assert out_coeff.shape == res_shape, f"{out_coeff.shape = } and {res_shape = } must be equal."
            assert common_dtype(res_dtype, out_coeff.dtype) == out_coeff.dtype
            res = out_coeff
            res[:] = 0
        
        itr = self.SphGrid.iter_partition(n_pass)
        if not quiet and n_pass > 1:
            itr = tqdm(itr, total=n_pass, desc="Separate passes due to memory")
            
        for sphG in itr:
            fval_slice = fval_self[sphG.slice, ...] # [Ng', *c]
            SHgrid = sphG.SH_upto(level, sh_type) # [Ng', N(L)]
            res[:] += np.tensordot(fval_slice, SHgrid.conj(),
                                axes=(0,0)) # [*c, N(L)]
            del fval_slice, SHgrid

        res_shv = SHVec(res, CodType.SCALAR, sh_type)
        if not quiet:
            print(f"## [Function end] time: {time()-t} seconds.")
        return res_shv

class _ScalarField_channel_indexer:
    def __init__(self, obj: ScalarField):
        self.obj = obj
    def __getitem__(self, key):
        key_grid = tuple(slice(None, None, None) for _ in self.obj.shape_grid)
        if not isinstance(key, tuple):
            key = (key, )
        key_res = key_grid + key
        return ScalarField(self.obj.SphGrid, self.obj.fval[key_res])
    
    def __add__(self, arr: ArrayLike) -> ScalarField:
        return ScalarField(self.obj.SphGrid, self.broadcast_self_with(arr) + self.broadcast_array(arr))
    def __sub__(self, arr: ArrayLike) -> ScalarField:
        return ScalarField(self.obj.SphGrid, self.broadcast_self_with(arr) - self.broadcast_array(arr))
    def __mul__(self, arr: ArrayLike) -> ScalarField:
        return ScalarField(self.obj.SphGrid, self.broadcast_self_with(arr) * self.broadcast_array(arr))
    def __div__(self, arr: ArrayLike) -> ScalarField:
        return ScalarField(self.obj.SphGrid, self.broadcast_self_with(arr) / self.broadcast_array(arr))
    
    def __iadd__(self, arr: ArrayLike) -> ScalarField:
        self.obj.fval += self.broadcast_array(arr)
        return self # or `self.obj`? I am not sure which one is prefarable.
    def __isub__(self, arr: ArrayLike) -> ScalarField:
        self.obj.fval -= self.broadcast_array(arr)
        return self # or `self.obj`? I am not sure which one is prefarable.
    def __imul__(self, arr: ArrayLike) -> ScalarField:
        self.obj.fval *= self.broadcast_array(arr)
        return self # or `self.obj`? I am not sure which one is prefarable.
    def __idiv__(self, arr: ArrayLike) -> ScalarField:
        self.obj.fval /= self.broadcast_array(arr)
        return self # or `self.obj`? I am not sure which one is prefarable.

    def broadcast_array(self, arr: ArrayLike) -> np.ndarray:
        arr = np.asarray(arr)
        return np.broadcast_to(arr, np.broadcast_shapes(arr.shape, self.obj.shape_chan))
    def broadcast_self_with(self, arr: ArrayLike) -> np.ndarray:
        arr = np.asarray(arr)
        shape_chan_res = np.broadcast_shapes(arr.shape, self.obj.shape_chan)
        ndim_grid = len(self.obj.shape_grid)
        ndim_chan_diff = len(shape_chan_res) - len(self.obj.shape_chan)
        ax_expdims = tuple(range(ndim_grid, ndim_grid + ndim_chan_diff))
        return np.broadcast_to(np.expand_dims(self.obj.fval, ax_expdims),
                               self.obj.shape_grid + shape_chan_res)
    def rgb2gray(self):
        if self.obj.shape_chan != (3,):
            raise ValueError(f"Invalid channel shape for the `ScalarField` instance: {self.obj.shape_chan}")
        return ScalarField(self.obj.SphGrid, vputil.rgb2gray(self.obj.fval, -1))


##################################################
### py:class:ScalarConvKernel
##################################################
class ScalarConvKernel:
    def __init__(self, func: Callable[[float], ArrayLike]):
        """
        func(x[*]) -> [*, *c], radian only
        """
        fval = np.asarray(func(0))
        self.shape_chan = fval.shape

        self.func = func

    def __repr__(self):
        return "ScalarConvKernel[\n" + \
              f"  shape_chan = {self.shape_chan},\n" + \
               "]"
    
    def __call__(self, theta: ArrayLike) -> np.ndarray:
        return self.func(theta)
    
    def at(self, theta):
        return self(theta)

    def apply_delta(self,                  # [*c]
                    vec:      ArrayLike,   # [3]
                    sphG_out: SphereGrid   # [*g]
                   ) ->       ScalarField: # [*g, *c], ScalarField(sphG_out, fval_res)
        """
        `res.shape_chan = self.shape_chan`
        """
        vec = np.asarray(vec)
        assert vec.shape == (3,)
        vec = normalize(vec)
        assert isinstance(sphG_out, SphereGrid), f"Invalid type: {type(sphG_out) = }"

        # ---------- Main 1/2 ----------
        theta = np.arccos(np.clip(sphG_out.vec @ vec, -1, 1))
        return ScalarField(sphG_out, self(theta))

    def apply(self,               # [*c1]
              scalF: ScalarField, # [*g, *c2]
              quiet: Optional[bool] = True
             ) ->    ScalarField: # [*g, (*c1|*c2)]
        sphG = scalF.SphGrid
        assert sphG.dom_type == DomType.UNI

        fval_weighted = scalF.fval_weighted()

        first = True
        iterator = np.ndenumerate(sphG.theta_grid)
        if not quiet:
            iterator = tqdm(iterator)
        for idx_tup, _ in iterator:
            curr = self.apply_delta(sphG.vec[idx_tup], sphG)
            curr = curr.chan * fval_weighted[idx_tup]
            if first:
                sphF_res = curr
            else:
                sphF_res += curr
            first = False
        return sphF_res

    def SHCoeff(self,
                level:     int,
                sh_type:   SHType,
                n_sample:  Optional[int] = None
               ) ->        SHConv:
        r"""
        Convert the scalar convolution kernel :math:`k\left(\theta\right)` into SH convolution coefficients :math:`\mathrm{k}_{l}`.

        Parameters
        ----------
        level: int
            According to this parameter, this method will computes SH coefficients :math:`\mathrm{k}_l` for :math:`0\le l<\mathtt{level}`.
        sh_type: SHType
            Either `SHType.MIX` or `SHType.REAL`. Since both types use real SH for scalar (:math:`s_0` Stokes parameter) values,
            two return objects obtained from `sh_type = SHType.MIX` and `sh_type = SHType.REAL` consist of exactly same values of coefficients.
        n_sample: int (optional)
            Number of samples on the interval :math:`\left[0, \pi\right]` for the zenith angle :math:`\theta`.
            As it increases, the result converges to the true value of SH coefficients.
            If it is not specified, it will be set to :math:`4\mathtt{level}^2`
        """
        sh_type = SHType(sh_type)
        assert sh_type in [SHType.MIX, SHType.REAL], f"`{sh_type = }` must be either `SHType.MIX` or `SHType.REAL`."
        if n_sample is None:
            n_sample = 4*(level**2)

        theta = np.linspace(0, np.pi, n_sample) # [n_sample]
        dtheta = interval_length(theta, 0, np.pi)
        weight = 2*np.pi*np.sin(theta)*dtheta
        
        k_val = self(theta) # [n_sample, *c]

        # [n_sample, N(level)]
        SHval = sph2SH_upto(theta, 0, level, sh_type=SHType.REAL)
        l, m = level2lms(level, DomType.UNI, unstack=True)
        
        # [n_sample, level]
        s0m0_SHval = SHval[:, m == 0]

        """
        coeff_s2s:  ArrayLike, # [*c, level]
        """
        coeff_s2s = np.einsum('nl, n..., n -> ...l', s0m0_SHval.conj(), k_val, weight).astype(np.float64)

        return SHConv_MIX(CodType.SCALAR,
                            coeff_s2s = coeff_s2s,
                            coeff_s2v = None,
                            coeff_v2s = None,
                            coeff_v2va = None,
                            coeff_v2vb = None,
                            weighted = False)
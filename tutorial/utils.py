from typing import Union, Literal, Optional
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import polarsh as psh

def plot_text_only(fig_ax: Union[mpl.figure.Figure, mpl.axes.Axes],
                   text:   str,
                   size:   Optional[int] = 40
                  ) ->     mpl.axes.Axes:
    """Show only a text in given figure (or axes)"""
    if isinstance(fig_ax, (mpl.figure.Figure, mpl.figure.SubFigure)):
        ax = fig_ax.subplots()
    elif isinstance(fig_ax, mpl.axes.Axes):
        ax = fig_ax
    else:
        raise TypeError(f"Invalid type of the argumnet: {type(ax) = }")
    ax.text(0.0, 0.5, text, size=40)
    ax.set_axis_off()
    return ax

def imshow(ax:    mpl.axes.Axes,
           img:   np.ndarray, # [h, w] ('graycmap' only) or [h, w, 3] ('gamma' or 'graycmap')
           mode:  Union[int, Literal['gamma', 'graycmap']],
           norm:  Optional[mcolors.Normalize] = mcolors.CenteredNorm(),
           title: Optional[str] = None
          ) ->    mpl.image.AxesImage:
    # ---------- Parameters ----------
    mode_list = ['gamma', 'graycmap']
    if isinstance(mode, bool):
        mode = int(mode)
    if isinstance(mode, int):
        # For $s_i$ Stokes component image, `mode = i` shows gamma-corrected color image for $s_0$,
        # and colormaped grayscale image for $s_1$, $s_2$, and $s_3$.
        mode = mode_list[min(mode, 1)]
    assert mode in mode_list
    img = np.asarray(img)
    
    # ---------- `ax.imshow()` ----------
    if img.ndim == 2:
        im = ax.imshow(img, cmap=psh.pltcmap_diverge, norm=norm)
    elif img.ndim == 3:
        if mode == 'gamma':
            im = ax.imshow(np.clip(img, 0, 1) ** (1/2.2))
        else:
            im = ax.imshow(psh.rgb2gray(img), cmap=psh.pltcmap_diverge, norm=norm)
    else:
        raise ValueError(f"Invalid shape of the argument: {img.shape = }, {img.dtype = }")

    # ---------- Remained ----------
    if title is not None:
        ax.set_title(title)
    ax.set_axis_off()
    return im

def math_stokes(symbol: str) -> str:
    return r"{\overset{\leftrightarrow}{%s}}" % symbol



def init_fig_or_ax(fig_or_ax: Union[None, plt.Figure, plt.Axes],
                   figsize: Optional[tuple[float, float]] = None,
                   subplots: Optional[tuple[int, int]] = None
                   ) -> tuple[plt.Figure, Union[plt.Axes, np.ndarray[plt.Axes]]]:
    if subplots is None:
        subplots = ()
    if fig_or_ax is None:
        fig, ax = plt.subplots(*subplots, figsize=figsize)
    elif isinstance(fig_or_ax, (plt.Figure, mpl.figure.SubFigure)):
        fig = fig_or_ax
        ax = fig.add_subplot(*subplots)
    elif isinstance(fig_or_ax, plt.Axes):
        ax = fig_or_ax
        fig = ax.get_figure()
        assert subplots == (), f"{type(fig_or_ax) = }, {subplots = }"
    elif isinstance(fig_or_ax, np.ndarray):
        ax = fig_or_ax
        if isinstance(ax[0], plt.Axes):
            fig = ax.ravel()[0].get_figure()
            flag = any([ax.shape       == subplots,
                        (1, *ax.shape) == subplots,
                        (*ax.shape, 1) == subplots])
            assert flag, f"{ax.shape = }, {subplots = }"
        else:
            raise TypeError(f"{type(fig_or_ax.ravel()[0]) = }")
    else:
        raise TypeError(f"{type(fig_or_ax) = }")
    return fig, ax



def alpha_blend(img_up, img_bottom) -> np.ndarray:
    h, w, c = img_up.shape
    assert c == 4, img_up.shape
    assert img_bottom.shape == img_up.shape, (img_up.shape, img_bottom.shape)

    rgb_up, alpha_up = np.split(img_up, [3], -1)
    rgb_bottom, alpha_bottom = np.split(img_bottom, [3], -1)

    alpha = alpha_up + alpha_bottom * (1-alpha_up)
    rgb = alpha_up*rgb_up + (1-alpha_up)*alpha_bottom*rgb_bottom
    mask = alpha.squeeze(-1) > 0
    rgb[mask] /= alpha[mask]
    return np.concatenate([rgb, alpha], -1)

def cube_persp_overlay(sphG_cube: psh.SphereGridCube, fov_deg: float, to_world: np.ndarray,
                       margin: float, color: tuple[float, float, float]) -> np.ndarray:
    vec_cam = psh.matmul_vec1d(np.linalg.inv(to_world), sphG_cube.vec)
    x, y = np.abs(psh.npunstack(vec_cam[..., :2] / vec_cam[..., 2:]))
    deg_to_princ = np.rad2deg(np.arctan(np.maximum(x, y)))
    deg_to_princ[vec_cam[..., 2] <= 0] = 180.0
    deg_to_edge = np.abs(fov_deg/2 - deg_to_princ)
    
    deg2pix = sphG_cube.edge / 90.0
    alpha = np.clip(margin - deg_to_edge * deg2pix, 0, 1)

    color = np.asarray(color)
    assert color.shape == (3,)
    
    overlay_6ee = np.concatenate([np.broadcast_to(color, (*sphG_cube.shape, 3)),
                            alpha[..., None]], -1)
    return psh.envmap_unfold(overlay_6ee)

def show_persp(scalF_cube: psh.ScalarField,
               fov_deg: float,
               to_world: np.ndarray,
               overlay_margin: Optional[float] = 5,
               overlay_color: Optional[tuple[float, float, float]] = (0, 1, 1)
              ) -> tuple[np.ndarray, plt.Figure]:
    overlay = cube_persp_overlay(scalF_cube.SphGrid, fov_deg, to_world, overlay_margin, overlay_color)
    img = alpha_blend(overlay, scalF_cube.image)
    fig, ax = plt.subplots()
    ax.imshow(np.clip(img, 0, 1)**(1/2.2))
    return img, fig


def StokesField_detach_alpha(stkF: psh.StokesField) -> psh.StokesField:
    if stkF.shape_chan == (4,):
        return psh.StokesField(stkF.SphFF, stkF.Stk[..., :3, :])
    else:
        return stkF
    

def take_roi(img, roi):
    x, y, w, h = roi
    return img[y:y+h, x:x+w]






def func_s2l2(stkF: psh.StokesField, sh_type: psh.SHType) -> psh.ScalarField:
    return stkF.s2l2_ScalarField(sh_type)
def func_wrt_FF(stkF: psh.StokesField, name_FF: str) -> psh.ScalarField:
    stkF = stkF.to_SphFF(getattr(stkF.SphGrid, name_FF)())
    return psh.ScalarField(stkF.SphGrid, stkF.Stk)
def func_with_FF(scalF: psh.ScalarField, name_FF: str) -> psh.StokesField:
    sphFF: psh.SphereFrameField = getattr(scalF.SphGrid, name_FF)()
    return psh.StokesField(sphFF, scalF.fval)
repr_stk_list = ['as_s2l2', 'wrt_Ftp', 'wrt_Fpt', 'wrt_Fcb', 'wrt_Fgeo', 'wrt_Ftd']
repr_dict = {
    'as_s2l2': [lambda stkF: stkF.s2l2_ScalarField("COMP"),
                 lambda scalF: psh.StokesField.from_s2l2_ScalarField(scalF)],
    'wrt_Ftp': [lambda stkF: func_wrt_FF(stkF, "ThetaPhiFrameField"),
                lambda scalF: func_with_FF(scalF, "ThetaPhiFrameField")],
    'wrt_Fpt': [lambda stkF: func_wrt_FF(stkF, "PhiThetaFrameField"),
                lambda scalF: func_with_FF(scalF, "PhiThetaFrameField")],
    'wrt_Fcb': [lambda stkF: func_wrt_FF(stkF, "CubemapFrameField"),
                lambda scalF: func_with_FF(scalF, "CubemapFrameField")],
    'wrt_Fgeo': [lambda stkF: func_wrt_FF(stkF, "GeodesicFrameField"),
                 lambda scalF: func_with_FF(scalF, "GeodesicFrameField")],
    'wrt_Ftd': [lambda stkF: func_wrt_FF(stkF, "TD17FrameField"),
                lambda scalF: func_with_FF(scalF, "TD17FrameField")]
}

def StokesField_resample(stkF_i:      psh.StokesField,
                         sphG_f:      psh.SphereGrid,
                         repr_stk:    Literal['as_s2l2', 'wrt_Ftp', 'wrt_Fcb', 'wrt_Fgeo', 'wrt_Ftd'],
                         usamp:       Optional[int] = 1
                        ) ->          psh.StokesField:
    """
    Parameters
    ----------
    stkF_i: psh.StokesField
    sphG_f: psh.SphereGrid
    repr_stk: str
        Literal among: 'as_s2l2', 'wrt_Ftp', 'wrt_Fcb', 'wrt_Fgeo', 'wrt_Ftd'
    usamp: int, default: 1

    Returns
    -------
    stkF_f: psh.StokesField
        Internally represented with a standard frame field choice according to `stkF_f.SphGrid`.
    """
    stkF2scalF, scalF2stkF = repr_dict[repr_stk]
    scalF_i: psh.ScalarField = stkF2scalF(stkF_i)
    
    scalF_f = scalF_i.resample_on(sphG_f, usamp=usamp)

    stkF_f: psh.StokesField = scalF2stkF(scalF_f)
    stkF_f = stkF_f.to_SphFF(sphG_f.standardFrameField())

    return stkF_f




def StokesField_grad(stkF:     psh.StokesField,
                     repr_stk: Literal['FF', 's2l2']
                    ) ->       psh.ScalarField:
    """
    Parameters
    ----------
    stkF: psh.StokesField
        Input Stokes vector field with shape `[*g, *c, p]`, where gradients will be computed.
        The magnitude of `/du` and `/dv` will be handled in the image cooridnates (units in number of pixels).
    repr_stk: literal string 'FF' or 's2l2'
        Type of representation of Stokes vectors where gradients will be computed.
    
    Returns
    -------
    scalF_grad: psh.ScalarField
        Derivative of `stkF`. 
        `scalF_grad[..., 0, :]` and `scalF_grad[..., 1, :]` indicate derivates w.r.t. `u` (R-L) and `v` (D-U), respectively.
    """
    # ---------- Initialize ----------
    sphG = stkF.SphGrid
    if not isinstance(sphG, psh.SphereGridCube):
        raise NotImplementedError()
    
    match repr_stk:
        case 'FF':
            scalF = psh.ScalarField(sphG, stkF.Stk)
        case 's2l2':
            scalF = stkF.s2l2_ScalarField("COMP")
        case _:
            raise ValueError(f"Invalid argument {repr_stk = }")
    img = scalF.image[:, :, :-1] # [h, w, *c]
    img_pad = sphG.pad_spherical(img)
    
    gradient_x = img_pad[1:-1,2:]-img_pad[1:-1,:-2];
    gradient_y = img_pad[2:,1:-1]-img_pad[:-2,1:-1];

    gradient = np.stack([gradient_x, gradient_y], -2)
    gradient /= 2
    return psh.ScalarField(sphG, psh.envmap_stack(gradient))


class MaskCubemap:
    def __init__(self, edge: int):
        assert isinstance(edge, int)
        assert edge > 0
        self.edge = edge
    
    @property
    def cube_unfold(self) -> np.ndarray:
        if not hasattr(self, '__cube_unfold'):
            self.__cube_unfold = psh.envmap_unfold(
                np.ones((6, self.edge, self.edge), bool),
                fill=False
            )
        return self.__cube_unfold
    
    @property
    def bd_stack(self) -> np.ndarray:
        if not hasattr(self, '__bd_stack'):
            self.__bd_stack = np.zeros((6, self.edge, self.edge), bool)
            self.__bd_stack[:, [0, -1], :] = True
            self.__bd_stack[:, :, [0, -1]] = True
        return self.__bd_stack
    
    @property
    def bd_unfold(self) -> np.ndarray:
        if not hasattr(self, '__bd_unfold'):
            self.__bd_unfold = psh.envmap_unfold(self.bd_stack, fill=False)
        return self.__bd_unfold
    
    @property
    def bd1px_unfold(self) -> np.ndarray:
        if not hasattr(self, '__bd1px_unfold'):
            mask_bd = self.bd_unfold
            self.__bd1px_unfold = mask_bd1px = mask_bd.copy()
            self.__bd1px_unfold[:-1]   |= mask_bd[1:]
            self.__bd1px_unfold[:,:-1] |= mask_bd[:,1:]
            self.__bd1px_unfold[1:]    |= mask_bd[:-1]
            self.__bd1px_unfold[:,1:]  |= mask_bd[:,:-1]

            self.__bd1px_unfold &= self.cube_unfold & (~mask_bd)
        return self.__bd1px_unfold
    
    @property
    def bd1px_stack(self) -> np.ndarray:
        if not hasattr(self, '__bd1px_stack'):
            self.__bd1px_stack = psh.envmap_stack(self.bd1px_unfold)
        return self.__bd1px_stack
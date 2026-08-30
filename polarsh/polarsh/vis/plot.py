from __future__ import annotations
from typing import Optional, Sequence, Tuple, Union, Literal
import numpy as np
from numpy.typing import ArrayLike
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import Colormap, Normalize, CenteredNorm
from mpl_toolkits.axes_grid1 import ImageGrid

from ..numeric import npunstack, powmag
from ..SH import CodType
from .colors import *



def imshow_cmap(ax: plt.Axes, img: ArrayLike, cmap=None, vmin=None, vmax=None):
    """
    Make both `matplotlib.colors.colormap` and `functions` be available for the argument `cmap` 
    """
    if isinstance(cmap, (type(None), str, Colormap)):
        return ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        assert hasattr(cmap, '__call__')
        if vmin is None:
            vmin = -1
        if vmax is None:
            vmax = 1
        img_cmapped = cmap(np.clip((img-vmin)/(vmax-vmin), 0, 1))
        return ax.imshow(img_cmapped)


def imshow_stk(img_stk: ArrayLike,
               vmax_s0: Optional[float] = 1.0,
               vmax: Optional[float] = None,
               cmap_pos: Optional[str|Colormap] = 'viridis',
               cmap_sgn: Optional[str|Colormap] = pltcmap_diverge,
               figshape: Optional[tuple[int, int]] = (1, 4),
               figsize: Optional[tuple[int, int]] = None,
               fig_or_axes: Optional[Union[plt.Figure, np.ndarray[plt.Axes]]] = None
              ) -> plt.Figure:
    """
    Imshow for Stokes parameters:
    S0: gamma correction for RGB image / color map for grayscale
    S1, S2, S3: signed color map
    See `polar-harmonics-code/python/test/test_base/test_imshow_stk.ipynb`.

    Parameter
    ---------
    img_stk: ArrayLike, [h, w, 3|4] or [h, w, 3, 3|4]
        
        If GPU tensor is given, it will be automatically copied into CPU.
    
    Parameters for Colorization
    ---------------------------
    vmax_s0: float
        color map range for S0 compoenent. It will be ignored if the S0 image consists of RGB channels.
    vmax: float
        color map range for S1, S2, S3 components
    cmap_pos: mpl.colors.Colormap
        for S0 component, used only if single color channel was given.
    cmap_sgn: mpl.colors.Colormap
        S1, S2, S3 components
    
    Parameters for Figure Layout
    ----------------------------
    figshape
    figsize
    fig_or_axes
    """
    
    img_stk = np.asarray(img_stk)
    assert img_stk.ndim in [3, 4], f"Invalid shape: {img_stk.shape = }"
    n_stk = img_stk.shape[-1]
    assert n_stk in [3, 4], f"Invalid shape: {img_stk.shape = }"

    if figshape is None:
        figshape = (1, n_stk)
    else:
        assert len(figshape) == 2, f"Invalid shape: {figshape = }"
        assert np.prod(figshape) >= n_stk, f"Invalid shape: {figshape = } where {img_stk.shape = }"
    

    # ---------- If `fig_or_axes` is not given, generate a figure ----------
    if fig_or_axes is None:
        fig, axes = plt.subplots(*figshape, figsize=figsize)
    elif isinstance(fig_or_axes, (plt.Figure, mpl.figure.SubFigure)):
        fig = fig_or_axes
        axes = fig.subplots(*figshape)
    else:
        assert isinstance(fig_or_axes.ravel()[0], plt.Axes)
        axes: plt.Axes = fig_or_axes
        fig = axes.ravel()[0].figure

    # ---------- Main ----------
    for i, ax, img in zip(range(n_stk), axes.ravel(), npunstack(img_stk)):
        if i == 0:
            # ----- S0 -----
            if img.ndim == 2:
                im = ax.imshow(img, vmin=0, vmax=vmax_s0, cmap=cmap_pos)
                plt.colorbar(im, ax = ax, shrink=0.75)
            else:
                img_toshow = np.clip(img, 0, 1) ** (1/2.2)
                ax.imshow(img_toshow)
        else:
            # ----- S1, S2, S3 -----
            if img.ndim == 3:
                img_toshow = rgb2gray(img)
            else:
                img_toshow = img
            norm = CenteredNorm(0, vmax) # Color normalization instance in Matplotlib
            im = ax.imshow(img_toshow, norm=norm, cmap=cmap_sgn)
        ax.set_axis_off()
        ax.set_title(f"$s_{i}$")
    if img.ndim == 2:
        axes_s123 = axes[1:]
    else:
        axes_s123 = axes
    plt.colorbar(im, ax = axes_s123, shrink=0.75)
    return fig


'''
########################################################################
# >>                 Plotting Stokes component images               << #
########################################################################
'''
def _default_labels(n_components: int) -> Sequence[str]:
    """
    Helper function for `plot_components_forsign` and `plot_components_graycmap` below.
    """
    match n_components:
        case 2:
            labels = ["$s_1$ ", "$s_2$ "]
        case 3:
            labels = ["$s_0$ ", "$s_1$ ", "$s_2$ "]
        case 4:
            labels = ["$s_0$ ", "$s_1$ ", "$s_2$ ", "$s_3$ "]
        case _:
            labels = ["" for _ in range(n_components)]
    return labels

def _title_suffix_mode(vismode: Literal['forsign', 'graycmap', 'pos'], j: Optional[int] = 0) -> str:
    match vismode:
        case 'forsign':
            return " pos." if j==0 else " neg."
        case 'graycmap':
            # return " signed grayscale"
            return " signed gray"
        case 'pos':
            return ""
        case _:
            raise ValueError(f"Invalid parameter: {vismode=}.")
        
def _title_suffix_gamma(gamma: float):
    return f"1/gm={1/gamma:.1f}"
def _title_suffix_scale(scale: float):
    if scale == 1.0:
        return ""
    else:
        return f"x{scale:.1f}"

def plot_components_forsign(img: ArrayLike, # e.g. [h,w,3,2-4], [h,w,2-4]
                            /,
                            gamma: Optional[float] = 1/2.2,
                            scale: Optional[float] = 1.0,
                            *,
                            fill_nan: Optional[float] = None,
                            row_major: Optional[bool] = True,
                            row_labels: Optional[Sequence[str]] = None,
                            figsize: Optional[Tuple[float, float]] = None,
                            suptitle: Optional[str] = ""
                           ) -> plt.Figure:
    assert img.ndim in [3, 4]
    fig = plt.figure(figsize=figsize)
    suptitle += f" [1/gm={1/gamma:.1f}, scale={scale:.1f}]"
    fig.suptitle(suptitle)
    if row_labels is None:
        row_labels = _default_labels(img.shape[-1])
    col_labels = ["pos.", "neg."]
    if row_major:
        n_rows = len(row_labels)
        n_cols = len(col_labels)
        get_idx = lambda i, j: i*n_cols+j+1
    else:
        n_rows = len(col_labels)
        n_cols = len(row_labels)
        get_idx = lambda i, j: i+j*n_cols+1

    if img.ndim == 3:
        nanmask = np.isnan(img).any(-1)
    else:
        nanmask = np.isnan(img).any((-2, -1))[..., None]
    
    for i, ilabel in enumerate(row_labels):
        for j, jlabel in enumerate(col_labels):
            img_curr = img[..., i] * scale
            if j == 1:
                img_curr = -img_curr
            if not fill_nan is None:
                img_curr = np.where(nanmask, fill_nan, img_curr)
            ax = fig.add_subplot(n_rows, n_cols, get_idx(i, j))
            ax.imshow(np.clip(img_curr, 0, 1)**gamma)
            ax.set_title(f"{ilabel}{jlabel}")

            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
    fig.tight_layout()
    return fig

def plot_componets_graycmap(img: ArrayLike, # e.g. [h,w,3,2-4]
                            /,
                            gamma: Optional[float] = 1/2.2,
                            scale: Optional[float] = 1.0,
                            *,
                            fill_nan: Optional[float] = None,
                            row_major: Optional[bool] = True,
                            cmap: Union[None, str, Colormap] = None,
                            labels: Optional[Sequence[str]] = None,
                            figsize: Optional[Tuple[float, float]] = None,
                            suptitle: Optional[str] = ""
                           ) -> plt.Figure:
    assert img.ndim in [3, 4]
    fig = plt.figure(figsize=figsize)
    suptitle += f" [1/gm={1/gamma:.1f}, scale={scale:.1f}]"
    fig.suptitle(suptitle)
    if labels is None:
        labels = _default_labels(img.shape[-1])
    if row_major:
        n_rows = len(labels)
        n_cols = 1
    else:
        n_rows = len(labels)
        n_cols = 1

    if img.ndim == 3:
        nanmask = np.isnan(img).any(-1)
    else:
        nanmask = np.isnan(img).any((-2, -1))[..., None]
    for i, ilabel in enumerate(labels):
        if img.ndim == 3:
            img_curr = img[..., i] * scale
        else:
            img_curr = rgb2gray(img[..., i]) * scale
        if not fill_nan is None:
            img_curr = np.where(nanmask, fill_nan, img_curr)
        ax = fig.add_subplot(n_rows, n_cols, i+1)
        img_curr = powmag(img_curr, gamma)
        if cmap is None:
            ax.imshow(img_curr, cmap=cmap)
        else:
            ax.imshow(img_curr, cmap=cmap, vmin=-1, vmax=1)
        ax.set_title(f"{ilabel} signed grayscale")

        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
    fig.tight_layout()

class CompImshower:
    """
    A class to `imshow` several components of images
    """
    def __init__(self,
                 n_comp: Union[int, CodType],
                 vismode: Sequence[Literal['forsign', 'graycmap', 'pos']],
                 gamma: Optional[float] = 1/2.2,
                 scale: Optional[float] = 1.0,
                 *,
                 fill_nan: Optional[float] = None,
                 row_major: Optional[bool] = True,
                 cmap: Union[None, str, Colormap] = None,
                 labels: Optional[Sequence[str]] = None,
                 figsize: Optional[Tuple[float, float]] = None,
                 suptitle: Optional[str] = "",
                 axes_off: Optional[bool] = True
                ):
        self.n_comp = int(n_comp)
        self.vismode = self.broadcast(vismode)
        self.n_mode = 1
        for m in self.vismode:
            if m == 'forsign': self.n_mode = 2
            assert m in ['forsign', 'graycmap', 'pos'], f"Invalid {m}."

        self.gamma = self.broadcast(gamma)
        self.scale = self.broadcast(scale)
        self.fill_nan = fill_nan
        self.row_major = row_major
        self.cmap = self.broadcast(cmap)
        self.labels = self.merge_param(_default_labels(self.n_comp), labels)
        self.figsize = figsize
        self.suptitle = suptitle
        self.axes_off = axes_off
    
    @classmethod
    def from_Stokes(cls,
                    n_comp: Union[None, int, CodType] = 4,
                    gamma: Optional[float] = 1/2.2,
                    scale: Optional[float] = 1.0,
                    *,
                    fill_nan: Optional[float] = None,
                    row_major: Optional[bool] = True,
                    cmap: Union[None, str, Colormap] = None,
                    labels: Optional[Sequence[str]] = None,
                    figsize: Optional[Tuple[float, float]] = None,
                    suptitle: Optional[str] = "",
                    axes_off: Optional[bool] = True
                   ) -> CompImshower:
        # ---------- Default arguments ----------
        if cmap is None: cmap = _vis_options['cmap']

        # ---------- Main ----------
        vismode = ['pos'] + ['graycmap'] * (n_comp-1)
        scales = [1.0, *(scale for _ in range(n_comp-1))]
        return cls(n_comp, vismode, gamma=gamma,
                   scale=scales,
                   fill_nan=fill_nan, row_major=row_major,
                   cmap=cmap, labels=labels, figsize=figsize, suptitle=suptitle, axes_off=axes_off)
    
    @classmethod
    def from_diff(cls,
                  n_comp: Union[None, int, CodType] = 4,
                  gamma: Optional[float] = 1/2.2,
                  scale: Optional[float] = 1.0,
                  *,
                  fill_nan: Optional[float] = None,
                  row_major: Optional[bool] = True,
                  cmap: Union[None, str, Colormap] = 'bwr',
                  labels: Optional[Sequence[str]] = None,
                  figsize: Optional[Tuple[float, float]] = None,
                  suptitle: Optional[str] = "",
                  axes_off: Optional[bool] = True
                 ) -> CompImshower:
        vismode = 'graycmap'
        return cls(n_comp, vismode, gamma=gamma, scale=scale, fill_nan=fill_nan, row_major=row_major,
                   cmap=cmap, labels=labels, figsize=figsize, suptitle=suptitle, axes_off=axes_off)

    def broadcast(self, val):
        if isinstance(val, (tuple, list)):
            ## `hasattr(val, '__len__')` is not desirable due to string arguments.
            if len(val) != self.n_comp:
                raise ValueError(f"The length of parameter `val` ({len(val)} is given) should be equal to {self.n_comp=}).")
            return val
        else:
            return [val]*self.n_comp
    
    def merge_param(self, m_param, a_param):
        a_param = self.broadcast(a_param)
        return [m if a is None else a
               for m, a in zip(m_param, a_param)]
    
    def imshow(self,
               img: ArrayLike, # [h, w, (3), n_comp]
               /,
               gamma: Optional[float] = None,
               scale: Optional[float] = None,
               *,
               fill_nan: Optional[float] = None,
               row_major: Optional[bool] = None,
               cmap: Union[None, str, Colormap] = None,
               labels: Optional[Sequence[str]] = None,
               figsize: Optional[Tuple[float, float]] = None,
               suptitle: Optional[str] = None
              ) -> plt.Figure:
        # ---------- Initialize parameters ----------
        gamma = self.merge_param(self.gamma, gamma)
        scale = self.merge_param(self.scale, scale)
        fill_nan = self.fill_nan if fill_nan is None else fill_nan
        row_major = self.row_major if row_major is None else row_major
        cmap = self.merge_param(self.cmap, cmap)
        labels = self.merge_param(self.labels, labels)
        figsize = self.figsize if figsize is None else figsize
        suptitle = self.suptitle if suptitle is None else suptitle

        # ---------- Preprocess ----------
        assert img.ndim in [3, 4], f"Invalid shape: {img.shape}"
        assert img.shape[-1] == self.n_comp, f"Invalid shape: {img.shape}. " + \
                              f"The length along the last index should be equal to {self.n_comp=}."
        if row_major:
            n_rows = self.n_comp
            n_cols = self.n_mode
            get_idx = lambda i_comp, i_mode: n_cols*i_comp + i_mode + 1
        else:
            n_rows = self.n_mode
            n_cols = self.n_comp
            get_idx = lambda i_comp, i_mode: i_comp + n_cols*i_mode + 1

        if len(set(gamma)) == 1:
            unique_gamma = True
            sup_suf_gamma = [_title_suffix_gamma(gamma[0])]
        else:
            unique_gamma = False
            sup_suf_gamma = []
        if len(set(scale)) == 1:
            unique_scale = True
            sup_suf_scale = [] if scale[0] == 1.0 else [_title_suffix_scale(scale[0])]
        else:
            unique_scale = False
            sup_suf_scale = []
        
        suf_list = sup_suf_scale + sup_suf_gamma
        if suf_list:
            suptitle += " [" + ", ".join(suf_list) + "]"
        
        fig = plt.figure(figsize=figsize)
        fig.suptitle(suptitle)
        

        nanmask = np.isnan(img).any(tuple(range(img.ndim))[2:], keepdims=True).squeeze(-1)

        for i, (mode, gm, sc, cm, label) in enumerate(zip(self.vismode, gamma, scale, cmap, labels)):
            suf = [] if unique_gamma else [_title_suffix_gamma(gm)]
            suf += [] if unique_scale or sc == 1.0 else [_title_suffix_scale(sc)]
            suf_sc_gm = " [" + ", ".join(suf) + "]" if suf else ""

            # `mode in ['forsign', 'graycmap', 'pos']`
            j_range = range(2) if mode == 'forsign' else range(1)
            img_curr = img[..., i] * sc
            for j in j_range:
                if mode == 'graycmap':
                    if img.ndim == 4:
                        img_curr = rgb2gray(img_curr)
                else:
                    if mode == 'forsign' and j == 1:
                        img_curr = -img_curr
                    img_curr = np.clip(img_curr, 0, 1)
                if not fill_nan is None:
                    img_curr = np.where(nanmask, fill_nan, img_curr)
                img_curr = powmag(img_curr, gm)

                ax = fig.add_subplot(n_rows, n_cols, get_idx(i, j))
                if (mode != 'graycmap') or (cm is None):
                    ax.imshow(img_curr)
                else:
                    # ax.imshow(img_curr, cmap=cm, vmin=-1, vmax=1)
                    imshow_cmap(ax, img_curr, cmap=cm, vmin=-1, vmax=1)
                ax.set_title(f"{label}{suf_sc_gm}{_title_suffix_mode(mode, j)}")

                if self.axes_off:
                    ax.set_axis_off() # Turn off box and axis
                # ax.get_xaxis().set_visible(False) # Turn off axes only
                # ax.get_yaxis().set_visible(False)
        fig.tight_layout()
        return fig


'''
########################################################################
# >>                     General ploting methods                    << #
########################################################################
'''
def matmatshow(data:     ArrayLike,
               axis_row: Optional[int] = -2,
               axis_col: Optional[int] = -1,
               figsize:  Optional[Tuple[float, float]] = None,
               title:    Optional[str] = None,
               cmap:     Optional[Colormap] = pltcmap_diverge,
               norm:     Optional[Normalize] = Normalize(),
               colorbar: Optional[bool] = True,
               ticks:    Optional[bool] = False,
               frame:    Optional[bool] = True,
               fig:      Optional[plt.Figure] = None
              ) ->       plt.Figure:
    '''
    Show 4D array using nrows x ncols subplots of `plt.matshow`.
    '''
    # ========== Preprocess according to `data.ndim` ==========
    match data.ndim:
        case 2:
            nrows, ncols = 1, 1
            data = data[None]
        case 4:
            data = np.moveaxis(data.view(), (axis_row, axis_col), (0, 1))
            nrows, ncols = data.shape[:2]
            data = data.reshape(nrows*ncols, *data.shape[2:])
        case _:
            raise ValueError(f"`data.ndim` must be 2 or 4, but {data.ndim} is given.\n"
                             f"Note: {data.shape = }")
    
    # ========== Initialize `Figure` and `ImageGrid` instances ==========
    if fig is None:
        fig = plt.figure(figsize=figsize)
    elif figsize is not None:
        raise ValueError(f"One of arguments `{figsize=}` and `{fig=}` must be `None`.")
    
    if colorbar:
        # [NOTE] 7% may be too small for `SHVec.mathshow(long=True)`
        cbar_size = "30%" if data.shape[-1] == 1 else "7%"
        cbar_cfgs = dict(cbar_location="right",
                        cbar_mode="single",
                        cbar_size=cbar_size,
                        cbar_pad=0.15)
    else:
        cbar_cfgs = dict()
    
    grid = ImageGrid(fig, 111,          # as in `plt.subplot(111)`
                     nrows_ncols=(nrows, ncols),
                     axes_pad=0.10,
                     share_all=True,
                     **cbar_cfgs)

    # ========== Plot ==========
    for ax, mat in zip(grid, data):
        im = ax.matshow(mat, cmap=cmap, norm=norm)
        if not ticks:
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_frame_on(frame)
    if colorbar:
        ax.cax.colorbar(im)
    if not title is None:
        fig.suptitle(title)
    return fig



def compmatshow(data: ArrayLike, sign: str='ria',
                figsize=None, colorbar=True, title=None) -> plt.figure:
    '''
    `plt.matshow` for complex values
    '''
    assert len(sign) > 0
    for ch in sign:
        assert ch in 'ria'
    
    ncols = len(sign)
    fig = plt.figure(figsize=figsize)
    for i,ch in enumerate(sign):
        ax = fig.add_subplot(1, ncols, i+1)
        if ch == 'r':
            data_show = data.real
        elif ch == 'i':
            data_show = data.imag
        else:
            data_show = np.abs(data)
        im = ax.matshow(data_show)
        if colorbar:
            plt.colorbar(im)
    fig.suptitle(title)
    return fig
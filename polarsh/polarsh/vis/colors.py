from __future__ import annotations
from typing import Optional, Sequence, Tuple, Union, Literal, Callable
import numpy as np
from numpy.typing import ArrayLike
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.colors import Colormap, ListedColormap, LinearSegmentedColormap, Normalize, CenteredNorm

from ..numeric import *

Colormap2DList = ['yuv']

def rgb2gray(img:       ArrayLike,
             axis:      int = -1,
             keep_dims: bool = False
            ) ->        ArrayLike:
    '''
    If `img` contains an alpha channel, i.e., `img.shape[axis] == 4`,
    it will be ignored.
    Also it must be r=0, g=1, b=2.
    https://scikit-image.org/docs/stable/auto_examples/color_exposure/plot_rgb_to_gray.html
    '''
    assert img.shape[axis] in [3, 4], f"The length of the shape {img.shape} along axis {axis} should be equal to 3."
    img = np.moveaxis(img, axis, -1)
    y = 0.2125 * img[...,0] + 0.7154 * img[..., 1] + 0.0721 * img[...,2]
    if keep_dims:
        y = y[..., None]
        y = np.moveaxis(y, -1, axis)
    return y

def gamma_signed(val, gamma=1/2.2):
        val_abs = np.abs(val)
        return val_abs**gamma * np.sign(val)

cdict = {
    'red': (
        (0.0,  1.0, 1.0),
        (0.5,  0.0, 0.0),
        (1.0,  0.15, 0.15),
    ),
    'green': (
        (0.0,  0.15, 0.15),
        (0.5,  0.0, 0.0),
        (1.0,  1.0, 1.0),
    ),
    'blue': (
        (0.0,  0.15, 0.15),
        (0.5,  0.0, 0.0),
        (1.0,  0.15, 0.15),
    )
}
pltcmap_rkg = LinearSegmentedColormap('rkg_colormap', segmentdata=cdict, N=4096)

##################################################
### Colormap from EdolView
rgb2xyz_mat = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041]]
).T

xyz2rgb_mat = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252]]
).T

# d65 white reference
xn = 0.95047
yn = 1.0
zn = 1.08883

def gamma_f(rgb):
    return np.power(rgb, 1/2.2)

def inv_gamma_f(rgb):
    return np.power(rgb, 2.2)

def f(c):
    return np.where(c > 0.008856, np.power(c, 1.0 / 3.0), (903.3 * c + 16.0) / 116.0)

def xyz2lab(xyz):
    fx = f(xyz[...,0] / xn)
    fy = f(xyz[...,1] / yn)
    fz = f(xyz[...,2] / zn)
    return np.stack([
    116.0 * fx - 16.0,
    500.0 * (fx - fy),
    200.0 * (fy - fz)
    ], -1)

def f_inv(c):
    t = np.power(c, 3.0);
    return np.where(t > 0.008856, t, (116.0 * c - 16.0) / 903.3)

def lab2xyz(lab):
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    fy = (L + 16.0) / 116.0
    fz = fy - b / 200.0
    fx = a / 500.0 + fy

    return np.stack([f_inv(fx) * xn, f_inv(fy) * yn, f_inv(fz) * zn], -1)

def rgb2xyz(rgb):
    return inv_gamma_f(rgb) @ rgb2xyz_mat

def xyz2rgb(xyz):
    return gamma_f(xyz @ xyz2rgb_mat)

def lab2msh(lab):
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    M = np.sqrt(np.sum(np.power(lab, 2)))

    return np.stack([M, np.arccos(L / M), np.arctan2(b, a)], -1)

def msh2lab(msh):
	M = msh[..., 0]
	s = msh[..., 1]
	h = msh[..., 2]

	return np.stack(
		[M * np.cos(s),
		M * np.sin(s) * np.cos(h),
		M * np.sin(s) * np.sin(h)],
        -1
	)

def rgb2msh(rgb):
    return lab2msh(xyz2lab(rgb2xyz(rgb)))

def msh2rgb(msh):
	return xyz2rgb(lab2xyz(msh2lab(msh)))

def diverge_colormap(t):
	# low_color = np.array([0.230, 0.299, 0.754])
	# high_color = np.array([0.706, 0.016, 0.150])
	low_msh = np.array([80.0154, 1.0797, -1.1002])
	high_msh = np.array([80.0316, 1.0798, 0.5008])
	mid_msh = np.array([88.0, 0.0, 0.0])
	#// vec3 mid_msh = rgb2msh(vec3(0.8654, 0.8654, 0.8654));

	interp = np.abs(1.0 - 2.0 * t)

	#// vec3 msh = rgb2msh(t < 0.5 ? low_color : high_color);
	msh = np.where(t[..., None] < 0.5, low_msh, high_msh)
	msh[..., 0] = interp * msh[..., 0] + (1.0 - interp) * mid_msh[..., 0]
	msh[..., 1] = interp * msh[..., 1] + (1.0 - interp) * mid_msh[..., 1]
	rgb = msh2rgb(msh)
	return np.clip(rgb, 0.0, 1.0)

# https://www.kennethmoreland.com/color-maps/
def diverge2_colormap(t):
	low_msh = rgb2msh(np.array([0.436, 0.308, 0.631]))
	high_msh = rgb2msh(np.array([0.759, 0.334, 0.046]))
	mid_msh = np.array([88.0, 0.0, 0.0])

	interp = np.abs(1.0 - 2.0 * t)

	msh = np.where(t[..., None] < 0.5, low_msh, high_msh)
	msh[..., 0] = interp * msh[..., 0] + (1.0 - interp) * mid_msh[..., 0]
	msh[..., 1] = interp * msh[..., 1] + (1.0 - interp) * mid_msh[..., 1]
	rgb = msh2rgb(msh)
	return np.clip(rgb, 0.0, 1.0)

def diverge3_colormap(t):
	low_msh = rgb2msh(np.array([0.085, 0.532, 0.201]))
	high_msh = rgb2msh(np.array([0.436, 0.308, 0.631]))
	mid_msh = np.array([88.0, 0.0, 0.0])

	interp = np.abs(1.0 - 2.0 * t)

	msh = np.where(t[..., None] < 0.5, low_msh, high_msh)
	msh[..., 0] = interp * msh[..., 0] + (1.0 - interp) * mid_msh[..., 0]
	msh[..., 1] = interp * msh[..., 1] + (1.0 - interp) * mid_msh[..., 1]
	rgb = msh2rgb(msh)
	return np.clip(rgb, 0.0, 1.0)
### End: Colormap from EdolView

##################################################
pltcmap_diverge = ListedColormap(diverge_colormap(np.linspace(0, 1, 4096)), "diverge_colormap")
##################################################
_vis_options = {'cmap': pltcmap_diverge}
##################################################

def apply_colormap_sgn(img:  ArrayLike,
                       axis:  Optional[Union[int, None]] = -1, # axis for color channel. `None` for grayscale input
                       alpha: Optional[ArrayLike] = None,
                       scale: Optional[float] = 1.0,
                       gamma: Optional[float] = 1.0, # 1/2.2, not 2.2
                       cmap:  Optional[Union[str, Colormap]] = None
                      ) ->    np.ndarray:
    # ---------- Default arguments ----------
    if cmap is None: cmap = _vis_options['cmap']
    if isinstance(cmap, str):
         cmap = plt.get_cmap(cmap)

    # ---------- Main ----------
    if axis is None:
        gray = img * scale
    else:
        if img.shape[axis] == 4:
            assert alpha is None
            alpha = np.moveaxis(img, axis, 0)[3]
        gray = rgb2gray(img, axis=axis) * scale
    if gamma != 1.0:
        gray = gamma_signed(gray, gamma=gamma)
    gray = np.clip((gray+1)/2, 0, 1)
    return np.asarray(cmap(gray, alpha=alpha))

def apply_colormap2d(img:   np.ndarray,
                     axis:  int = -1,
                     gamma: float = 1.0,
                     cmap:  str = 'yuv'
                    ) ->    np.ndarray:
    '''
    If `img` is realobj, `img[axis] == 2` and `res[axis] == 3`.
    If `img` is complexobj, `res[axis] == 3`
    -----
    Examples:
    [h,w] comp -> [h,w,3] real, when axis == 2 or -1
    [h,w,2] real -> [h,w,3] real, when axis == 2 or -1
    '''
    if np.isrealobj(img):
        img_comp = vec2comp(img, axis)
    else:
        img_comp = img

    if gamma != 1.0:
        img_comp = powmag(img_comp, gamma)

    cmap = cmap.lower()
    assert cmap in Colormap2DList, f"Given color map cmap='{cmap}' is not supported."
    if cmap == 'yuv':
        # YUV mapping
        _y = np.ones_like(img_comp.real[...,None]) * 0.5
        if False: # old version: adaptive color for zero and asymmetric bounds for real and imag
            _u = 0.436 * (2 * (img_comp.real[...,None] - img_comp.real.min()) / (img_comp.real.max() - img_comp.real.min()) - 1)
            _v = 0.615 * (2 * (img_comp.imag[...,None] - img_comp.imag.min()) / (img_comp.imag.max() - img_comp.imag.min()) - 1)
        if True: # new version: fixed zero color, same bounds for real and img
            bd = max(-np.nanmin(img_comp.real), np.nanmax(img_comp.real), -np.nanmin(img_comp.imag), np.nanmax(img_comp.imag))
            _u = 0.436 * img_comp.real[...,None] / bd
            _v = 0.615 * img_comp.imag[...,None] / bd
        yuv = np.concatenate((_y, _u, _v), axis=-1)
        yuv_ = yuv.reshape(-1, 3)
        yuv2rgb = np.array([[1, 0, 1.28033],[1, -0.21482, -0.38059],[1, 2.12798, 0]])
        _rgb = yuv2rgb @ yuv_.T
        rgb = np.clip(_rgb.T.reshape([*img_comp.shape, 3]), 0.0, 1.0)
    
    rgb = np.moveaxis(rgb, -1, axis)
    return rgb


__all__ = ["Colormap2DList", "rgb2gray", "gamma_signed", "pltcmap_rkg", "pltcmap_diverge",
           "_vis_options", "apply_colormap_sgn", "apply_colormap2d"]
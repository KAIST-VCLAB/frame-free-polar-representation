"""
VisPy Utils
"""
from __future__ import annotations
from typing import Optional, Tuple, Union, Literal
from enum import Enum
import importlib
import itertools
import IPython.display
import numpy as np
from numpy.typing import ArrayLike
from matplotlib.colors import Colormap
import IPython

import vispy
import vispy.scene
import vispy.io

from ..numeric import matmul_vec1d
from ..sphere import rotation2quat
from .colors import *
from .plot import *
# https://stackoverflow.com/questions/6028000/how-to-read-a-static-file-from-inside-a-python-package
from .. import resource


'''
########################################################################
# >>                            visualize                           << #
########################################################################
'''
def set_visoptions(*, cmap = None):
    """
    Set global visualization options for `polarsh.plot`
    """
    opt = dict()
    if not cmap is None:
        assert isinstance(cmap, (str, Colormap))
        opt['cmap'] = cmap
    global _vis_options
    _vis_options.update(opt)


vispy.use(gl="gl+")
__vis_options_vispy_default = {
    # Canvas
    'bgcolor': (1.0, 1.0, 1.0, 0.0), #'white',
    'figsize': (500, 500),
    'subfigsize': (400, 400),
    # Title text
    'title_size': 15,
    'title_color': 'black',
    # shared property for 3D visualization
    'cam2world': vispy.util.quaternion.Quaternion(np.cos(-np.pi*1/9), np.sin(-np.pi*1/9), 0, 0) \
               * vispy.util.quaternion.Quaternion(np.cos(np.pi*3/8), 0, np.sin(np.pi*3/8), 0), # under VisPy convention
    # *Grid, *Field classes
    'sphere_color_light': (0.99, 0.99, 0.99, 1),
    'arrow_size':  0.05,
    'arrow_scale': 0.1,
    'arrow_gamma': 1.0,
    'arrow_color': (0., 0., 0., 1.),
    'arrow_dsamp': 1,
    'help': True,
}
_vis_options_vispy = __vis_options_vispy_default.copy()

def __vis_options_assert(vis_options: dict):
    for key, value in vis_options.items():
        if not key in __vis_options_vispy_default:
            raise ValueError(f"Invalid name of configuration is given: {key}\n"
                             f"A configuration name must be one of the followings:\n" + \
                             str(list(__vis_options_vispy_default))[1:-1])
        elif key == 'figsize':
            assert hasattr(value, '__len__')
            assert len(value) == 2

def set_visoptions_vispy(**vis_options):
    __vis_options_assert(vis_options)
    _vis_options_vispy.update(vis_options)

def set_visoptions_vispy_default():
    global _vis_options_vispy
    _vis_options_vispy = __vis_options_vispy_default.copy()

def args_None2options(**args_dict):
    res_dict = dict()
    for key, val in args_dict.items():
        if key in _vis_options:
            if val is None:
                res_dict[key] = _vis_options[key]
            else:
                res_dict[key] = args_dict[key]
        elif key in __vis_options_vispy_default:
            if val is None:
                res_dict[key] = _vis_options_vispy[key]
            else:
                res_dict[key] = args_dict[key]
        else:
            raise ValueError(f"Invalid name of configuration is given: {key}\n"
                             f"A configuration name must be one of the followings:\n" + \
                             str(list(__vis_options_vispy_default))[1:-1], "\n",
                             str(list(_vis_options))[1:-1])
    return res_dict
            
def _get_figsize(rows: int, cols: int,
                 figsize: Union[None, Tuple[int, int]],
                 subfigsize: Union[None, int, Tuple[int, int]]
                ) -> Tuple[int, int]:
    # ========== Argument check ==========
    if not (isinstance(rows, int) and isinstance(cols, int)
            and rows > 0 and cols > 0):
        raise ValueError(f"Invalid arguments that must be positive integers: {rows=}, {cols=}")
    
    if figsize is None:
        # ========== `figsize` is determined based on `rows` and `cols` ==========
        if subfigsize is None:
            subfigsize = _vis_options_vispy['subfigsize']
        elif isinstance(subfigsize, int):
            subfigsize = (subfigsize, subfigsize)
        figsize = (subfigsize[0] * cols, subfigsize[1] * rows)
    else:
        # ========== `figsize` is given ==========
        if not subfigsize is None:
            raise ValueError(f"One of arguments `{figsize=}` and `{subfigsize=}` must be `None`.")
    return figsize


def gen_vispy_canvas() -> Tuple[vispy.scene.canvas.SceneCanvas,
                                vispy.scene.widgets.viewbox.ViewBox,
                                HelptextBuffer]:
    layout = visualize_layout.workspace
    if layout is None:
        canvas = vispy.scene.SceneCanvas(keys='interactive',
                                        bgcolor=_vis_options_vispy['bgcolor'],
                                        size=_vis_options_vispy['figsize'],
                                        show=True, resizable=True)
        view = canvas.central_widget.add_view()
        help_buffer = HelptextBuffer(None)
    else:
        layout = visualize_layout.workspace
        canvas = layout.canvas
        idx_grid = next(layout.idx_iter)
        view = layout.grid.add_view(row=idx_grid[0], col=idx_grid[1], border_color=layout.border_color)
        help_buffer = visualize_layout.workspace.help_buffer
    
    view.camera = 'arcball'
    view.camera.set_range(x=[-1., 1.])
    view.camera._quaternion = _vis_options_vispy['cam2world']
    view.camera.depth_value = 1.0
    view.camera.scale_factor = 2.75

    if not layout is None:
        if layout.camera is None:
            layout.camera = view.camera
        else:
            layout.camera.link(view.camera)
    return canvas, view, help_buffer

def gen_vispy_axes(parent):
    axes = vispy.scene.visuals.XYZAxis(parent=parent)
    axes.transform = vispy.scene.STTransform(scale=(2, 2, 2))

    # [NOTE] Issue for alpha values:
    # https://github.com/vispy/vispy/issues/2638
    axes.set_gl_state(preset='opaque')

    def func_toggle_visible():
        axes.visible = not axes.visible
    
    return axes, func_toggle_visible

def vispy_attach_title(canvas_view: Union[vispy.scene.SceneCanvas, vispy.scene.ViewBox],
                       text:        str,
                       size:        Optional[float] = None,
                       color:       Optional[str]   = None,
                       align:       Optional[Literal['top', 'center']] = 'top'):
    # ---------- Arguments ----------
    if size is None:  size  = _vis_options_vispy['title_size']
    if color is None: color = _vis_options_vispy['title_color']
    if not align in ['top', 'bottom']:
        raise ValueError(f"The parameter `align` must be either 'top' or 'center', but {align=} is given.")
    
    # ---------- Main ----------
    if isinstance(canvas_view, vispy.scene.SceneCanvas):
        parent = canvas_view.central_widget
    elif isinstance(canvas_view, vispy.scene.ViewBox):
        parent = canvas_view
    else:
        raise TypeError(f"{canvas_view.type = }")
    
    
    textObj = vispy.scene.Text(text, bold=True, font_size=size,
                               color=color, parent=parent)
    
    @canvas_view.events.resize.connect
    def func_resize(event):
        if align == 'top':
            pos_y = size
        else:
            pos_y = canvas_view.size[1]/2
        textObj.pos = (canvas_view.size[0]/2, pos_y)

class VisObj:
    def __init__(self, vertices, faces, texcoords):
        self.vertices = vertices
        self.faces = faces
        self.texcoords = texcoords

    @classmethod
    def from_file(cls, filename_obj: str):
        vertices, faces, _, texcoords = vispy.io.read_mesh(filename_obj)
        texcoords[:,1] = 1 - texcoords[:,1]
        return cls(vertices, faces, texcoords)
    
    def apply_rotation(self, rotation: ArrayLike) -> VisObj:
        ## [WARN NOTE] If det(rotation) != 1, wrong weight will be computed.
        rotation = rotation2quat(rotation).to_rotation_matrix.astype(np.float32)
        return VisObj(matmul_vec1d(rotation, self.vertices), self.faces.copy(), self.texcoords.copy())
        
class HelptextEnum(Enum):
    A_global_axes = "A: hide/show global axes"
    G_sphere_grids = "G: hide/show sphere grids"
    F_frame_field = "F: show x(, y(, z)) axes for the frame field"
    V_texture_mode = "V: texture/point cloud mode"
    NUM0_texture_mode_s0 = "0: texture/point cloud mode for s0 component"

class HelptextBuffer:
    header = "[Keyboard interface]"

    def __init__(self, workspace: Union[visualize_layout, None]):
        if (workspace is not None) and not isinstance(workspace, visualize_layout):
            raise TypeError(f"Invalid argument type: {type(workspace) = }")
        
        self.workspace = workspace
        self.buffer: list[HelptextEnum] = []
    
    def update(self, *text: Sequence[HelptextEnum]):
        self.buffer += [txt for txt in text if (txt not in self.buffer)]

        if self.workspace is None:
            self.print()
    
    def print(self):
        if len(self.buffer) > 0:
            print(HelptextBuffer.header)
            print("\n".join([txt.value for txt in self.buffer]))

class visualize_layout:
    """
    See also the function `gen_vispy_canvas`
    """
    workspace = None

    def __init__(self, rows: int, cols: int,
                 subfigsize: Optional[Union[int, Tuple[int, int]]] = None,
                 figsize: Optional[Tuple[int, int]] = None,
                 border_padding: Optional[float] = 0,#6,
                 border_color:   Optional[str] = None, #'gray'
                 show: Optional[bool] = True
                ):
        # ---------- Preprocess ----------
        # if figsize is None: figsize = _vis_options_vispy['figsize']
        figsize = _get_figsize(rows, cols, figsize, subfigsize)

        if not visualize_layout.workspace is None:
            raise RuntimeError(f"This constructor must be run in the `with visualize_layout(...) ...:` statement, "
                               "and nested statements are not allowed.")
        
        # ---------- Main ----------
        self.canvas = vispy.scene.SceneCanvas(keys='interactive',
                                              bgcolor=_vis_options_vispy['bgcolor'],
                                              size=figsize,
                                              show=True, resizable=True)
        self.grid = self.canvas.central_widget.add_grid()
        self.grid.padding = 6
        self.border_color = border_color
        self.idx_iter = np.ndindex(rows, cols)
        self.camera = None # initialized in `gen_vispy_canvas`
        self.show = bool(show)

        self.help_buffer = HelptextBuffer(self)

    def __enter__(self):
        visualize_layout.workspace = self
        return self.canvas
    
    def _exit(self):
        """
        See also `class:visualize_iter`
        """
        visualize_layout.workspace = None
        self.help_buffer.print()

        if self.show:
            if IPython.get_ipython() is None:
                self.canvas.show()
            else:
                IPython.display.display(self.canvas)
    
    def __exit__(self, type, value, traceback):
        self._exit()
    
    @classmethod
    def skip(cls, n: Optional[int] = 1):
        if visualize_layout.workspace is None:
            raise RuntimeError(f"This constructor must be run inside the `with visualize_layout(...) ...:` statement.")
        n = int(n)
        assert n >= 0, f"Invalid argument: {n = }"
        for _ in range(n):
            next(cls.workspace.idx_iter)

class visualize_iter:
    def __init__(self, data,
                 rows: Optional[int] = -1, cols: Optional[int] = -1,
                 subfigsize: Optional[Union[int, Tuple[int, int]]] = None,
                 figsize: Optional[Tuple[int, int]] = None,
                 border_color:   Optional[str] = None, #'gray'
                 show: Optional[bool] = True
                ):
        n = len(data)
        if rows == -1:
            if cols == -1:
                rows, cols = 1, n
            else:
                rows = n
        elif cols == -1:
            cols = n

        self.data = data
        self.layout = visualize_layout(rows, cols, subfigsize=subfigsize,
                                       figsize=figsize, border_color=border_color,
                                       show=show)
    
    def __iter__(self):
        self.layout.__enter__()
        self.iter = iter(self.data)
        return self
    
    def __next__(self):
        try:
            return next(self.iter)
        except StopIteration:
            self.layout._exit()
            raise

class visualize_iterprod:
    def __init__(self, data_r, data_c,
                 rows: Optional[int] = None,
                 cols: Optional[int] = None,
                 subfigsize: Optional[Union[int, Tuple[int, int]]] = None,
                 figsize: Optional[Tuple[int, int]] = None,
                 border_color:   Optional[str] = None, #'gray'
                 show: Optional[bool] = True
                ):
        if rows is None:
            rows = len(data_r)
        if cols is None:
            cols = len(data_c)
        self.data_r = data_r
        self.data_c = data_c
        self.layout = visualize_layout(rows, cols, subfigsize=subfigsize,
                                       figsize=figsize, border_color=border_color,
                                       show=show)
    def __iter__(self):
        self.layout.__enter__()
        self.iter = itertools.product(self.data_r, self.data_c)
        return self
    
    def __next__(self):
        try:
            return next(self.iter)
        except StopIteration:
            self.layout._exit()
            raise

    
# https://stackoverflow.com/questions/6028000/how-to-read-a-static-file-from-inside-a-python-package
__resource_dir = importlib.resources.files(resource)
# print(f"{type(__resource_dir) = }")
# print(f"{__resource_dir = }")
visCubeSphere = VisObj.from_file(__resource_dir/"cube-sphere-apply4.obj")
visUVSphere = VisObj.from_file(__resource_dir/"uv-sphere-32.obj")
visArrow = VisObj.from_file(__resource_dir/"arrow-8-radi12.obj")
visBiArrow = VisObj.from_file(__resource_dir/"biarrow-8-radi25.obj")
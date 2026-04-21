from typing import Sequence, Optional, Union, Literal, Callable
from tqdm import tqdm
from pathlib import Path
from time import time
import sys, argparse, shutil

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation as scipyRotation

import matplotlib as mpl
from matplotlib import colormaps
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import polarsh as psh
from utils import imshow, init_fig_or_ax, cube_persp_overlay, alpha_blend, take_roi, \
                  repr_dict, StokesField_resample, StokesField_grad, MaskCubemap
from reproduce_base import *



def imshow_comp(ax:      mpl.axes.Axes,
                img_stk: np.ndarray,
                s_idx:   int,
                vabs:    Union[None, float, Sequence[float]] = None,
                title:   Union[str] = None) -> mpl.image.AxesImage:
    assert img_stk.shape[2:] in [(3, 3), (3, 4)], f"{img_stk.shape = }"
    p = img_stk.shape[-1]
    assert s_idx in range(p), f"{s_idx = }"
    if hasattr(vabs, '__len__'):
        vabs = vabs[s_idx - 1]
    norm = mcolors.CenteredNorm() if vabs is None else mcolors.Normalize(-vabs, vabs)
    return imshow(ax, img_stk[..., s_idx], s_idx, norm, title)

def cubemask2image(mask: np.ndarray, # [6, edge, edge]
                   border_width: int,
                   border_color: Sequence[float]
                  ) -> np.ndarray: # [3*edge + 2*borderwidth, 4*edge + 2*borderwidth, 4(RGBA)]
    edge = mask.shape[1]
    assert mask.shape == (6, edge, edge)
    bd = border_width
    color = np.concatenate([np.asarray(border_color), (1,)], 0)

    image = np.full((3*edge+2*bd, 4*edge+2*bd, 4), (1, 1, 1, 0), dtype=float)
    image[edge:-edge, :] = color
    image[:, edge:2*edge+2*bd] = color

    mask_rgba = np.concatenate([mask[..., None] + np.zeros((3,)), np.ones(mask.shape + (1,))], -1)
    mask_rgba = psh.envmap_unfold(mask_rgba)
    inner = image[bd:-bd, bd:-bd, :]
    wh = mask_rgba[..., -1] == 1
    inner[wh] = mask_rgba[wh]
    return image


def fields2mat(stkF1: psh.StokesField, stkF2: psh.StokesField) -> np.ndarray[complex]:
    assert {stkF1.cod_type, stkF2.cod_type} == {psh.CodType.POLAR2}
    assert stkF1.SphGrid is stkF2.SphGrid
    res = np.zeros(stkF1.shape_chan + stkF2.shape_chan, dtype=complex)

    for itup in np.ndindex(stkF1.shape_chan):
        for jtup in np.ndindex(stkF2.shape_chan):
            res[*itup, *jtup] = stkF1.chan[itup].inner_comp(stkF2.chan[jtup])
    return res



task_list = [] # decorated methods in `ReproduceSY25` will be appended
class ReproduceSY25(ReproduceBase):
    """
    A class for scripts to reproduce [Yi et al. 2025]
    "Frame-Free Representation of Polarized Light for Resolving Stokes Vector Singularities" by
    Shinyoung Yi, Jiwoong Na, Seungmin Hwang, Inseung Hwang, and Min H. Kim
    (ACM Trans. Graph. Vol 44, Issue 6, No 177, 2025)
    https://dl.acm.org/doi/abs/10.1145/3763276
    """
    task_list = [] # decorated methods will be appended

    def __init__(self,
                 mode:         Literal['full', 'simple'],
                 remove_cache: bool,
                 indir:        Optional[Union[str, Path]] = "input",
                 outdir_base:  Optional[Union[str, Path]] = "reproduce_SIGA25",
                 log_file:     Optional[Union[str, Path]] = "log.txt"):
        # self.outdir_base = Path(outdir_base)
        # self.outdir_base.mkdir(exist_ok=True)
        super().__init__(outdir_base, log_file)

        mode = str(mode).lower()
        self.indir = Path(indir)
        assert self.indir.exists(), f"{indir = } does not exist."
        if mode == 'full':
            self.outdir_data = self.outdir_base / "output"
            self.outdir_fig = self.outdir_base / "figure"
        else:
            assert mode == 'simple'
            self.outdir_data = self.outdir_base / "output_simple"
            self.outdir_fig = self.outdir_base / "figure_simple"
        self.mode = mode
        
        
        self.outdir_fig.mkdir(exist_ok=True)
        log_path = self.outdir_base / log_file
        self.log = Log(log_path)
        
        self.done_list = [] # See the `self.task()` decorator
        self.log.print(f"# [ReproduceSY25] {mode=}\n"
                       f"# Data directory: {self.outdir_data}\n"
                       f"# Figure directory: {self.outdir_fig}\n"
                       f"# Log: {log_path}\n")
        
        if remove_cache:
            self.log.print("# Removing cached data...")
            if self.outdir_data.exists():
                n = len(list(self.outdir_data.iterdir()))
                shutil.rmtree(self.outdir_data)
                self.log.print(f"# {n} cached data files have been removed!\n")
            else:
                self.log.print(f"# No cached data file to remove exists!\n")
        self.outdir_data.mkdir(exist_ok=True)

        # ========== Parameters ==========
        self.cb2er_env_label = "sponza"
        self.cb2er_edge1 = 64
        self.cb2er_er_h = 1024 if self.mode == "full" else 256
        self.cb2er_edge2 = 256 if self.mode == "full" else 64
        
        self.stkF_gt_cb64 = psh.StokesField.from_cubeimage(
            psh.data_dir/f"{self.cb2er_env_label}_{self.cb2er_edge1}_s%d.exr"
        )

        self.__stkF_cb2er_dict = dict()

        if False:
            self.nvSH_type = 1
            self.cube_edge = 1024        if mode == 'full' else 64
            self.level = 15              if mode == 'full' else 5
            self.hw_er = (512, 1024)     if mode == 'full' else (64, 128)

            self.rotmat_simul_edge = 512 if mode == 'full' else 64
            self.level_rotmat = 15       if mode == 'full' else 5
            self.level_rotmat_show = 6   if mode == 'full' else 5
            self.rotvec_list = [[np.pi/2, 0, 0], [1, 2, 3]]

            self.level_recon = self.level_rotmat

            self.file_obj = self.indir / "buddha.obj"
            self.i_vert = 17650
            self.edge_vis = 256          if mode == 'full' else 64
            self.level_TPmat = 5

            self.level_conv = 100        if mode == 'full' else 50

            self.level_roteq = 7         if mode == 'full' else 5
            self.cod_type_roteq = psh.CodType.POLAR3
            self.file_brdf = self.indir / "SHMat_6_gold_ds1_L20_ISOBI2.npz"
            self.grid_level_roteq = 6    if mode == 'full' else 4
            # ========== Parameters end ==========

            with psh.Tictoc("* Read a polarized environment map: %.4f sec", file=[sys.stdout, self.log.file]):
                self.stkF_cube = psh.StokesField.from_cubeimage(psh.data_dir/f"sponza_{self.cube_edge}_s%d.exr")
            
            with psh.Tictoc("* Read a SHVec with high level for Figure 16: %.4f sec", file=[sys.stdout, self.log.file]):
                """
                Note that `self.shv_high` can also be reproduced in a similar way to `self.shv`.
                However we just use the precomputed file
                since it is just input data of the experiment described in Figure 16.
                """
                self.shv_high = psh.SHVec.from_npz_file(self.indir/"SHVec_sponza_1024_L100.npz")
        
    # def tictoc(self, name: str):
    #     return psh.Tictoc(f"* [Done] {name}: %.4f sec", f"* Compute {name}",
    #                       [sys.stdout, self.log.file])

    # def savefig(self, fig: mpl.figure.Figure, filename: str):
    #     fig_filename = self.outdir_fig / filename
    #     fig.savefig(fig_filename)
    #     for suffix in [".pdf", ".svg"]:
    #         fig.savefig(self.outdir_fig / (fig_filename.stem + suffix))
    #     self.log.print(f"* [Done] Save a figure {fig_filename}\n")
    
    def task(func: Callable):
        """
        Decorator to mark methods which will be executed by `self.run_all()`.
        """
        def wrapper(self, *args, **kargs):
            res = func(self, *args, **kargs)
            self.done_list.append(func.__name__)
            return res
        global task_list
        task_list.append(wrapper)
        return wrapper
    
    # def cached(self,
    #            filename:  str,
    #            data_type: Literal['numpy', 'Stokes image', 'StokesField er', 'StokesField cb'],
    #            name:      Optional[str] = None):
    #     """
    #     Decorator for cached evaluation
    #     Parameters:
    #         filename: str, file name for cached data without directory
    #     """
    #     assert data_type in DATATYPE_IO, f"{data_type = }"
    #     return psh.util.cached(self.outdir_data/filename, *DATATYPE_IO[data_type], tictoc=self.tictoc(name))

    @task
    def figure_5(self):
        # ---------- Common Parameters ----------
        N = 200
        angles = np.linspace(0, 2*np.pi, N, endpoint=False)
        Stk = [1, 0]

        # ---------- Functions ----------
        def show_s12_F(stkF: psh.StokesField, sphFF: psh.SphereFrameField, title: str, figsize=None, fig_or_ax=None) -> plt.Figure:
            fig, ax = init_fig_or_ax(fig_or_ax, figsize=figsize)

            stkC = stkF.wrt_SphFF(sphFF)
            for i in range(2):
                ax.plot(angles, stkC[..., i], label=f"$s_{i+1}$")
            ax.set_xlabel("Angle of motion")
            ax.set_ylabel("Stokes parameter")
            ax.set_title(title)
            plt.legend()
            return fig

        def show_s2l2(stkF: psh.StokesField, figsize=None, fig_or_ax=None) -> plt.Figure:
            fig, ax = init_fig_or_ax(fig_or_ax, figsize=figsize)

            stkC = stkF.s2l2repr("MIX")
            for i in range(10):
                ax.plot(angles, stkC[..., i], label=f"$r_{i}$")
            ax.set_xlabel("Angle of motion")
            ax.set_ylabel("S2L2 parameter")
            ax.set_title("S2L2 representation")
            plt.legend()
            return fig

        def report_all(F: np.ndarray, fig_or_ax: Optional[plt.Figure] = None) -> plt.Figure:
            sphFF = psh.SphereFrameField.from_frames(F)
            sphG = sphFF.SphGrid
            stkF = psh.StokesField(sphFF, np.broadcast_to(Stk, F.shape[:-2] + (2,)))

            if True:
                canvas = stkF.visualize()
                img= canvas.render()

            fig, axes = init_fig_or_ax(fig_or_ax, (16, 4), (1, 4))# (12, 4)

            axes[0].imshow(img)
            axes[0].set_axis_off()            

            show_s12_F(stkF, sphG.ThetaPhiFrameField(), r"Under $\theta\phi$ frame field", fig_or_ax=axes[1]);
            show_s12_F(stkF, sphG.TD17FrameField(), r"Under Duff's frame field", fig_or_ax=axes[2]);
            show_s2l2(stkF, fig_or_ax=axes[3]);
            return fig

        # ---------- Main ----------
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        '''
        See also Eq. (22) in [Yi et al. 2025]
        '''
        F = psh.rotz(np.pi/4) @ psh.roty(angles + np.pi/2)
        report_all(F, axes[0])

        F = np.concatenate([psh.roty(np.pi - angles[:N//2]),
                            psh.rotx(np.pi - angles[N//2:])])
        report_all(F, axes[1])

        fig.tight_layout()
        self.savefig(fig, "Figure 5.png")

    @task
    def figure_6(self):
        # ---------- Parameters ----------
        angle_deg = 30 # Max angle for the test, in degree units
        n_interp = 1000 if self.mode == "full" else 100
        n_rot = 100     if self.mode == "full" else 10

        # ---------- Functions ----------
        def stokes_interp(angle: float,
                          N: int,
                          R: np.ndarray,
                          repr_stk: Literal['as_s2l2', 'wrt_Ftp', 'wrt_Fcb', 'wrt_Fgeo', 'wrt_Ftd'],
                          renorm: bool
                         ) -> psh.StokesField:
            stkF2scalF, scalF2stkF = repr_dict[repr_stk]

            F1 = psh.roty(0)
            F2 = psh.roty(angle)
            stkF1 = psh.StokesField.from_delta(F1, [1, 0])
            stkF2 = psh.StokesField.from_delta(F2, [1, 0])
            

            alpha = np.linspace(0, 1, N)
            alpha_row = alpha[:, None]
            vec = (1-alpha_row) * F1[..., 2] + alpha_row * F2[..., 2]
            theta, _ = psh.vec2sph(vec)
            sphG = psh.SphereGrid("UNI", "RAD", theta, 0)
            sphFF = psh.SphereFrameField(sphG, psh.roty(theta))

            # ---------- Apply Rotation ----------
            stkF1 = stkF1.apply_rotation(R)
            stkF2 = stkF2.apply_rotation(R)
            sphFF = sphFF.apply_rotation(R)
            sphG = sphFF.SphGrid

            scalF1: psh.ScalarField = stkF2scalF(stkF1)
            scalF2: psh.ScalarField = stkF2scalF(stkF2)
            fval = (1-alpha_row) * scalF1.fval + alpha_row * scalF2.fval
            if renorm:
                assert 's2l2'in repr_stk
                vec_interp = (1-alpha_row) * stkF1.SphGrid.vec + alpha_row * stkF2.SphGrid.vec
                fval /= np.linalg.norm(vec_interp, 2, -1, keepdims=True)

            scalF = psh.ScalarField(sphG, fval)
            return scalF2stkF(scalF).to_SphFF(sphFF)
        
        def rotation_grid_fibonacci(N: int) -> np.ndarray:
            """
            Parameter
            ---------
            N: int
                Size parameter. The total number of rotataion matrices is `2*N**2`, not exactly `N`
            
            Return
            ------
            np.ndarray
                Shape `[2*N**2, 3, 3]`
            """
            rotvec = psh.fibonacci_sphere(2*N)[:, None, :] * np.linspace(0, np.pi, N, endpoint=False)[:, None]
            R = psh.rotvec2rot(rotvec.reshape(-1, 3))
            assert R.shape == (2*N**2, 3, 3)
            return R

        @self.cached(
            "Stokes_interp_rot_fibonacci-{repr_stk}{renorm}-Deg{angle_deg}Np{n_interp}-Nrot{n_rot}.npy",
            'numpy', 'Stokes_interp_rot_fibonacci'
        )
        def Stokes_interp_rot_fibonacci(angle_deg, n_interp, n_rot, repr_stk, renorm):
            Rs = rotation_grid_fibonacci(n_rot)
            res = np.empty((Rs.shape[0], n_interp, 2))
            for i, R in enumerate(Rs):
                stkF = stokes_interp(np.deg2rad(angle_deg), n_interp, R, repr_stk, renorm)
                res[i] = stkF.Stk
            return res
        
        def plot_data_interp(angle_deg, data_interp,
                            figsize=None, title=None, ylabel=False,
                            ylims=None, legend=False, fig_or_ax=None) -> plt.Figure:
            fig, axes = init_fig_or_ax(fig_or_ax, figsize, (2, 1))

            for i, (ax, data) in enumerate(zip(axes, psh.npunstack(data_interp))):
                x_range = np.linspace(0, angle_deg, n_interp)
                y_range = np.mean(data, 0)
                std_range = np.std(data, 0, ddof=1)
                ax.plot(x_range, y_range, label='mean')
                ax.fill_between(x_range, y_range-std_range, y_range+std_range, alpha=0.2, label='std.dev.')
                if ylims is not None:
                    ax.set_ylim(ylims[2*i:2*i+2])
                # ax.set_title(f"Stokes parameter $s_{i+1}$")
                ax.set_xlabel("angle (degree)")
                if ylabel:
                    ax.set_ylabel(f"$s_{i+1}$")

                hline_y = 0.0 if i else 1.0
                ax.axhline(hline_y, color='gray', linestyle='--')

                if i == 0 and legend:
                    ax.legend()

            # fig.tight_layout()
            if title is not None:
                if isinstance(fig_or_ax, (plt.Figure, mpl.figure.SubFigure)):
                    fig.suptitle(title, fontsize='small')
                else:
                    axes[0].set_title(title)
            return fig
        
        # ---------- Main ----------
        exp_config: list[str, bool, str] = [ # experiment configuration
            ('wrt_Ftp', False, r"$\theta\phi$-frame field"),
            ('wrt_Fcb', False, "Cubemap frame field"),
            ('wrt_Ftd', False, "[Duff 2017] frame field"),
            ('as_s2l2', False, "S2L2 (ours)"),
            ('as_s2l2', True, "S2L2-renormalized (ours)")
        ]
        n_exp = len(exp_config)
        assert n_exp == 5

        for repr_stk, renorm, _ in tqdm(exp_config, desc="Experiments", leave=False):
            Stokes_interp_rot_fibonacci(angle_deg, n_interp, n_rot, repr_stk, renorm);

        # ---------- Draw the Figure ----------
        figsize = (2 * 1.1, 3.75 * 1.25)
        ylims = [0.45, 1.2, -0.22, 0.22]

        fig, axes = plt.subplots(2, n_exp, figsize=(figsize[0]*n_exp, figsize[1]))
        for i_col, (repr_stk, renorm, title) in enumerate(tqdm(exp_config, desc="Experiments", leave=False)):
            flag_legend = ('s2l2' in repr_stk) and renorm
            data_interp = Stokes_interp_rot_fibonacci(angle_deg, n_interp, n_rot, repr_stk, renorm)
            plot_data_interp(angle_deg, data_interp, title=title, ylabel=(i_col==0),
                            figsize=figsize, ylims=ylims, legend = flag_legend, fig_or_ax=axes[:, i_col]);
        
        
        data_s2l2 = Stokes_interp_rot_fibonacci(30, n_interp, n_rot, 'as_s2l2', False)
        stddev = np.std(data_s2l2, 0, ddof=1).max() 
        axes[0, 3].annotate("std.dev. $\\le$%.2e" % stddev, xy=(0.05, 0.6),
                         xycoords='axes fraction',
                         color='blue', size=8)
        
        upper_bound = np.abs(data_s2l2[..., 1]).max()
        axes[1, 3].annotate("all values $\\le$%.2e" % upper_bound, xy=(0.05, 0.4),
                         xycoords='axes fraction',
                         color='blue', size=8)
        

        data_s2l2_renorm = Stokes_interp_rot_fibonacci(30, n_interp, n_rot, 'as_s2l2', True)
        stddev = np.std(data_s2l2_renorm, 0, ddof=1).max()
        upper_bound = np.abs(data_s2l2_renorm[..., 0] - 1).max()
        axes[0, 4].annotate("std.dev. $\\le$%.2e\n" % stddev +
                         "all values in $1\pm$%.2e" % upper_bound, xy=(0.05, 0.55),
                         xycoords='axes fraction',
                         color='blue', size=8)
        
        upper_bound = np.abs(data_s2l2_renorm[..., 1]).max()
        axes[1, 4].annotate("all values $\\le$%.2e" % upper_bound, xy=(0.05, 0.4),
                         xycoords='axes fraction',
                         color='blue', size=8)

        fig.suptitle(f"(averaged over {rotation_grid_fibonacci(n_rot).shape[0]} rotations)", y=-0.1)
        fig.tight_layout()
        self.savefig(fig, "Figure 6.png")
        

    @task
    def figure_8(self):
        # ---------- Parameters ----------
        env_name = "cathedral"
        edge = 1024 if self.mode == "full" else 256
        env_path = psh.data_dir/f"{env_name}_{edge}_s%d.exr"
        factor = 4

        size_pers = 256
        fov_deg = 15
        ZYZ_list = [(-20, 45, 0),
                    ( 50, 50, 0),
                    (-60, 50, 0)]

        figsize = (20, 20)
        # 'ol' stands for 'overlay'
        ol_margin = 10 if self.mode == "full" else 2.5
        ol_colors = [
            (0, 1, 1),
            (0, 1, 0),
            (1, 0, 1)
        ]
        cmap_values = [0.05, 0.1, 0.1]

        # ---------- Functions ----------
        @self.cached("downupsample_Stokes-{name}-x{factor}-{repr_stk}_s%d.exr", 'StokesField cb')
        def downupsample_Stokes(stkF:        psh.StokesField,
                                name:        str,
                                factor:      int,
                                repr_stk:    Literal['as_s2l2C', 'as_s2l2R', 'wrt_Ftp', 'wrt_Fcb', 'wrt_Fgeo', 'wrt_Ftd'],
                            ) ->          psh.StokesField:
            # ---------- Preprocessing ----------
            sphG = stkF.SphGrid
            shape_chan = stkF.shape_chan
            flag_pad = True
            assert stkF.SphFF is sphG.CubemapFrameField()

            # ---------- Main ----------
            assert isinstance(sphG, psh.SphereGridCube)
            sphG_down = psh.SphereGridCube(sphG.edge//factor)

            stkF2scalF, scalF2stkF = repr_dict[repr_stk]
            scalF_i: psh.ScalarField = stkF2scalF(stkF)

            fval_down = sphG_down.downsample_fval(scalF_i.fval)
            scalF_down = psh.ScalarField(sphG_down, fval_down)
            scalF_downup = scalF_down.resample_on(sphG, pad_spherical=flag_pad)
            stkF_f: psh.StokesField = scalF2stkF(scalF_downup)
            return stkF_f.to_SphFF(stkF.SphFF)
        
        @self.cached("{name}_s%d.exr", "Stokes image")
        def StokesField_resample_persp(stkF:psh.StokesField, sphFF_pers: psh.SphereFrameField,
                                       name: str) -> np.ndarray:
            sphG_pers = sphFF_pers.SphGrid
            assert isinstance(sphG_pers, psh.SphereGridPersp)

            stkC_pers = stkF.wrt_SphFF(stkF.SphGrid.PerspectiveFrameField(sphG_pers.to_world[:, 1]))
            scalF_i = psh.ScalarField(stkF.SphGrid, stkC_pers)
            scalF_f = scalF_i.resample_on(sphG_pers)
            return scalF_f.fval
        
        # ---------- Preprocess ----------
        to_world_list = [
            scipyRotation.from_euler('ZYZ', ZYZ, degrees=True).as_matrix()
            for ZYZ in ZYZ_list
        ]

        # ---------- Main ----------
        stkF_ref = psh.StokesField.from_cubeimage(env_path)

        fig = plt.figure(figsize=(figsize))
        sf_list = fig.subfigures(2, 1)
        axes = sf_list[0].subplots(1, 2)
        for i, ax in enumerate(axes):
            img = stkF_ref.image[..., 0]
            if i == 1:
                for to_world, color in zip(to_world_list, ol_colors):
                    ol_img = cube_persp_overlay(stkF_ref.SphGrid, fov_deg, to_world, ol_margin, color)
                    img = alpha_blend(ol_img, img)

            ax.imshow(np.clip(img, 0, 1) ** (1/2.2))
            ax.set_axis_off()

        axes = sf_list[1].subplots(3, 5)
        
        for i, repr_stk in enumerate(['wrt_Fcb', 'as_s2l2']):
            stkF_curr = downupsample_Stokes(stkF_ref, f"{env_name}{edge}",factor, repr_stk)
            for j, (to_world, vmax) in enumerate(zip(to_world_list, cmap_values)):
                sphFF_persp = psh.SphereFrameField.from_persp(size_pers, size_pers, fov_deg, to_world)
                name = f"Persp{size_pers}-pose{j}-from-{env_name}{edge}-x{factor}-{repr_stk}"
                stkC_pers = StokesField_resample_persp(stkF_curr, sphFF_persp, name)

                i_col_range = range(0, 3) if i == 0 else range(3, 5)
                # 0:s0 1:s1 2:s2
                #      3:s1 4:s2
                for i_col in i_col_range:
                    if i_col == 0:
                        img = np.clip(stkC_pers[..., 0], 0, 1) ** (1/2.2)
                        axes[j, i_col].imshow(img)
                    else:
                        if i_col in [1, 3]:
                            img = stkC_pers[..., 1]
                        else:
                            img = stkC_pers[..., 2]
                        img = psh.rgb2gray(img)
                        im = axes[j, i_col].imshow(img, cmap='seismic',
                                                   vmin=-vmax, vmax=vmax)

                    axes[j, i_col].set_axis_off()

                    if i_col == 4:
                        plt.colorbar(im, ax=axes[j, :].ravel())
        
        title_list = [
            "$s_0$",
            r"$s_1$ (w.r.t. $\vec{\mathbf{F}}_{\mathrm{cube}}$)",
            r"$s_2$ (w.r.t. $\vec{\mathbf{F}}_{\mathrm{cube}}$)",
            r"$s_1$ (our S2L2)",
            r"$s_2$ (our S2L2)"
        ]
        for i_col, title in enumerate(title_list):
            axes[2, i_col].set_title(title, y=-0.2)

        self.savefig(fig, "Figure 8")

    @property
    def scalF_lpgt_er(self) -> psh.ScalarField:
        if not hasattr(self, '__scalF_lpgt_er'):
            scalF_lpgt_cb1024 = psh.ScalarField.from_cubeimage(
                self.indir/"sponza_1024_linear_polarizer_vertical.exr"
            )

            er_h = self.cb2er_er_h
            sphG_er = psh.SphereGridEquirect(er_h, 2*er_h)
            erpath = f"sponza_1024_linear_polarizer_vertical-to-er{er_h}.exr"
            self.__scalF_lpgt_er: psh.ScalarField = self.cached(erpath, 'ScalarField er')(
                lambda: scalF_lpgt_cb1024.resample_on(sphG_er)
            )()
        return self.__scalF_lpgt_er
    
    def stkF_cb2er(self, repr_stk: str) -> psh.StokesField:
        assert repr_stk in repr_dict.keys(), f"Invalid argument: {repr_stk = }"

        env_label = self.cb2er_env_label
        edge1 = self.cb2er_edge1
        er_h = self.cb2er_er_h
        sphG_er = psh.SphereGridEquirect(er_h, 2*er_h)

        cache_file = f"Cube2Equirect_{env_label}{edge1}-er{er_h}""_{repr_stk}_s%d.exr"

        if repr_stk not in self.__stkF_cb2er_dict.keys():
            self.__stkF_cb2er_dict[repr_stk] = self.cached(
                cache_file, 'StokesField er'
            )(StokesField_resample)(
                self.stkF_gt_cb64, sphG_er, repr_stk
            )
        return self.__stkF_cb2er_dict[repr_stk]


    @task
    def figure_9(self):
        # ---------- Parameters ----------
        env_label = self.cb2er_env_label
        edge1 = self.cb2er_edge1
        er_h = self.cb2er_er_h

        repr_stk_list = ['wrt_Fpt', 'as_s2l2']

        roi1 = (114, 768, 256, 256) if self.mode == "full" else (29, 192, 64, 64)
        roi2 = (0, 720, 300, 300) if self.mode == "full" else (0, 180, 75, 75)
        vmax = 1.0
        
        # ---------- Load Data & Initialize ----------
        sphG_er = psh.SphereGridEquirect(er_h, 2*er_h)
        scalF_lpgt_er = self.scalF_lpgt_er

        fig = plt.figure(figsize=(20, 24))
        sf_list = fig.subfigures(5, 1)
        norm = mcolors.Normalize(-vmax, vmax)

        # ---------- Compute ----------
        if False:
            @self.cached(f"Cube2Equirect_{env_label}{edge1}-er{er_h}""_{repr_stk}_s%d.exr", 'StokesField er')
            def cube2er(stkF_init: psh.StokesField, repr_stk: str) -> psh.StokesField:
                return StokesField_resample(stkF_init, sphG_er, repr_stk)

            stkF_f_list: list[psh.StokesField] = [
                cube2er(self.stkF_gt_cb64, repr_stk) for repr_stk in repr_stk_list
            ]
        cache_file = f"Cube2Equirect_{env_label}{edge1}-er{er_h}""_{repr_stk}_s%d.exr"
        stkF_f_list: list[psh.StokesField] = [
            self.cached(cache_file, 'StokesField er')(StokesField_resample)(
                self.stkF_gt_cb64, sphG_er, repr_stk
            ) for repr_stk in repr_stk_list
        ]
        # ---------- Figure 9(a) ----------
        axes = sf_list[0].subplots(1, 3)
        img_list = [
            self.stkF_gt_cb64.image[..., 0],
            stkF_f_list[0].s0()[::-1, ::-1],
            scalF_lpgt_er.fval[::-1, ::-1]
        ]
        for ax, img in zip(axes, img_list):
            ax.imshow(np.clip(img, 0, 1)**(1/2.2))
            ax.set_axis_off()
        sf_list[0].suptitle("(a) Overall workflow description with GT images",
                            y=-0.1)
        
        # ---------- Figure 9(b) ----------
        title_list = [
            r"Under $\theta\phi$-frame field",
            "Under S2L2 representation (Ours)"
        ]
        for i, (stkF, subfig, title) in enumerate(zip(stkF_f_list, sf_list[1:3], title_list)):
            axes = subfig.subplots(1, 5, width_ratios=[2, 2, 1, 1, 1])
            s1, s2 = psh.npunstack(stkF.image[..., 1:3], -1)

            # s1 and s2 images
            img_list = [s1, s2, take_roi(s1, roi1)]
            for ax, img in zip(axes[:3], img_list):
                im = ax.imshow(psh.rgb2gray(img[::-1, ::-1]), norm=norm)
                ax.set_axis_off()
            plt.colorbar(im, ax=axes[:3], shrink=0.4)

            # (s1, s2) plot along the top row of the image
            def plot_top(axes, stkComp, bd = None):
                gray= psh.rgb2gray(stkComp, axis=-2)
                w = gray.shape[1]

                # cbar = colormaps['hsv'](np.linspace(0, 1, w))
                c = np.linspace(0, 2*np.pi, w)
                m = w // 2
                norm = mcolors.Normalize(0, 2*np.pi)
                for i_ax in range(2):
                    ax = axes[i_ax]
                    i = m*i_ax
                    f = m*(i_ax+1)
                    if i_ax == 0:
                        c_half = c[:w//2]
                    else:
                        c_half = c[w//2:]
                    # sc = ax.scatter(*gray[-1, i:f, 1:3].T, c=cbar[i:f,:], s=2)
                    sc = ax.scatter(*gray[-1, i:f, 1:3].T, c=c_half, s=2,
                                    cmap='hsv', norm=norm)
                    ax.set_aspect('equal')
                    if bd is not None:
                        ax.set_xbound(-bd, bd)
                        ax.set_ybound(-bd, bd)
                plt.colorbar(sc, ax=axes, shrink=0.4)
                return fig
            plot_top(axes[3:], stkF.image, bd=4.3)

            if i == 0:
                subfig.suptitle(title, y=-0.05)
            else:
                axes[0].set_title("$s_1$", y=-0.15)
                axes[1].set_title("$s_2$", y=-0.15)
                axes[2].set_title("($s_1$, close up)", y=-0.15)
                axes[3].set_title("Top row of equirect. image", loc="left", y=-0.3)
                subfig.suptitle(title +
                                "\n(b) Resample to equirectangular image under each Stokes representation",
                                y=-0.05)

        # ---------- Figure 9(c) ----------
        img_list = [
            scalF_lpgt_er.fval,
            (stkF_f_list[0].s0() - stkF_f_list[0].s1())/2,
            (stkF_f_list[1].s0() - stkF_f_list[1].s1())/2,
        ]

        axes = sf_list[3].subplots(1, 3)
        title_list = ["GT", r"$\theta\phi$-frame field", "Ours"]
        for i, (img, title, ax) in enumerate(zip(img_list, title_list, axes)):
            img_roi = take_roi(img, roi2)
            if i == 0:
                title = f"{title} (RMSE)"
                gt_roi = img_roi
            else:
                rmse = psh.rms(img_roi - gt_roi)
                title = f"{title} ({rmse:.4f})"
            ax.imshow(np.clip(img_roi[::-1, ::-1], 0, 1) ** (1/2.2))
            ax.set_axis_off()
            ax.set_title(title, y=-0.15)
        
        axes = sf_list[4].subplots(1, 3)
        title_list = [
            "GT",
            r"Under $\theta\phi$-frame field",
            "Under S2L2 representation (Ours)"]
        for i, (img, title, ax) in enumerate(zip(img_list, title_list, axes)):
            if i == 0:
                title = f"{title} (RMSE)"
                gt = img
            else:
                rmse = psh.rms(img - gt)
                title = f"{title} ({rmse:.4f})"
            ax.imshow(np.clip(img[::-1, ::-1], 0, 1) ** (1/2.2))
            ax.set_axis_off()
            ax.set_title(title, y=-0.15)
        sf_list[4].suptitle(
            "(c) Simulate image intensity through a longitudinal polarizer", y=-0.05)

        self.savefig(fig, "Figure 9.png")


    @task
    def figure_10(self):
        # ---------- Parameters ----------
        er_h = self.cb2er_er_h
        levels = [5, 15, 25] if self.mode == 'full' else [3, 6, 9]

        # ---------- Initialize ----------
        stkF1 = self.stkF_gt_cb64
        sphG2 = psh.SphereGridEquirect(er_h, 2*er_h)
        sphFF2_pt = sphG2.PhiThetaFrameField()

        # ---------- Main ----------
        stkF_list = []
        time_list = []

        # spherical-numba JIT compilation
        psh.StokesField.from_SHCoeff(stkF1.SHCoeff(3, "MIX"), sphFF2_pt)
        
        for level in levels:
            t0 = time()
            shv = stkF1.SHCoeff(level, "MIX")
            stkF_list.append(psh.StokesField.from_SHCoeff(shv, sphFF2_pt))
            time_list.append(time() - t0)

        t0 = time()
        stkF_list.append(StokesField_resample(stkF1, sphG2, 'as_s2l2'))
        time_list.append(time() - t0)

        # ---------- Figure 10 ----------
        title_list = [
            f"PSH [Yi et al. 2024] $l<{level}$"
            for level in levels
        ] + ["S2L2 (Ours)"]

        fig, axes = plt.subplots(2, 2, figsize=(10, 6))
        axlb = "abcd"
        for i, (ax, stkF, t, title) in enumerate(zip(axes.ravel(), stkF_list, time_list, title_list)):
            img = (stkF.s0() - stkF.s1())/2
            ax.imshow(np.clip(img[::-1, ::-1], 0, 1) ** (1/2.2))
            ax.set_axis_off()

            rmse = psh.rms(img - self.scalF_lpgt_er.fval)
            ax.set_title(f"({axlb[i]}) {title}\n"
                         f"(RMSE {rmse:.4f} / Time {t:.2f} s)",
                         y = -0.25)
        
        fig.suptitle("(Computation time may vary depending on the execution environment.)",
                     fontsize=8)
        self.savefig(fig, "Figure 10.png")

        

    @task
    def figure_11(self):
        # ---------- Parameters ----------
        env_label = "sponza"
        edge1 = self.cb2er_edge1
        er_h = self.cb2er_er_h
        edge2 = self.cb2er_edge2

        roi1 = (256, 0, 256, 256)  if self.mode == 'full' else (64, 0, 64, 64)
        roi2 = (334, 78, 100, 100) if self.mode == 'full' else (83, 19, 25, 25)

        # ---------- Compute ----------
        stkFcb_gt = psh.StokesField.from_cubeimage(psh.data_dir/f"{env_label}_{edge2}_s%d.exr")
        sphG = stkFcb_gt.SphGrid
        cached_file = f"Cube2Equirect2Cube_{env_label}{edge1}-er{er_h}-cb{edge2}""_{repr_stk}_s%d.exr"
        stkFcb_list = [
            self.cached(
                cached_file, "StokesField cb", "StokesField Cube2Equirect2Cube"
            )(StokesField_resample)(
                self.stkF_cb2er(repr_stk), sphG, repr_stk
            )
            for repr_stk in ['wrt_Fpt', 'as_s2l2']
        ]
        stkFcb_list = [stkFcb_gt] + stkFcb_list

        # ---------- Figure 11 ----------
        title_list = ["$s_1$ parameter", "($s_1$, close up)", "$s_2$ parameter"]
        coltitle_list = ["GT", r"Under $\theta\phi$ frame field", "Under S2L2 (ours)"]
        
        bcd = "bcd"
        vmax_list = [1.0, 10, 0.1]

        fig = plt.figure(figsize=(12, 13))
        sf_list = fig.subfigures(3, 1)

        data_list = [
            np.array([[take_roi(psh.rgb2gray(stkF.image[..., :3, 1]), roi1) for stkF in stkFcb_list]]),
            np.array([[take_roi(psh.rgb2gray(stkF.image[..., :3, 1]), roi2) for stkF in stkFcb_list]]),
            np.array([[take_roi(psh.rgb2gray(stkF.image[..., :3, 2]), roi1) for stkF in stkFcb_list]])
        ]
        for i, (subfig, data, title, vmax) in enumerate(zip(sf_list, data_list, title_list, vmax_list)):
            psh.matmatshow(data, 0, 1, cmap='seismic',
                           norm=mcolors.CenteredNorm(0, vmax), fig=subfig)
            if i != 1:
                for j, (ax, coltitle) in enumerate(zip(subfig.axes, coltitle_list)):
                    if j == 0:
                        rmse_text = "(RMSE)"
                    else:
                        pidx = 1 if i == 0 else 2
                        diff_img = take_roi(stkFcb_list[j].image[..., :3, pidx] - stkFcb_list[0].image[..., :3, pidx], roi1)
                        rmse_text = f"({psh.rms(diff_img):.4f})"
                    
                    if i < 2:
                        title_full = rmse_text
                    else:
                        title_full = f"{coltitle} {rmse_text}"
                    ax.set_title(title_full, y=-0.1)
            
            subfig.suptitle(f"({bcd[i]}) {title}", y=0.05)
        
        # fig.tight_layout()
        self.savefig(fig, "Figure 11.png")
    
    @task
    def figure_12(self):
        edge = 1024 if self.mode == 'full' else 256
        envlabel_list = ['sponza', 'cathedral', 'bathroom']

        # ========== Initialize ==========
        mask = MaskCubemap(edge)
        
        def rgb2gray(img:  Union[np.ndarray, psh.ScalarField],
                    axis: Optional[int] = -1
                    ) ->   Union[np.ndarray, psh.ScalarField]:
            if isinstance(img, np.ndarray):
                assert img.shape[axis] == 3
                img = np.moveaxis(img, axis, -1)
                w_rgb = [0.299, 0.587, 0.114]
                return (img * w_rgb).sum(-1)
            elif isinstance(img, psh.ScalarField):
                return psh.ScalarField(img.SphGrid, rgb2gray(img.fval, axis))
            else:
                raise TypeError()

        fig = plt.figure(figsize=(16, 16))
        sf_list = fig.subfigures(2, 1, height_ratios=[3, 1])
        grad_names = [
            r"$s_{1:2}$ w.r.t. ${\vec{\mathbf{F}}}_{\mathrm{cube}}$",
            "$r_{1:11}$",
            r"$s_{1:2}$ from S2L2",
        ]
        legend_list_for_bar = [
            "$s_0$",
            grad_names[0],
            grad_names[2],
            grad_names[1],
        ]

        # ========== Main ==========
        for i, envmap_label in enumerate(envlabel_list):
            envmap_file = f"{envmap_label}_{edge}_s%d.exr"
            stkF = psh.StokesField.from_cubeimage(psh.data_dir/envmap_file)
            sphG = stkF.SphGrid
            sphFF = stkF.SphFF

            scalF_grad_list = [
                StokesField_grad(stkF, repr_stk)
                for repr_stk in ['FF', 's2l2']
            ]
            stkF_grad_s2l2 = psh.StokesField.from_s2l2_ScalarField(scalF_grad_list[1])
            scalF_grad_s2l2 = psh.ScalarField(sphG, stkF_grad_s2l2.wrt_SphFF(sphFF))
            scalF_grad_list.append(scalF_grad_s2l2)
            
            scalF_gradgray_list: list[psh.ScalarField] = [
                rgb2gray(scalF, -3) for scalF in scalF_grad_list
            ]
            fval_list_for_bar = [
                scalF_gradgray_list[0].fval[..., 0:1],
                scalF_gradgray_list[0].fval[..., 1:3],
                scalF_gradgray_list[2].fval[..., 1:3],
                scalF_gradgray_list[1].fval[..., 1:-1]
            ]

            # ========== Figure 12(a) imshow ==========
            if i == 0:
                quiv_gap = 100 if self.mode == 'full' else 25
                x_sample = np.arange(quiv_gap, edge*4, quiv_gap)
                y_sample = np.arange(quiv_gap, edge*3, quiv_gap)
                idx1 = 9 #if self.mode == 'full' else 7
                idx2 = 19 #if self.mode == 'full' else 15
                x_sample[idx1] = edge;
                x_sample[idx2] = 2*edge-1;
                y_sample[idx1] = edge;
                y_sample[idx2] = 2*edge-1;
                xv, yv = np.meshgrid(x_sample, y_sample)
                xv = xv.reshape(-1)
                yv = yv.reshape(-1)

                mask_cubemap_sample = ((xv >= edge) & (xv < edge*2)) | ((yv >= edge) & (yv < edge*2))

                img = rgb2gray(stkF.image[..., :3, :], -2)

                axes = sf_list[0].subplots(2, 2)
                for legend, fval, ax_col in zip(legend_list_for_bar[1:3], fval_list_for_bar[1:3], psh.npunstack(axes, -1)):
                    legend = " ".join(legend.split(" ")[1:])
                    gradient_gamma = np.sign(fval) * np.power(np.abs(fval), (1.0/2.2))
                    gradient_gamma = psh.envmap_unfold(gradient_gamma)

                    gradient_gamma_sample = gradient_gamma[y_sample][:,x_sample].reshape([-1,2,2])

                    for si, ax in zip([1, 2], ax_col):
                        ax.imshow(img[:,:,si],cmap='seismic', vmin=-0.1, vmax=0.1)
                        # plt.colorbar()
                        ax.set_axis_off()
                        ax.set_title(f'Gradient of $s_{si}$ {legend}')
                        ax.quiver(xv[mask_cubemap_sample], yv[mask_cubemap_sample],
                                gradient_gamma_sample[mask_cubemap_sample][:,0,si-1],gradient_gamma_sample[mask_cubemap_sample][:,1,si-1],
                                scale=10);
                sf_list[0].suptitle("(a) Gradient image of Stokes vector components")


            # ========== Figure 12(b) bars ==========
            data_dict = {
                "Boudnary": [],
                '1px away': []
            }
            for fval in fval_list_for_bar:
                for mask_nd, mask_name in zip([mask.bd_stack, mask.bd1px_stack],
                                              ["Boudnary", '1px away']):
                    stat = np.linalg.norm(fval[mask_nd], axis=(-1, -2))
                    data_dict[mask_name].append(np.std(stat))
            
            x = np.arange(len(legend_list_for_bar))  # the label locations
            width = 0.33  # the width of the bars
            multiplier = 0

            ax = sf_list[1].add_subplot(1, 3, i+1)

            for attribute, measurement in data_dict.items():
                offset = width * multiplier
                rects = ax.bar(x + offset, measurement, width, label=attribute)
                ax.bar_label(rects, fmt='%.4f', padding=3, size='x-small')
                multiplier += 1

            # Add some text for labels, title and custom x-axis tick labels, etc.
            ax.set_title(envmap_label.capitalize())
            ax.set_xticks(x + width/2, legend_list_for_bar)
            if i == 0:
                ax.set_ylabel('Standard deviation')
                ax.legend(loc='upper right')
            # ax.set_ylim(0, 0.2);
        
        sf_list[1].suptitle("(b) Standard deviation of the gradient")
        self.savefig(fig, "Figure 12.png")


    @task
    def figure_S1(self):
        # ========== Parameters ==========
        N = 1000 if self.mode == 'full' else 50
        angle = 0.1 if self.mode == 'full' else 1
        N_stkcomp = 4
        N_angle = 10 # (d) only
        repr_list = ['wrt_Ftp', 'wrt_Ftd', 'as_s2l2']

        x_range = [0, 2] if self.mode == 'full' else [0, 2]
        title_list = [
            r"$\theta\phi$ frame field",
            "[Duff' 17] frame field",
            "Our S2L2"
        ]

        # ========== Initialize figure ==========
        fig = plt.figure(figsize=(21, 4))
        sf_list = fig.subfigures(1, 2)

        # ========== Figure S1(b) ==========
        @self.cached("Stokes_small_perturb_dist-{N}x{N_stkcomp}-Rot{angle}.npy", 'numpy',
                     name="Stokes_small_perturb_dist")
        def Stokes_small_perturb_dist(N, N_stkcomp, angle, repr_list):
            sphG = psh.SphereGridFibonacci(N)
            Stk = np.exp(np.linspace(0, 2*np.pi, N_stkcomp, endpoint=False) * 1j)
            shape = (N, N_stkcomp)
            Stk = np.broadcast_to(psh.comp2vec(Stk), shape + (2,))
            stkF = psh.StokesField(psh.SphereGrid(psh.DomType.UNI, sphG.ang_type,
                                                np.broadcast_to(sphG.theta_grid[:,None], shape),
                                                np.broadcast_to(sphG.phi_grid[:,None], shape)).ThetaPhiFrameField(),
                                Stk)

            rotvec = sphG.vec * angle

            repr_init: list[np.ndarray] = [
                repr_dict[repr_type][0](stkF).fval for repr_type in repr_list
            ]

            stat = np.zeros((len(repr_init),) + shape)
            for i, R in enumerate(tqdm(rotvec)):
                stkF_rot = stkF.apply_rotation(R)
                for repr_type, val_init, stat_curr in zip(repr_list, repr_init, stat):
                    val_rot = repr_dict[repr_type][0](stkF_rot).fval
                    dist = np.linalg.norm(val_init - val_rot, 2, -1)
                    stat_curr[:] = np.maximum(stat_curr, dist)
            return stat
        
        stat = Stokes_small_perturb_dist(N, N_stkcomp, angle, repr_list)
        size = N*N_stkcomp
        axes = sf_list[0].subplots(1, 3)
        for i, (stat_curr, ax, title) in enumerate(zip(stat, axes, title_list)):
            ax.hist(stat_curr.ravel(), bins = 20, range=x_range, weights=np.full(size, 100/size))
            ax.set_ybound([0, 100])
            ax.set_title(title)
            if i == 0:
                ax.set_xlabel(r"$\max_{\vec{R}} d\left(\overset{\leftrightarrow}{s}, {\vec R}_{\mathcal S}\overset{\leftrightarrow}{s}\right)$",
                              size=8)
                ax.set_ylabel(r"Percentage ($\%$)")
            elif i == 2:
                center = stat_curr.mean()
                dev = np.abs(stat_curr - center).max()
                ax.annotate("all values are in\n"
                            "$%.2f\\pm %.2e$" % (center, dev),
                            xy=(0.3, 0.6), xycoords='axes fraction',
                            color='red', size=8)
        
        sf_list[0].suptitle("(b) Histogram of distances at each representation")

        # ========== Figure S1(d) ==========
        

        def pairwise_distance(stkF:      psh.StokesField, # [*g, p]
                              repr_type: str
                             ) ->        np.ndarray: # [|*g|, |*g|]
            assert stkF.shape_chan == ()
            val = repr_dict[repr_type][0](stkF).fval.reshape(np.prod(stkF.shape_grid), -1)
            return np.linalg.norm(val - val[:, None, :], 2, -1)

        @self.cached("Stokes_rot_inv_err-{N}x{N_stkcomp}-Rot{N_angle}.npy", 'numpy',
                     name="Stokes_rot_inv_err")
        def Stokes_rot_inv_err(N, N_stkcomp, N_angle, repr_list):
            sphG = psh.SphereGridFibonacci(N)
            Stk = np.exp(np.linspace(0, 2*np.pi, N_stkcomp, endpoint=False) * 1j)
            shape = (N, N_stkcomp)
            Stk = np.broadcast_to(psh.comp2vec(Stk), shape + (2,))
            stkF = psh.StokesField(psh.SphereGrid(psh.DomType.UNI, sphG.ang_type,
                                                np.broadcast_to(sphG.theta_grid[:,None], shape),
                                                np.broadcast_to(sphG.phi_grid[:,None], shape)).ThetaPhiFrameField(),
                                Stk)
            
            rotvec = sphG.vec[:,None,:] * np.linspace(0, 2*np.pi, N_angle, endpoint=False)[:,None]
            rotvec = rotvec.reshape(-1, 3)

            distpair_init = np.array([pairwise_distance(stkF, repr_type) for repr_type in repr_list])

            stat = np.zeros(distpair_init.shape)
            for i, R in enumerate(tqdm(rotvec)):
                stkF_rot = stkF.apply_rotation(R)
                for repr_type, dp_init_curr, stat_curr in zip(repr_list, distpair_init, stat):
                    distpair_curr = pairwise_distance(stkF_rot, repr_type)
                    stat_curr[:] = np.maximum(stat_curr, np.abs(distpair_curr - dp_init_curr))
            return stat
        
        stat = Stokes_rot_inv_err(N, N_stkcomp, N_angle, repr_list)

        size = N*N_stkcomp
        I, J = np.mgrid[:size, :size]
        mask = I < J
        size_mask = mask.sum()

        axes = sf_list[1].subplots(1, 3)
        for i, (ax, title) in enumerate(zip(axes, title_list)):
            ax.hist(stat[i, mask], bins = 20, range=x_range,
                    weights=np.full(size_mask, 100/size_mask))
            ax.set_ybound([0, 100])
            ax.set_title(title)
            if i == 0:
                xlabel = r"$\max_{\vec{R}}" + \
                     r"\left| d\left({\vec R}_{\mathcal S}\overset{\leftrightarrow}{s}, {\vec R}_{\mathcal S}\overset{\leftrightarrow}{t}\right)" + \
                     r" - d\left(\overset{\leftrightarrow}{s}, \overset{\leftrightarrow}{t}\right) \right|$"
                ax.set_xlabel(xlabel, size=8)
                ax.set_ylabel(r"Percentage ($\%$)")
            elif i == 2:
                ub = stat[i].max()
                ax.annotate("all values are \n$\\le%.2e$" % ub,
                            xy=(0.3, 0.6), xycoords='axes fraction',
                            color='red', size=8)
        
        sf_list[1].suptitle("(d) Histogram of rotation invariance error "
                            "for each representation")

        # ========== Finish ==========
        # fig.tight_layout()
        self.savefig(fig, "Figure S1.png")

    @task
    def figure_S2(self):
        # ========== Parameters ==========
        envlabel = "bathroom"
        edge = 1024 if self.mode == "full" else 64
        usamp = 4 if self.mode == "full" else 2

        # ========== Initialize ==========
        map_names = [
            "Equirectangular",
            "Cube",
            "Mirror ball\n(chrome ball)",
            "Octahedron",
            "Hemispheres"
        ]
        alpha_idx = "abcde"

        # ========== Compute ==========
        scalF = psh.ScalarField.from_cubeimage(psh.data_dir/f"{envlabel}_{edge}_s0.exr")
        
        sphG_list = [
            psh.SphereGridEquirect(edge, 2*edge),
            None, # NOTE It will be skipped, since `psh.SphereGridCube(edge) is scalF.SphGrid`
            psh.SphereGridMirrorball(edge),
            psh.SphereGridOctahedron(edge),
            psh.SphereGridHemispheres(edge)
        ]
        
        fig, axes = plt.subplots(1, 5, figsize=(30, 4))
        for i, (sphG, map_name, ax) in enumerate(zip(sphG_list, map_names, axes)):
            if i == 1:
                scalF_curr = scalF
            else:
                scalF_curr = scalF.resample_on(sphG, usamp)
            
            img = scalF_curr.image
            if i == 0:
                img = img[::-1, ::-1]

            ax.imshow(np.clip(img, 0, 1) ** (1/2.2))
            ax.set_axis_off()
            ax.set_title(f"({alpha_idx[i]}) {map_name}")

        self.savefig(fig, "Figure S2.png")

    
    @task
    def figure_S3(self):
        # ========== Parameters ==========
        envlabel = "bathroom"
        edge = 1024 if self.mode == "full" else 64
        usamp = 4 if self.mode == "full" else 2

        fov_x_deg = 90.0
        to_world = psh.rotx(np.pi/2)

        vmax = 0.05
        
        # ========== Initialize ==========
        map_names = [
            "Equirectangular",
            "Perspective",
            "Cube",
            "Mirror ball\n(chrome ball)",
            "Octahedron",
            "Hemispheres"
        ]
        alpha_idx = "abcdef"

        stkF = psh.StokesField.from_cubeimage(
            psh.data_dir/f"{envlabel}_{edge}_s%d.exr"
        ).to_CodType(psh.CodType.POLAR2)
        # [NOTE] `.to_CodType(...)` is not mendatory,
        # but it saves the time to deal with s0 components,
        # which is not visible in Figure S3.

        norm = mcolors.CenteredNorm(0, vmax)

        # ========== Compute ==========
        sphG_list = [
            psh.SphereGridEquirect(edge, 2*edge),
            psh.SphereGridPersp(edge, edge, fov_x_deg, to_world),
            None, # NOTE It will be skipped, since `psh.SphereGridCube(edge) is scalF.SphGrid`
            psh.SphereGridMirrorball(edge),
            psh.SphereGridOctahedron(edge),
            psh.SphereGridHemispheres(edge)
        ]
        
        fig_filenames = ["Figure S3", "Figure S3 (alternative)"]
        colormaps = [psh.pltcmap_diverge, 'seismic']
        title_texts = ["", "(using a colormap which is different from the paper "
                           "but consistent with other figures)"]
        for outfile, cmap, title in zip(fig_filenames, colormaps, title_texts):
            fig = plt.figure(figsize=(28, 5))
            sf_list = fig.subfigures(1, 6)
            for i, (sphG, map_name, subfig) in enumerate(zip(sphG_list, map_names, sf_list)):
                if i == 2:
                    stkF_curr = stkF
                else:
                    stkF_curr = stkF.resample_on(sphG, usamp)
                    sphFF = stkF_curr.SphGrid.standardFrameField()
                    stkF_curr = stkF_curr.to_SphFF(sphFF)
                
                img_4ch = stkF_curr.image
                img = psh.rgb2gray(img_4ch, -2)
                
                if img_4ch.shape[-2] == 4:
                    kwargs = {'alpha': img_4ch[..., 3, 0]}
                else:
                    kwargs = dict()

                if i == 0:
                    # ---------- Equirect: two frame fields ----------
                    img = img[::-1, ::-1]

                    
                    stk_alt = stkF_curr.wrt_ThetaPhiFrameField()
                    img_alt = psh.rgb2gray(stk_alt, -2)[::-1, ::-1]

                    axes = subfig.subplots(4, 1)
                    for j, ax in enumerate(axes):
                        img_curr = img if (j % 2) else img_alt
                        p_idx = j // 2
                        im = ax.imshow(img_curr[..., p_idx], norm=norm, cmap=cmap, **kwargs)
                        ax.set_axis_off()
                else:
                    # ---------- Other than Equirect ----------
                    axes = subfig.subplots(2, 1)
                    for j, ax in enumerate(axes):
                        im = ax.imshow(img[..., j], norm=norm, cmap=cmap, **kwargs)
                        ax.set_axis_off()
                
                subfig.suptitle(f"\n({alpha_idx[i]}) {map_name}")

            plt.colorbar(im, ax=axes)
            if title:
                fig.suptitle(title)
            self.savefig(fig, f"{outfile}.png")
                    

    def run_all(self):
        with psh.Tictoc("========== All session is done in %.4f sec. ==========", file=[sys.stdout, self.log.file]):
            for func in task_list:
                func(self)

mpl.rcParams['text.usetex'] = True
mpl.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'
mpl.rcParams['figure.figsize'] = [12.8, 9.6]
mpl.rcParams['figure.dpi'] = 300
mpl.rcParams['image.cmap'] = 'seismic'

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Script to reproduce Figures 5, 7, 10, 11, 13, 16, and 17 of the paper [Yi et al. 2025]\n"
                    '"Frame-Free Representation of Polarized Light for Resolving Stokes Vector Singularities" by\n'
                    "Shinyoung Yi, Jiwoong Na, Seungmin Hwang, Inseung Hwang, and Min H. Kim\n"
                    "(ACM Trans. Graph. Vol 44, Issue 6, No 177, 2025)",
        epilog="Shinyoung Yi (syyi@khu.ac.kr)")
    
    parser.add_argument('-m', '--mode', type=str, choices= ['full', 'simple'], default='full',
                        help="['full'] Exactly reproduce the figures in the paper (default)\n"
                             "['simple'] Reproduce the figures with the same method but different parameters"
                             "of lower image resolutions and lower frequency bands (less # of coeff.).\n"
                             "Users can check this script runs without any error with the 'simple' mode.")
    parser.add_argument('--remove_cache', action='store_true',
                        help="Remove cached data ('reproduce/output' for 'full' mode, 'reproduce/output_simple' for 'simple' mode)")
    args = parser.parse_args()
    rep = ReproduceSY25(args.mode, args.remove_cache)
    rep.run_all()
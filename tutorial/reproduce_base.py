from typing import Union, Literal, Optional, Callable
from pathlib import Path
from datetime import datetime
import sys, platform, functools

import numpy as np
import matplotlib as mpl

import polarsh as psh

class Log:
    def __init__(self, txt_file: Union[str, Path], mode: Optional[Literal['a', 'w']] = 'a'):
        self.file = open(txt_file, mode)
        now_string = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.file.write("# " + "="*30 + "\n"
                        f"# {now_string} from {platform.node()}\n"
                        "# " + "="*30 + "\n")

    def __del__(self):
        self.file.close()

    def print(self, *args, sep: Optional[str] = " ", end: Optional[str] = "\n"):
        print(*args, sep=sep, end=end)
        self.file.write(sep.join(args) + end)

DATATYPE_IO = {
    # 'data_type':    [read(file)->data, write(file, data)]
    'numpy':          [np.load, np.save],
    'Stokes image':   [psh.imread_Stk, psh.imwrite_Stk],
    'ScalarField er': [psh.ScalarField.from_equirectimage,
                       lambda file, data: psh.imwrite(file, data.fval)],
    'StokesField er': [psh.StokesField.from_equirectimage,
                       lambda file, data: psh.imwrite_Stk(file, data.Stk)],
    'StokesField cb': [psh.StokesField.from_cubeimage,
                       lambda file, data: psh.imwrite_Stk(file, data.image)],
}

class ReproduceBase:
    def __init__(self,
                 outdir_base: Union[str, Path],
                 log_file:    Optional[Union[str, Path]] = "log.txt"):
        self.outdir_base = Path(outdir_base)
        self.outdir_base.mkdir(exist_ok=True)
        log_path = self.outdir_base / log_file
        self.log = Log(log_path)

    def tictoc(self, name: str):
        return psh.Tictoc(f"* [Done] {name}: %.4f sec", f"* Compute {name}",
                          [sys.stdout, self.log.file])
    
    def savefig(self, fig: mpl.figure.Figure, filename: str):
        fig_filename = self.outdir_fig / filename
        fig.savefig(fig_filename)
        for suffix in [".pdf", ".svg"]:
            fig.savefig(self.outdir_fig / (fig_filename.stem + suffix))
        self.log.print(f"* [Done] Save a figure {fig_filename}\n")

    def cached(self,
               filename:  str,
               data_type: Literal['numpy', 'Stokes image', 'ScalarField er', 'StokesField er', 'StokesField cb'],
               name:      Optional[str] = None):
        """
        Decorator for cached evaluation
        Parameters:
            filename: str, file name for cached data without directory
        """
        assert data_type in DATATYPE_IO, f"{data_type = }"
        return psh.util.cached(self.outdir_data/filename, *DATATYPE_IO[data_type], tictoc=self.tictoc(name))
    
def cached_method(filename:  str,
                  data_type: Literal['numpy', 'Stokes image', 'ScalarField er', 'StokesField er', 'StokesField cb'],
                  name:      Optional[str] = None
                 ) -> Callable[[Callable], Callable]:
    """
    Decorator for a cached method of `ReproduceBase` class

    Parameters
    ----------
    filename: str, file name for cached data without directory
    """
    def decorator(method: Callable) -> Callable:
        """
        Parameters
        ----------
        method: A method of `ReproduceBase` class
        """
        @functools.wraps(method)
        def wrapper_method(self: ReproduceBase, *args, **kwargs):
            return self.cached(filename, data_type, name)(method)(self, *args, **kwargs)
        return wrapper_method
    return decorator
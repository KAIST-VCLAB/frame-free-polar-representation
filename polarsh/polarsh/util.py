from __future__ import annotations
import os, sys, psutil, platform, functools, string, inspect
from typing import Sequence, Union, IO, Optional, Callable, Any
from time import time
from datetime import datetime
from pathlib import Path
from textwrap import indent

import numpy as np

########################################
### Python support
########################################

def consistent_type(param_list: Sequence) -> bool:
    types = {type(param) for param in param_list}
    assert len(types) == 1
    return types.pop()

def consistent_value(param_list: Sequence) -> bool:
    values = set(param_list)
    assert len(values) == 1
    return values.pop()

def tuple_add(tup: tuple, inc:int):
    res = np.array(tup) + inc
    return tuple(res)

########################################
### String support
########################################

def str_trunc(string: str, len_max: Optional[int]=30) -> str:
    string = str(string)
    len_max = max(len_max, 10)
    mid = "..."
    length = len(string)
    if length <= len_max:
        return string
    else:
        lmid = len(mid)
        i1 = (len_max - lmid)//2
        i2 = len_max-i1-lmid
        return string[:i1] + mid + string[-i2:]

'''
`type2str` and `arg2str` are tested in `test_helpers.ipynb`.
'''
def type2str(typ) -> str:
    """
    Extract the type name. If given type belongs to a non-builtin module,
    the output contains the module name.

    Parameters
    ----------
    typ: type

    Return
    ------
    str

    Examples
    --------
    >>> print(psh.util.type2str(int))
    int
    >>> print(psh.util.type2str(np.ndarray))
    numpy.ndarray
    """
    res = typ.__module__
    if res == "builtins":
        res = ""
    else:
        res += "."
    res += typ.__name__
    return res

def arg2str(arg,
            len_max1: Optional[int] = 50,
            len_max2: Optional[int] = 100) -> str:
    """
    Parameters
    ----------
    arg: Any
        A value to be converted into a string within a length limit.
    len_max1: int (default 50)
        Maximum length for types except sequence-like and `np.ndarray`.
        `str` is also affected by this parameter.
    len_max2: int(default 100)
        Maximum length for sequence-like types: `set`, `list`, `tuple`, `dict`,
        and `np.ndarray`
    """
    typ = type(arg)
    str_full = str(arg)
    str_res = type2str(typ)
    
    if typ in [set, list, tuple, dict]:
        str_res += f" len: {len(arg)}\n"
        str_res += f"\t{str_trunc(str_full, len_max=len_max2)}"
        
    elif typ == np.ndarray:
        str_res += f" {arg.dtype}[{str(arg.shape)[1:-1]}]\n"
        str_full = str_full.replace('\n', ';')
        str_res += f"\t{str_trunc(str_full, len_max=len_max2)}"
        
    else:
        str_res += f" {str_trunc(str_full, len_max=len_max1)}"
    
    if typ == np.ndarray:
        str_res += f"\n\tmax:\t{arg.max()}"
        str_res += f"\n\tmin:\t{arg.min()}"
        str_res += f"\n\tabsmin:\t{np.abs(arg).min()}"
        str_res += f"\n\tmean:\t{arg.mean()}"
        n_nans = np.isnan(arg).sum()
        str_res += f"\n\tNaNs:\t{n_nans} ({n_nans/arg.size*100 :.2f}%)"
    return str_res

def row2str_short(row: Union[list, np.ndarray]) -> str:
    """
    Examples
    --------
    >>> row2str_short([1, 2])
    '1, 2'
    >>> row2str_short(np.zeros(2))
    '0.,0.'
    """
    if isinstance(row, (list, tuple)):
        return str(row)[1:-1]
    elif isinstance(row, np.ndarray):
        return np.array2string(row, separator=',')[1:-1]
    else:
        raise TypeError(f"Unsupported type: {type(row)}.") 

def format_complex(val: complex, format: str) -> str:
    '''
    If there is white spaces before or after the formatting character in `format`,
    the result have spaces before and after '+'.

    Parameters
    ----------
    val: complex
    format: str
        format string which will be applied on both real and imaginary parts of given ``val``.
        It may have spaces left or right (or both) of the format string, such as
        ``"%f"``, ``" %f"``, ``"%f "``, or ``" %f "``.

    Examples
    --------
    >>> # Formatting both real and imaginary parts
    >>> print(psh.util.format_complex(0.5+1.5j, "%d"))
    0+1i
    >>> print(psh.util.format_complex(0.5+1.5j, "%.4e"))
    5.0000e-01+1.5000e+00i
    >>> print(psh.util.format_complex(0.5+1.5j, "%.4f"))
    0.5000+1.5000i
    >>> # Spaces
    >>> print(psh.util.format_complex(0.5+1.5j, " %.1f"))
    0.5 + 1.5i
    >>> print(psh.util.format_complex(0.5+1.5j, "%.1f "))
    0.5+1.5 i
    >>> print(psh.util.format_complex(0.5+1.5j, " %.1f "))
    0.5 + 1.5 i
    '''
    plus = " + " if format.lstrip() != format else "+"
    i    = " i"  if format.rstrip() != format else "i"
    format = format.strip()
    return format%(val.real) + plus + format%(val.imag) + i

def printlog(text: str, file: IO, end="\n"):
    file.write(text + end)
    print(text, end=end)

def python_memory() -> str:
    '''
    Return memory used by the current python process
    in a string, such as "227.07MiB"
    '''
    process = psutil.Process(os.getpid())
    byte = process.memory_info().rss

    order = int(np.log(byte) / np.log(1024))
    units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
    if order >= len(units):
        order = len(units)-1
    return f"{byte/(1024**order):.2f}{units[order]}"


class SafeFormatter(string.Formatter):
    """ A helper class for `ArgFormatter`. """
    def get_value(self, key, args, kwargs):
        if isinstance(key, str):
            return eval(key, {}, kwargs)
            # try:
            #     return eval(key, {}, kwargs)
            # except Exception as e:
            #     return f"[Error: {e}]"
        return super().get_value(key, args, kwargs)

class ArgFormatter:
    """
    Examples
    --------
    >>> def foo(x, y=0, /, z=1, *args, u=2, **kargs):
    >>>     print(f"[foo] {x=}, {y=}, {z=}, {u=}")
    >>>     return x+y
    >>> formatter = ArgFormatter(foo, "x:{x}, y:{y}, z:{z}, u:{u}")
    >>> foo(10, 20, 30, 1, 1, u=40)
    [foo] x=10, y=20, z=30, u=40
    30
    >>> print(formatter(10, 20, 30, 1, 1, u=40))
    x:10, y:20, z:30, u:40

    >>> def foo(x):
    >>>     return x.shape
    >>> formatter = ArgFormatter(foo, "shape: {x.shape}")
    >>> print(formatter(np.zeros((3, 4, 5))))
    shape: (3, 4, 5)
    """
    def __init__(self, func: Callable, format_text: str):
        self.func = func
        self.signature = inspect.signature(func)
        self.format_text = format_text
        self._formatter = SafeFormatter()

        # Validate format fields
        param_names = set(self.signature.parameters.keys())
        for _, fname, _, _ in string.Formatter().parse(format_text):
            if fname and fname.split('.')[0] not in param_names:
                raise KeyError(
                    f"The format field '{fname}' is not found in the function's arguments:\n"
                    f"{param_names}"
                )

    def __call__(self, *args, **kwargs) -> str:
        bound_args = self.signature.bind(*args, **kwargs)
        bound_args.apply_defaults()
        return self._formatter.format(self.format_text, **bound_args.arguments)

########################################
### Decorators
########################################
def deco_time(func):
    @functools.wraps(func)
    def wrapper(*args, **kargs):
        print(f"\n### [Function start] {func.__name__}")
        t = time()
        result = func(*args, **kargs)
        print(f"### [Function end] time: {time()-t:.6f} seconds.")
        return result
    return wrapper

def deco_test(func):
    @functools.wraps(func)
    def wrapper(*args, **kargs):
        print("\n"+"#"*30)
        print(f"### {func.__name__}")
        print("#"*30)
        return func(*args, **kargs)
    return wrapper


class Logger:
    def __init__(self, outdir: Union[str, Path],
                 func: Callable, *args, **kargs):
        self.t0 = time()
        outdir = Path(outdir)
        outdir.mkdir(exist_ok=True)
        self.log_file = outdir / f"log_{func.__name__}.txt"
        with open(self.log_file, 'a') as f:
            now_string = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"{'#'*5} {now_string}")
            f.write(f" from {platform.node()} {'#'*5}\n")
            
            f.write(f"co_filename: {func.__code__.co_filename}\n")
            f.write(f"py:func:{func.__name__}\n")
            if args:
                f.write(f"Positional arguments:\n")
                for arg in args:
                    str_item = indent(arg2str(arg), '\t')
                    f.write(f"{str_item}\n")
            if kargs:
                f.write(f"Keyword arguments:\n")
                for key in kargs:
                    str_item0 = f"{key}: {arg2str(kargs[key])}"
                    str_item1 = indent(str_item0, '\t') 
                    f.write(f"{str_item1}\n")
    
    def end(self, res):
        with open(self.log_file, 'a') as f:
            f.write("Return:\n")
            str_item = indent(arg2str(res), '\t')
            f.write(f"{str_item}\n")
            
            f.write("Elapsed time (w/ this logging):\n")
            dt = time() - self.t0
            f.write(f"\t{dt:.4f} sec\n\n")
    

def deco_log_at(logdir: Union[str, Path]) -> Callable:
    """
    A decorator for logging a function call.

    Parameters
    ----------
    logdir: str or Path
        Directory where the log file will be saved.

    See Also
    --------
    deco_log

    Examples
    --------
    Assume that we run the following simple function.

    >>> @psh.util.deco_log_at(outdir)
    ... def foo(a, b):
    ...     return a+ b
    ...
    >>> foo(1, 2)
    3

    Then we have the following log in the ``outdir/log_foo.txt`` file.

    ::
    
        ##### 2025-01-16 04:15:10 from shinyoungyi #####
        co_filename: <stdin>
        py:func:foo
        Positional arguments:
            int 1
            int 2
        Return:
            int 3
        Elapsed time (w/ this logging):
            0.2517 sec

    """
    def deco_return(func):
        @functools.wraps(func)
        def wrapper(*args, **kargs):
            logger = Logger(logdir, func, *args, **kargs)
            try:
                res = func(*args, **kargs)
            except Exception as e:
                with open(logger.log_file, 'a') as f:
                    f.write("ERROR occurred!\n")
                    msg = indent(f"{type2str(type(e))}: {str(e)}", '\t')
                    f.write(msg + "\n\n")
                raise e
            else:
                logger.end(res)
                return res
        return wrapper
    return deco_return

def deco_log(outdir_position: int,
             str_max1: Optional[int] = 50,
             str_max2: Optional[int] = 100):
    """
    A decorator for logging a function call.

    Parameters
    ----------
    outdir_position: int, zero-based
        Letting `deco_log` know that
        `outdir_position`-th parameter of the wrapped function is an output directory path.
    str_max1: int (default 50)
        Maximum length for types except sequence-like and `np.ndarray`.
        `str` is also affected by this parameter. See `arg2str()`
    str_max2: int (default 100)
        Maximum length for sequence-like types: `set`, `list`, `tuple`, `dict`,
        and `np.ndarray`. See `arg2str()`

    See Also
    --------
    deco_log_at

    Examples
    --------
    Assume that we run the following simple function.

    >>> @psh.util.deco_log(2) # 
    ... def foo(a, b, outdir):
    ...     res = a + b
    ...     with open(outdir / "output.txt", 'w') as f:
    ...         f.write(res)
    >>> foo(1, 2) # write both `outdir/output.txt` and `outdir/log_foo.txt` files
    >>>
    >>> @psh.util.deco_log(0)
    ... def bar(outdir, a, b):
    ...     res = a + b
    ...     with open(outdir / "output.txt", 'w') as f:
    ...         f.write(res)
    >>> bar(1, 2) # write both `outdir/output.txt` and `outdir/log_bar.txt` files

    Then we have the following log in the ``outdir/log_foo.txt`` file.
    ::
    
        ##### 2025-01-16 04:15:10 from shinyoungyi #####
        co_filename: <stdin>
        py:func:foo
        Positional arguments:
            int 1
            int 2
            Path outdir
        Return:
            int 3
        Elapsed time (w/ this logging):
            0.2517 sec
    
    """
    def deco_return(func):
        @functools.wraps(func)
        def wrapper(*args, **kargs):
            t0 = time()
            outdir = args[outdir_position]
            Path(outdir).mkdir(exist_ok=True)
            log_file = os.path.join(outdir, f"log_{func.__name__}.txt")
            with open(log_file, 'a') as f:
                now_string = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"{'#'*5} {now_string}")
                f.write(f" from {platform.node()} {'#'*5}\n")
                
                f.write(f"co_filename: {func.__code__.co_filename}\n")
                f.write(f"py:func:{func.__name__}\n")
                if args:
                    f.write(f"Positional arguments:\n")
                    for arg in args:
                        str_item = indent(arg2str(arg, str_max1, str_max2), '\t')
                        f.write(f"{str_item}\n")
                if kargs:
                    f.write(f"Keyword arguments:\n")
                    for key in kargs:
                        str_item0 = f"{key}: {arg2str(kargs[key], str_max1, str_max2)}"
                        str_item1 = indent(str_item0, '\t') 
                        f.write(f"{str_item1}\n")
            try:
                res = func(*args, **kargs)
            except Exception as e:
                with open(log_file, 'a') as f:
                    f.write("ERROR occurred!\n")
                    msg = indent(f"{type2str(type(e))}: {str(e)}", '\t')
                    f.write(msg + "\n\n")
                raise e
            else:
                with open(log_file, 'a') as f:
                    f.write("Return:\n")
                    str_item = indent(arg2str(res, str_max1, str_max2), '\t')
                    f.write(f"{str_item}\n")
                    
                    f.write("Elapsed time (w/ this logging):\n")
                    dt = time() - t0
                    f.write(f"\t{dt:.4f} sec\n\n")
                return res
        return wrapper            
    return deco_return


def flip_arg(func: Callable) -> Callable:
    """Expected usage is for `cached` defined below."""
    @functools.wraps(func)
    def wrapper(*args, **kargs):
        return func(args[1], args[0], *args[2:], **kargs)
    return wrapper


class cached:
    """
    Decorator for cached evaluation
    
    Parameters
    ----------
    filename_format: str
        A format of the file name for cached data. It can contain "{arg_name}" phrases
        where `arg_name` indicates one of parameter name of the decorated function by `self`.
        When the decorated function has been called with concrete arguments,
        the concrete file name of the cached data will be determined by replacing
        the "{arg_name}" phrase by its actual value.
    func_read: callable
        A function from `filename: str` to data
    func_write: callable
        A function with inputs (`filename: str`, `data`) for saving.
    quiet: bool (default True)
        If `False`, calling the decorated function will print messages using `cached.msg_*`.
    tictoc: bool or psh.Tictoc (default False)
        If a `psh.Tictoc` instance was specified for this parameter,
        calling the decorated function by this instance will measure the computation time and report the time
        according to the message format specified by such `psh.Tictoc` instance.
        If either `quiet` or `tictoc` is specified as `True`, it will set to a default instance `psh.Tictoc()`.

    Examples
    --------
    >>> list(Path().iterdir())
    []
    >>> # Be careful that the first argument of `np.save` is `file`.
    >>> @psh.util.cached("data for {x}, {y}.npy", np.load, np.save, quiet=False)
    ... def foo(x, y):
    ...     return x+y
    >>> foo(1, 2)
    # Start to computation due to no cached file: data for 1, 2.npy
    Elapsed time is 0.0000 seconds.
    # Finished to compute `<class 'int'>` object and saved in the cache file: data for 1, 2.npy
    3
    >>> list(Path().iterdir())
    [WindowsPath('data for 1, 2.npy')]
    >>> foo(1, 2)
    # Read cached `<class 'numpy.ndarray'>` object from file: data for 1, 2.npy
    3
    >>> foo(3, 4)
    # Start to computation due to no cached file: data for 3, 4.npy
    Elapsed time is 0.0000 seconds.
    # Finished to compute `<class 'int'>` object and saved in the cache file: data for 3, 4.npy
    7
    >>> list(Path().iterdir())
    [WindowsPath('data for 1, 2.npy'),
        WindowsPath('data for 3, 4.npy')]
    """
    
    msg_cache_hit = "# Read cached `%s` object from file: %s"
    msg_no_cache = "# Start to computation due to no cached file: %s"
    msg_done = "# Finished to compute `%s` object and saved in the cache file: %s"

    def __init__(self,
                 filename_format: Union[str, Path],
                 func_read:       Callable[[str], Any],
                 func_write:      Callable[[str, Any], Any],
                 quiet:           Optional[bool] = True,
                 tictoc:          Optional[Union[bool, Tictoc]] = False
                ):
        if not quiet:
            tictoc = True
        if isinstance(tictoc, bool):
            if tictoc == True:
                tictoc = Tictoc()
        elif not isinstance(tictoc, Tictoc):
            raise TypeError(f"Invalid type of the argument: {type(tictoc) = }")
        self.filename_format = str(filename_format)
        self.tictoc = tictoc
        self.quiet = bool(quiet)

        self.func_read = func_read
        self.func_write = func_write

    def __call__(self, func: Callable) -> Callable:
        formatter = ArgFormatter(func, self.filename_format)
        @functools.wraps(func)
        def wrapper(*args, **kargs):
            # ---------- Preprocess ----------
            filename = formatter(*args, **kargs)
            if "%" in filename:
                path_for_check = Path(filename % 0) # small hack for Stokes images
            else:
                path_for_check = Path(filename)

            if path_for_check.exists():
                # ---------- Case 1: Load cached data ----------
                res = self.func_read(filename)
                if not self.quiet:
                    print(self.msg_cache_hit % (type(res), filename))
            else:
                # ---------- Case 2: Compute and save data ----------
                if not self.quiet:
                    print(self.msg_no_cache % filename)
                
                if self.tictoc is False:
                    res = func(*args, **kargs)
                else:
                    with self.tictoc:
                        res = func(*args, **kargs)
                
                self.func_write(filename, res)
                if not self.quiet:
                    print(self.msg_done % (type(res), filename))
            return res
        return wrapper
    
class cached_numpy(cached):
    """
    Decorator for cached evaluation. The decorated function should return a `np.ndarray` instance.
    
    See also
    --------
    cached
    cached_img_stk
    """
    def __init__(self,
                 filename_format: Union[str, Path],
                 quiet:           Optional[bool] = True,
                 tictoc:          Optional[Union[bool, Tictoc]] = False
                ):
        super().__init__(filename_format, np.load, np.save, quiet=quiet, tictoc=tictoc)


class cached_stk_image(cached):
    """
    Decorator for cached evaluation. The decorated function should return a `np.ndarray` instance
    that can be read and written by `psh.imread_stk` and `psh.imwrite_stk`.
    
    See also
    --------
    cached
    cached_numpy
    """
    def __init__(self,
                 filename_format: Union[str, Path],
                 base_idx:        Optional[int] = 0,
                 gm_png:          Optional[bool] = True,
                 quiet:           Optional[bool] = True,
                 tictoc:          Optional[Union[bool, Tictoc]] = False
                ):
        """
        Parameters
        ----------
        filename_format: str
            File name for cached Stokes component images, including a formatting character such as '%d'.
        base_idx: int (default 0)
            The file name of the S0 Stokes component will be assumed as `filename_format.format(**args) % base_idx`,
            where `args` indicates arguments passed into the decorated function by this instance.
        gm_png: bool (default True)

        quiet: bool (default True)
            If `False`, calling the decorated function will print messages using `cached.msg_*`.
        tictoc: bool or psh.Tictoc (default False)
            If a `psh.Tictoc` instance was specified for this parameter,
            calling the decorated function by this instance will measure the computation time and report the time
            according to the message format specified by such `psh.Tictoc` instance.
        """
        import polarsh as psh
        imread = lambda filename: psh.imread_Stk(filename, base_idx=base_idx, gm_png=gm_png)
        imwrite = lambda filename, stk_img: psh.imwrite_Stk(filename, stk_img, base_idx=base_idx, gm_png=gm_png)
        super().__init__(filename_format, imread, imwrite, quiet=quiet, tictoc=tictoc)


########################################
### Tictoc
########################################
class Tictoc:
    def __init__(self, 
                 msg_format: Optional[str] = "Elapsed time is %.4f seconds.",
                 msg_start: Optional[str] = None,
                 file: Optional[Union[IO, Sequence[IO]]] = sys.stdout):
        if not isinstance(file, (tuple, list)):
            file = [file]
        self.file_list = file
        if "%" not in msg_format:
            msg_format = msg_format + ": %.4f seconds."
        self.msg_format = msg_format
        self.msg_start = msg_start
        self.recorded = 0
    def __enter__(self):
        if not self.msg_start is None:
            self.print(self.msg_start)
        self.t0 = time()
        return self
    
    def __exit__(self, type, value, traceback):
        self.recorded = time() - self.t0
        self.print(self.msg_format % self.recorded)

    def __call__(self, func: Callable) -> Callable:
        """ As a decorator """
        @functools.wraps(func)
        def wrapper(*args, **kargs):
            with self:
                res = func(*args, **kargs)
            return res
        return wrapper

    def print(self, *args, sep: Optional[str]=" ", end: Optional[str]="\n"):
        for file in self.file_list:
            print(*args, sep=sep, end=end, file=file)
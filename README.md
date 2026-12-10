# Frame-Free Representation of Polarized Light for Resolving Stokes Vector Singularities

[Project Page](https://vclab.kaist.ac.kr/siggraphasia2025p2/index.html) | [Paper](https://vclab.kaist.ac.kr/siggraphasia2025p2/polar-representation-main.pdf) | [Supplemental document](https://vclab.kaist.ac.kr/siggraphasia2025p2/polar-representation-supp.pdf) | Presentation

**Authors:** Shinyoung Yi ([syyi@khu.ac.kr](mailto:syyi@khu.ac.kr)), Jiwoong Na ([jwna@vclab.kaist.ac.kr](mailto:jwna@vclab.kaist.ac.kr)), Seungmin Hwang ([smhwang@vclab.kaist.ac.kr](mailto:smhwang@vclab.kaist.ac.kr)), Inseung Hwang ([ishwang@vclab.kaist.ac.kr](mailto:ishwang@vclab.kaist.ac.kr)), Min H. Kim ([minhkim@kaist.ac.kr](mailto:minhkim@kaist.ac.kr))

**Institute:** [KAIST Visual Computing Laboratory](https://vclab.kaist.ac.kr) and [Kyung Hee University Computer Graphics Laboratory](https://syyi.graphics/)

```
@Article{polar:SIGA:2025,
  author  = {Shinyoung Yi, Jiwoong Na, Seungmin Hwang, 
             Inseung Hwang, Min H. Kim},
  title   = {Frame-Free Representation of Polarized Light 
             for Resolving Stokes Vector Singularities},
  journal = {ACM Transactions on Graphics (Proc. SIGGRAPH Asia 2025)},
  year    = {2025},
  volume  = {44},
  number  = {6},
}  
```

## Installation

### Requirements

* Python 3.11

```shell
cd polarsh
pip install -r requirements.txt
pip install .
```

## Reproduce figures in the paper

We provide a single Python script which reproduces the figures in our paper.

```shell
cd tutorial
python reproduce_SIGA25.py [--mode={full,simple}] [--remove_cache]
```



| Paper                                                        | Script File                    | Output Directory            | Reproduced Figures                                           |
| ------------------------------------------------------------ | ------------------------------ | --------------------------- | ------------------------------------------------------------ |
| [[Yi et al. 2025]](#2.-[yi-et-al.-2025]-"frame-free-representation-of-polarized-light-for-resolving-stokes-vector-singularities") | `tutorial/reproduce_SIGA25.py` | `tutorial/reprdocue_SIGA25` | Figures 5, 6, 8, 9, 10, 11, 12 in the [main paper](https://vclab.kaist.ac.kr/siggraphasia2025p2/polar-representation-main.pdf), Figures 1, 2, and 3 in the [supplemental document](https://vclab.kaist.ac.kr/siggraphasia2025p2/polar-representation-supp.pdf) |

If the `mode` argument was set to `full` (default), the script exactly reproduces the figures. If the argument was set to `simple`, then the script generates a simplified version of the figures based on low image resolutions and low frequency bands. If you are simply aimed to check whether the reproduction process properly works on your environment, then the `simple` mode will be better.

In this repository, the generated figure images have been already stored in `tutorial/reproduce_SIGA25/figure` (`full` mode) and `tutorial/reproduce_SIGA25/figure_simple` (`simple` mode). Data used in the figures have been also stored in `tutorial/reproduce_SIGA25/output` (`full` mode) and `tutorial/reproduce_SIGA25/output_simple` (`simple` mode), without loss of information.

When you run this reproduction script then it will first try to load cached data from `tutorial/reproduce_SIGA25/output[_simple]`. If you want to try the all process of the reproduction then you can add an argument `--remove_cache` which removes all the cached data.

With each combination of arguments, the estimated running time would be:

* `python reproduce_SIGA25.py --remove_cache` (`full` mode as default)
  * ***5 hours 32 minutes on i9-12900K***
* `python reproduce_SIGA25.py` (`full` mode as default)
  * ***17 minutes 25 seconds on i9-12900K***
* `python reproduce_SIGA25.py --mode=simple --remove_cache`
  * ***79 seconds on i9-12900K***
* `python reproduce_SIGA25.py --mode=simple`
  * ***68 seconds on i9-12900K***

## Tutorial

We provide Jupyter notebook tutorials including interactive 3D visualizations of various types of spherical objects, including scalar fields, frame fields, and Stokes vector fields.

Please refer to [`tutorial/0_overview.ipynb`](./tutorial/0_overview.ipynb).

## Testing

### PyTest Testing

```sh
pip install pytest-html
```

```sh
cd polarsh/tests
pytest --html=pytest.html
```

### Tested Environment

* Windows 11
* Python 3.11.7
* Anaconda 23.11.0
* NumPy 1.26.3
* SciPy 1.11.4
* Numba 0.58.1
* [quaternionic](https://quaternionic.readthedocs.io/en/latest/) 1.0.8
* [spherical](https://spherical.readthedocs.io/en/main/) 1.0.14
* Matplotlib 3.8.2
* PyOpenGL 3.1.7
* [VisPy](https://vispy.org/index.html) 0.14.3
* [jupyter_rfb](https://jupyter-rfb.readthedocs.io/en/stable/) 0.4.2

## Related Repositories

This repository contains the Python package `polarsh` v0.2.x, along with several scripts for tutorials and reproducing the paper results.
`polarsh` v0.2.x extends and reorganizes the earlier release `polarsh` v0.1.0, available at:

* https://github.com/KAIST-VCLAB/polarized-spherical-harmonics

The previous version was developed in conjunction with

* [*“Spin-Weighted Spherical Harmonics for Polarized Light Transport”*](https://vclab.kaist.ac.kr/siggraph2024/index.html)
  Shinyoung Yi, Donggun Kim, Jiwoong Na, Xin Tong, and Min H. Kim,
  ACM Transactions on Graphics, 2024,

and shares parts of the code structure and design philosophy with the current release.

While several features in `polarsh` v0.1.0, such as polarized spherical convolution, are not used in the current project, all features of `polarsh` v0.1.0 are retained for backward compatibility.

import numpy as np
import polarsh as psh

def test_constructors_canonical():
    # ---------- Initialize ----------
    h, w = 10, 20
    edge = 16
    fov_x_deg = 15
    to_world = psh.rotx(np.pi/3) @ psh.roty(np.pi/6)

    # ---------- Main ----------
    sphFF_const = psh.SphereFrameField.from_cube(edge)
    sphFF_can = psh.SphereGridCube(edge).standardFrameField()
    assert np.allclose(sphFF_const.F, sphFF_can.F)

    sphFF_const = psh.SphereFrameField.from_equirect(h, w)
    sphFF_can = psh.SphereGridEquirect(h, w).standardFrameField()
    assert np.allclose(sphFF_const.F, sphFF_can.F)

    sphFF_const = psh.SphereFrameField.from_mirrorball(edge)
    sphFF_can = psh.SphereGridMirrorball(edge).standardFrameField()
    assert np.allclose(sphFF_const.F, sphFF_can.F)

    sphFF_const = psh.SphereFrameField.from_persp(h, w, fov_x_deg, to_world)
    sphFF_can = psh.SphereGridPersp(h, w, fov_x_deg, to_world).standardFrameField()
    assert np.allclose(sphFF_const.F, sphFF_can.F)